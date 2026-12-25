"""LiDAR and sonar for a known motion of the vessel, without Gazebo.

Gazebo computes the motion of the vessel in the waves, and where the rays of LiDAR and
sonar hit the world. The motion does not depend on the seabed or on the sensors. So one
recorded motion is enough for the sensor data over every epoch of a world, or over a
seabed of your own, and with other settings and mountings of the sensors. The rays are
cast with Open3D (Embree) on the meshes of the world; everything after that is the code
of the nodes lidar_sim and omniscan3d_sim, with the same random numbers. Record the
motion with ranging:=false (launch/coastal_survey.launch.py).

Rays are exact here, while Gazebo reads them from depth maps (see "Rendering error" in
worlds/coastal/README.md).

  world = WorldSurface.from_world('nbs_surf_epoch1')
  motion = Motion(times, positions, quaternions)            # true poses of base_link
  sonar = simulate_sonar(world, motion, mount, world='nbs_surf_epoch1', seed=1)
  lidar = simulate_lidar(world, motion, mount, world='nbs_surf_epoch1', seed=1)

The README also describes refraction, bubbles and moving bedforms, which are off by default.

Needs open3d, which is not a dependency of vrx_gz (pip install open3d).
"""

import multiprocessing
import os
import xml.etree.ElementTree as ElementTree

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from vrx_gz.bedforms import SeabedWithBedforms
from vrx_gz.lidar_returns import LidarModel
from vrx_gz.rolling_scan import sector_columns
from vrx_gz.sonar_model import SonarModel

SENSOR_VISIBILITY = 7           # visibility mask of the LiDARs of VRX: no water surface


class WorldSurface:
    """Triangles of a world for casting rays."""

    def __init__(self, vertices, triangles):
        """vertices (n, 3) in the world [m], triangles (m, 3) numbers of their corners."""
        import open3d
        self.vertices = np.asarray(vertices, np.float32)
        self.triangles = np.asarray(triangles, np.uint32)
        self.tensor = open3d.core.Tensor
        self.scene = open3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(self.tensor(self.vertices), self.tensor(self.triangles))
        self.cast(np.zeros((1, 3)), np.array([[0.0, 0.0, -1.0]]))   # builds the search tree

    @classmethod
    def from_world(cls, world, share_dir=None):
        """Everything that the sensors see in vrx_gz/worlds/<world>.sdf."""
        if share_dir is None:
            from ament_index_python.packages import get_package_share_directory
            share_dir = get_package_share_directory('vrx_gz')
        root = ElementTree.parse(os.path.join(share_dir, 'worlds', f'{world}.sdf')).find('world')
        parts = []
        for include in root.findall('include'):
            name = include.findtext('uri').replace('model://', '')
            folder = os.path.join(share_dir, 'models', name)
            model = ElementTree.parse(os.path.join(folder, 'model.sdf')).find('model')
            parts += _model_meshes(model, _pose(include), folder)
        for model in root.findall('model'):
            parts += _model_meshes(model, np.eye(4), share_dir)
        if not parts:
            raise ValueError(f'nothing to see in {world}')
        first = np.cumsum([0] + [len(vertices) for vertices, _ in parts])
        return cls(np.concatenate([vertices for vertices, _ in parts]),
                   np.concatenate([triangles + n for (_, triangles), n in zip(parts, first)]))

    @classmethod
    def from_heights(cls, z, spacing, x_west, y_north):
        """A terrain like that of the coastal worlds from heights z (rows, columns) [m].

        Rows go to the south and columns to the east, spacing [m] apart. The first height is
        at x_west, y_north. Every cell has two triangles with the diagonal of the worlds.
        """
        rows, columns = np.shape(z)
        x = x_west + spacing * np.arange(columns)
        y = y_north - spacing * np.arange(rows)
        vertices = np.stack([*np.meshgrid(x, y), z], axis=-1).reshape(-1, 3)
        first = (np.arange(rows - 1)[:, None] * columns + np.arange(columns - 1)).ravel()
        corners = first, first + columns, first + columns + 1, first + 1    # counterclockwise
        return cls(vertices, np.concatenate([np.stack([corners[i] for i in triangle], axis=1)
                                             for triangle in ((0, 1, 2), (0, 2, 3))]))

    def cast(self, origins, directions, threads=0):
        """Distance to the first hit of each ray, inf without one. directions: unit vectors.

        origins, directions   (..., 3); threads: 0 uses all cores
        """
        rays = np.concatenate(np.broadcast_arrays(origins, directions), axis=-1)
        rays = self.tensor(np.ascontiguousarray(rays, np.float32))
        return self.scene.cast_rays(rays, nthreads=threads)['t_hit'].numpy().astype(np.float64)

    def height(self, x, y):
        """Height of the highest triangle at horizontal positions [m], -inf without one."""
        top = float(self.vertices[:, 2].max()) + 1.0
        above = np.stack(np.broadcast_arrays(x, y, top), axis=-1)
        return top - self.cast(above, np.array([0.0, 0.0, -1.0]))


def _pose(element):
    """4 x 4 matrix of the <pose> of an SDF element."""
    pose = np.eye(4)
    text = element.findtext('pose')
    if text:
        x, y, z, roll, pitch, yaw = map(float, text.split())
        pose[:3, :3] = Rotation.from_euler('xyz', [roll, pitch, yaw]).as_matrix()
        pose[:3, 3] = x, y, z
    return pose


def _model_meshes(model, pose, folder):
    """Vertices in the world and triangles of all visuals of a model that sensors see."""
    import open3d
    meshes = []
    for link in model.findall('link'):
        for visual in link.findall('visual'):
            flags = visual.findtext('visibility_flags')
            if flags is not None and not int(flags, 0) & SENSOR_VISIBILITY:
                continue
            shape = visual.find('geometry')[0]
            create = open3d.geometry.TriangleMesh
            if shape.tag == 'mesh':
                path = os.path.join(folder, shape.findtext('uri'))
                mesh = open3d.io.read_triangle_mesh(path)
                if not mesh.has_triangles():
                    raise ValueError(f'no triangles in {path}')
            elif shape.tag == 'box':
                size = np.array(shape.findtext('size').split(), float)
                mesh = create.create_box(*size).translate(-size / 2)
            elif shape.tag == 'sphere':
                mesh = create.create_sphere(float(shape.findtext('radius')), 60)
            elif shape.tag == 'cylinder':
                mesh = create.create_cylinder(float(shape.findtext('radius')),
                                              float(shape.findtext('length')), 40)
            else:
                raise ValueError(f'unknown geometry: {shape.tag}')
            vertices = np.asarray(mesh.vertices)
            if shape.tag == 'mesh' and shape.find('scale') is not None:
                vertices = vertices * np.array(shape.findtext('scale').split(), float)
            matrix = pose @ _pose(model) @ _pose(link) @ _pose(visual)
            meshes.append((vertices @ matrix[:3, :3].T + matrix[:3, 3],
                           np.asarray(mesh.triangles)))
    return meshes


class Motion:
    """True poses of the vessel (base_link) over time."""

    def __init__(self, times, positions, quaternions):
        """times (n,) [s], positions (n, 3) [m], quaternions (n, 4) x y z w."""
        self.times, self.positions = np.asarray(times, float), np.asarray(positions, float)
        self.slerp = Slerp(self.times, Rotation.from_quat(quaternions))

    def sensor_poses(self, times, mount):
        """(R, t) world <- sensor at some times, (n, 3, 3) and (n, 3).

        mount   4 x 4 pose of the sensor in base_link, or a function that gives (n, 4, 4)
                for times: a mounting that bends
        """
        times = np.clip(times, self.times[0], self.times[-1])
        mounts = mount(times) if callable(mount) else np.asarray(mount)[None]
        rotations = self.slerp(times).as_matrix()
        positions = np.stack([np.interp(times, self.times, axis) for axis in self.positions.T], 1)
        return (rotations @ mounts[:, :3, :3],
                np.einsum('nij,nj->ni', rotations, np.broadcast_to(
                    mounts[:, :3, 3], positions.shape)) + positions)


def fan_rays(columns=1501):
    """Unit vectors of the fan of the sonar in its frame, (5, columns, 3): 150 deg x 1.6 deg."""
    return _grid_of_rays(np.radians(np.linspace(-75.0, 75.0, columns)),
                         np.radians(np.linspace(-0.8, 0.8, 5)))


def lidar_rays():
    """Unit vectors of the OS1-64 in its frame, (64, 2052, 3), from -pi on and from below."""
    columns = 2052
    return _grid_of_rays(np.linspace(-np.pi, np.pi * (1.0 - 2.0 / columns), columns),
                         np.radians(np.linspace(-21.2, 21.2, 64)))


def _grid_of_rays(azimuth, elevation):
    azimuth, elevation = np.meshgrid(azimuth, elevation)
    return np.stack([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth),
                     np.sin(elevation)], axis=-1)


def _hits(surface, rays, rotation, position, nearest, farthest):
    """Points where rays (..., 3) of a sensor hit the world, in its frame. Zeros: no hit."""
    distance = surface.cast(position, rays @ rotation.T, threads=1)
    distance[~((distance >= nearest) & (distance <= farthest))] = 0.0
    return rays * distance[..., None]


def _sonar_ping(job, k):
    """Detections of ping k: (angle, time, power), (material, path)."""
    surface, model, rays, times, start, end, bedforms = job
    relief = None
    if bedforms is not None:
        surface = SeabedWithBedforms(surface, bedforms, times[k])
    points = _hits(surface, rays, start[0][k], start[1][k], 0.3, 100.0)
    if bedforms is not None:
        places = points @ start[0][k].T + start[1][k]
        relief = bedforms.relief(places[..., 0], places[..., 1], times[k])
    _, found, material = model.ping(points, (start[0][k], start[1][k]), (end[0][k], end[1][k]),
                                    times[k], relief)
    return (np.stack([found['angle'], found['time'], found['power']], axis=1),
            np.stack([model.labels(found, material), found['path']], axis=1).astype(np.int8))


def _lidar_snapshot(job, k):
    """Returns of snapshot k: points, (ring, material), intensity."""
    surface, model, rays, times, sectors, poses, hull_pose = job
    columns = sector_columns(rays.shape[1], sectors[k], 5)
    # One extra column on each side, for the surface normals only
    rays = rays[:, np.arange(columns[0] - 1, columns[1] + 1) % rays.shape[1]]
    pose = poses[0][k], poses[1][k]
    points = _hits(surface, rays, *pose, 0.8, 155.0)
    valid = points.any(axis=-1)
    rng = model.generator(times[k])
    points[valid] = model.add_noise(points[valid], rng)
    own = valid.copy()
    own[:, [0, -1]] = False
    index, intensity, _, material = model.returns(points, valid, own, pose, hull_pose, rng)
    return (points[index].astype(np.float32),
            np.stack([index[0], material], axis=1).astype(np.uint8), intensity.astype(np.float32))


def _run(function, job, count, workers):
    """[function(job, k) for k in range(count)] in several processes."""
    global _TASK
    workers = min(workers or len(os.sched_getaffinity(0)), count)
    _TASK = function, job               # forked processes share the meshes with this one
    if workers <= 1:
        return [_run_one(k) for k in range(count)]
    with multiprocessing.get_context('fork').Pool(workers) as pool:
        return pool.map(_run_one, range(count), chunksize=max(count // (8 * workers), 1))


def _run_one(k):
    function, job = _TASK
    return function(job, k)


_TASK = None


def simulate_sonar(surface, motion, mount, start=None, stop=None, rate=20.0, materials=None,
                   workers=0, bedforms=None, columns=1501, **settings):
    """All pings of a survey.

    surface     WorldSurface
    mount       pose of the sonar in base_link, see Motion.sensor_poses()
    start, stop first and last time [s], default: those of the motion
    rate        pings per second; the window of the range settings limits it
    materials   MaterialMap, default: the one of the setting `world`
    bedforms    bedforms.Bedforms that move over the surface, default: none
    columns     rays along the fan. Ripples of less than half a metre need more than 1501
    settings    see sonar_model.SETTINGS

    Returns arrays: ping_time (pings,) [s], ping_size (pings,), and for every point angle
    [rad], tof [s], power [dB over noise] and label (material, path).
    """
    model = SonarModel(materials, **{'threads': 1, **settings})
    interval = max(1.0 / rate, model.window)
    first = motion.times[0] if start is None else start
    last = (motion.times[-1] if stop is None else stop) - model.window
    # Multiples of the interval, like the stamps of Gazebo
    times = interval * np.arange(np.ceil(first / interval - 1e-6), last // interval + 1)
    job = (surface, model, fan_rays(columns), times, motion.sensor_poses(times, mount),
           motion.sensor_poses(times + model.window, mount), bedforms)
    pings = _run(_sonar_ping, job, len(times), workers)
    found = np.concatenate([values for values, _ in pings])
    return {'ping_time': times, 'ping_size': np.array([len(v) for v, _ in pings], np.int32),
            'angle': found[:, 0], 'tof': found[:, 1], 'power': found[:, 2],
            'label': np.concatenate([labels for _, labels in pings])}


def simulate_lidar(surface, motion, mount, start=None, stop=None, every=1, materials=None,
                   workers=0, **settings):
    """Returns of an Ouster OS1-64 with 10 sweeps per second.

    every       simulate only every n-th sweep
    settings    see lidar_returns.SETTINGS

    Returns arrays with one row per point: time [s], points (n, 3) in the LiDAR frame,
    label (ring, material) and intensity.
    """
    model = LidarModel(materials, **settings)
    first = motion.times[0] if start is None else start
    last = motion.times[-1] if stop is None else stop
    snapshot = np.arange(np.ceil(first / 0.02 - 1e-6), last // 0.02 + 1).astype(int)
    snapshot = snapshot[snapshot // 5 % every == 0]
    times, sectors = 0.02 * snapshot, snapshot % 5
    hull_pose = None if callable(mount) else (np.asarray(mount)[:3, :3], np.asarray(mount)[:3, 3])
    job = (surface, model, lidar_rays(), times, sectors, motion.sensor_poses(times, mount),
           hull_pose)
    parts = _run(_lidar_snapshot, job, len(times), workers)
    return {'time': np.repeat(times, [len(points) for points, _, _ in parts]),
            'points': np.concatenate([points for points, _, _ in parts]),
            'label': np.concatenate([labels for _, labels, _ in parts]),
            'intensity': np.concatenate([intensity for _, _, intensity in parts])}
