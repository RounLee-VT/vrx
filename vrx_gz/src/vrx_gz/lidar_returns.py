"""Which returns a near-IR LiDAR reports, and how strong (no ROS dependency).

Gazebo GPU LiDARs report geometry only: their `intensity` channel is a single
per-visual laser_retro value (0 here). The return strength is synthesised from
the surface material and the incidence angle theta_i:

  intensity = 100 * rho(material) * cos(theta_i) * (1 + noise)
      Calibrated reflectivity as of Ouster and Velodyne, 0-100 for diffuse targets.
  detected  = rho * cos(theta_i) * (ref_range / r)^falloff >= min_reflectivity
      The defaults are those of an Ouster OS1 with 2048 columns at 10 Hz in full
      sunlight: a 10 % target is detected out to 76 m, an 80 % target out to 143 m.
  signal_db = 10 log10(rho * cos(theta_i) / r^2)

rho comes from the world's material map (vrx_gz/coastal_materials.py,
config/coastal_materials.yaml).

LidarModel puts these steps together. lidar_sim uses it for the snapshots of Gazebo,
offline_sensors.py for rays that are cast after the survey.
"""

import numpy as np

from vrx_gz.coastal_materials import MaterialMap

FAR = 143.0         # range of the OS1 on an 80 % target with 2048 columns [m]

# Settings with their defaults. lidar_sim has a parameter for each of them.
SETTINGS = {
    'world': '',
    'water_level': 0.0,
    'margin': 0.0,
    'self_box_min': [-2.7, -1.4, -0.6],     # returns inside are the own vessel
    'self_box_max': [2.7, 1.4, 2.25],
    'range_noise': [0.005, 0.03],           # near and at FAR [m] (1 sigma)
    'reflectivity_noise': 0.05,             # relative (1 sigma)
    'detection_ref_range': 76.0,            # a 10 % target is just detected [m]
    'detection_falloff': 3.27,              # and an 80 % target at FAR
    'detection_min_reflectivity': 0.10,     # 0 keeps every return
    'default_incidence_cos': 0.7,
    'seed': 1}


def grid_normals(P, valid, wanted, rel_tol=0.1, abs_tol=0.5):
    """Surface normals (sensor frame) of some points of an organised (rows, cols, 3) grid.

    valid, wanted: (rows, cols) masks of the cells with a point and of those that
    need a normal, a small part of them where most beams go through the water.

    Uses central differences, falling back to one-sided ones; a neighbour is
    rejected when its range differs by more than max(abs_tol, rel_tol * r)
    (depth discontinuity). To give every column of interest both neighbours,
    pass one extra column on each side. Returns (normals, ok) of P[wanted]."""
    row, col = np.nonzero(wanted)
    points = P[row, col]
    R = np.linalg.norm(points, axis=-1)
    tol = np.maximum(abs_tol, rel_tol * R)

    def neighbour(rows, cols):
        r, c = row + rows, col + cols
        inside = (r >= 0) & (r < P.shape[0]) & (c >= 0) & (c < P.shape[1])
        r, c = np.where(inside, r, row), np.where(inside, c, col)
        other = P[r, c]
        near = np.abs(np.linalg.norm(other, axis=-1) - R) <= tol
        return other, inside & valid[r, c] & near

    def tangent(rows, cols):
        (Pf, okf), (Pb, okb) = neighbour(rows, cols), neighbour(-rows, -cols)
        t = np.where((okf & okb)[:, None], Pf - Pb,
                     np.where(okf[:, None], Pf - points,
                              np.where(okb[:, None], points - Pb, 0.0)))
        return t, okf | okb

    th, okh = tangent(0, 1)
    tv, okv = tangent(1, 0)
    n = np.cross(th, tv)
    nn = np.linalg.norm(n, axis=-1)
    ok = okh & okv & (nn > 1e-9)
    return n / np.maximum(nn, 1e-12)[..., None], ok


def surface_returns(points, normals, has_normal, rot, trans, materials, rng,
                    noise=0.05, ref_range=76.0, falloff=3.27, min_reflectivity=0.10,
                    default_cos=0.7):
    """Return strength of (N, 3) sensor-frame points.

    normals / has_normal: scan-grid normals (grid_normals). Points without one
    use the ground-truth DEM normal, else default_cos. rot, trans: sensor ->
    world. Returns (intensity, signal_db, material ids, detected mask)."""
    r = np.linalg.norm(points, axis=1)
    u = points / r[:, None]
    # The renderer places a point up to 0.11 deg (0.002 rad) off, with the OS1 half of it.
    ids, n_dem = materials.classify(points @ rot.T + trans, 0.1 + 0.002 * r)
    cos_i = np.full(len(points), default_cos)
    has_dem = np.isfinite(n_dem).all(axis=1)
    cos_i[has_dem] = np.abs(np.einsum('ij,ij->i', n_dem[has_dem] @ rot, u[has_dem]))
    cos_i[has_normal] = np.abs(np.einsum('ij,ij->i', normals[has_normal], u[has_normal]))
    strength = materials.table.reflectivity[ids] * np.clip(cos_i, 0.05, 1.0)

    detected = strength * (ref_range / r) ** falloff >= min_reflectivity
    intensity = np.clip(100.0 * strength * (1.0 + rng.normal(0.0, noise, len(r))), 0.0, 255.0)
    return intensity, 10.0 * np.log10(strength / r ** 2), ids, detected


class LidarModel:
    """From the hits of the rays of one snapshot to the returns of an OS1.

    Keyword arguments replace the defaults in SETTINGS.
    materials   MaterialMap of the world, None: the one of the setting `world`
    """

    def __init__(self, materials=None, **changes):
        unknown = set(changes) - set(SETTINGS)
        if unknown:
            raise ValueError(f'unknown settings: {sorted(unknown)}')
        self.settings = {**SETTINGS, **changes}
        self.materials = MaterialMap(self.settings['world']) if materials is None else materials

    def generator(self, stamp):
        """Random numbers of the snapshot at the time `stamp` [s]."""
        return np.random.default_rng([*b'lidar', self.settings['seed'], round(1000 * stamp)])

    def add_noise(self, points, rng):
        """Points (N, 3) in the sensor frame with range noise."""
        ranges = np.linalg.norm(points, axis=-1, keepdims=True)
        sigma = np.interp(ranges, [0.0, FAR], self.settings['range_noise'])
        return points * (1.0 + rng.normal(0.0, sigma) / ranges)

    def returns(self, P, valid, own, pose, hull_pose, rng):
        """What a near-IR LiDAR reports of an organised (rows, columns, 3) grid of points.

        valid       (rows, columns), cells with a point
        own         those that belong to this snapshot, without the extra columns that
                    are only there for the normals
        pose        (R, t) world <- sensor
        hull_pose   (R, t) vessel <- sensor, None: keep the returns of the own hull

        Returns the index (rows, columns) of the detected points, their intensity,
        signal_db and material.
        """
        s = self.settings
        rot, trans = pose
        keep = own & (P @ rot[2] + trans[2] >= s['water_level'] + s['margin'])
        if hull_pose is not None:
            row, col = np.nonzero(keep)
            on_vessel = P[row, col] @ hull_pose[0].T + hull_pose[1]
            inside = np.all((on_vessel >= s['self_box_min']) &
                            (on_vessel <= s['self_box_max']), axis=-1)
            keep[row[inside], col[inside]] = False
        normals, has_normal = grid_normals(P, valid, keep)
        intensity, signal_db, material, detected = surface_returns(
            P[keep], normals, has_normal, rot, trans, self.materials, rng,
            noise=s['reflectivity_noise'], ref_range=s['detection_ref_range'],
            falloff=s['detection_falloff'], min_reflectivity=s['detection_min_reflectivity'],
            default_cos=s['default_incidence_cos'])
        row, col = np.nonzero(keep)
        return (row[detected], col[detected]), intensity[detected], signal_db[detected], \
            material[detected]
