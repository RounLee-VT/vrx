"""Tests of LiDAR and sonar for a known motion. They need open3d, which is optional."""

from importlib.util import find_spec
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from vrx_gz import offline_sensors as offline
from vrx_gz.bedforms import Bedforms, SeabedWithBedforms
from vrx_gz.coastal_materials import MaterialMap

pytestmark = pytest.mark.skipif(find_spec('open3d') is None, reason='open3d is not installed')
PACKAGE = Path(__file__).resolve().parents[1]
GROUND_TRUTH = PACKAGE / 'worlds/coastal/ground_truth'          # not in the repository
needs_terrain = pytest.mark.skipif(
    not all((GROUND_TRUTH / f'nbs_surf_{name}.npz').exists()
            for name in ('epoch1', 'epoch0_materials')),
    reason='ground truth not generated')
DOWN = np.array([0.0, 0.0, -1.0])


def flat(height, size=100, spacing=2.0):
    """Flat ground around the origin."""
    return offline.WorldSurface.from_heights(
        np.full((size + 1, size + 1), height), spacing, -size * spacing / 2, size * spacing / 2)


def no_materials():
    return MaterialMap('none', map_path='does not exist', share_dir=str(PACKAGE))


def straight_line(speed=1.5, duration=4.0, yaw=0.5):
    """Vessel that drives with a constant heading and does not move in waves."""
    times = np.arange(0.0, duration + 0.01, 0.02)
    direction = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    quaternions = np.tile(Rotation.from_euler('z', yaw).as_quat(), (len(times), 1))
    return offline.Motion(times, speed * times[:, None] * direction, quaternions)


def sonar_mount(tilt_deg=45.0, depth=0.5):
    """Boresight tilt_deg from the nadir to starboard, x of the vessel is -z of the sonar."""
    tilt = math.radians(tilt_deg)
    mount = np.eye(4)
    mount[:3, 0] = 0.0, -math.sin(tilt), -math.cos(tilt)
    mount[:3, 2] = -1.0, 0.0, 0.0
    mount[:3, 1] = np.cross(mount[:3, 2], mount[:3, 0])
    mount[:3, 3] = 0.4, 0.0, -depth
    return mount


def test_heights_become_a_surface():
    rng = np.random.default_rng(1)
    z = rng.uniform(-1.0, 1.0, (6, 8))
    surface = offline.WorldSurface.from_heights(z, 2.0, 10.0, 20.0)
    row, column = np.meshgrid(np.arange(1, 5), np.arange(1, 7), indexing='ij')
    above = np.stack([10.0 + 2.0 * column, 20.0 - 2.0 * row, np.full(row.shape, 5.0)], -1)
    assert 5.0 - surface.cast(above, DOWN) == pytest.approx(z[1:5, 1:7], abs=1e-4)
    # In the middle of a cell the height is that of the diagonal from its first corner
    middle = above + [1.0, -1.0, 0.0]
    diagonal = (z[1:5, 1:7] + z[2:6, 2:8]) / 2.0
    assert 5.0 - surface.cast(middle, DOWN) == pytest.approx(diagonal, abs=1e-4)
    assert np.isinf(surface.cast(np.array([[100.0, 0.0, 5.0]]), DOWN)[0])


@needs_terrain
def test_world_file():
    surface = offline.WorldSurface.from_world('nbs_surf_epoch1', str(PACKAGE))
    z = np.load(GROUND_TRUTH / 'nbs_surf_epoch1.npz')['z']
    rows, columns = (values.ravel() for values in np.mgrid[5:495:20, 5:635:20])
    above = np.stack([columns - 320.0, 320.0 - rows, np.full(len(rows), 50.0)], axis=1)
    assert 50.0 - surface.cast(above, DOWN) == pytest.approx(z[rows, columns], abs=1e-3)


def test_sensor_poses():
    motion = straight_line(yaw=math.pi / 2)
    mount = np.eye(4)
    mount[:3, 3] = 1.0, 2.0, 3.0
    rotation, position = motion.sensor_poses(np.array([2.0]), mount)
    assert position[0] == pytest.approx([-2.0, 3.0 + 1.0, 3.0])
    assert rotation[0] @ [1.0, 0.0, 0.0] == pytest.approx([0.0, 1.0, 0.0], abs=1e-12)
    same = motion.sensor_poses(np.array([2.0]), lambda times: np.tile(mount, (len(times), 1, 1)))
    assert np.allclose(same[1], position) and np.allclose(same[0], rotation)


def test_sonar_over_flat_ground():
    motion, mount = straight_line(), sonar_mount()
    pings = offline.simulate_sonar(flat(-4.0), motion, mount, materials=no_materials(),
                                   workers=2, seed=3)
    assert np.diff(pings['ping_time']) == pytest.approx(0.05)
    assert pings['ping_size'].sum() == len(pings['angle']) == len(pings['label'])
    echo = pings['power'] > 16.0
    distance = 0.5 * 1488.95 * pings['tof'][echo]
    angle = pings['angle'][echo] + math.radians(45.0)      # from the nadir
    depth, across = distance * np.cos(angle), distance * np.sin(angle)
    near = (across > 1.0) & (across < 4.0)
    assert near.sum() > 1000
    assert np.median(depth[near]) == pytest.approx(3.5, abs=0.02)
    again = offline.simulate_sonar(flat(-4.0), motion, mount, materials=no_materials(),
                                   workers=1, seed=3)
    assert all(np.array_equal(pings[key], again[key]) for key in pings)


def test_lidar_over_flat_ground():
    motion = straight_line(duration=2.0)
    mount = np.eye(4)
    mount[2, 3] = 2.0
    scans = offline.simulate_lidar(flat(0.5), motion, mount, materials=no_materials(), every=2,
                                   workers=2, seed=3)
    assert scans['points'][:, 2] == pytest.approx(-1.5, abs=0.2)
    assert np.abs(np.median(scans['points'][:, 2]) + 1.5) < 0.005
    sweep = np.floor(scans['time'] / 0.1 + 1e-6).astype(int)
    assert set(np.unique(sweep) % 2) == {0}
    # One snapshot covers a fifth of a turn and all of them the whole turn
    azimuth = np.degrees(np.arctan2(scans['points'][:, 1], scans['points'][:, 0]))
    first = azimuth[scans['time'] == scans['time'][0]]
    assert np.ptp(first) < 75.0 and np.ptp(azimuth) > 355.0


@needs_terrain
def test_other_heights_keep_their_materials():
    materials = MaterialMap('nbs_surf_epoch0', share_dir=str(PACKAGE))
    raised = materials.with_heights(materials.surface.z + 1.0)
    row, column = 250, 320
    point = np.array([[column - 320.0, 320.0 - row, materials.surface.z[row, column] + 1.0]])
    assert raised.classify(point)[0][0] == materials.surface.cls[row, column]
    assert materials.classify(point)[0][0] == materials.object_id


def test_height_of_a_surface():
    rng = np.random.default_rng(2)
    z = rng.uniform(-1.0, 1.0, (6, 8))
    surface = offline.WorldSurface.from_heights(z, 2.0, 10.0, 20.0)
    assert surface.height(np.array([12.0, 14.0]), 18.0) == pytest.approx(z[1, 1:3], abs=1e-5)
    assert surface.height(np.array([0.0]), 18.0)[0] == -np.inf


def test_beams_on_bedforms_as_on_a_fine_mesh():
    # Bedforms over a slope with cells of 1 m, against a mesh of the sum of both
    forms = Bedforms(0.15, 1.6, direction_deg=60.0, speed=1e-3)
    x, y = np.meshgrid(np.arange(-3.0, 17.01, 1.0), np.arange(5.0, -5.01, -1.0))
    coarse = offline.WorldSurface.from_heights(-2.5 + 0.04 * x + 0.1 * np.sin(y), 1.0, -3.0, 5.0)
    x, y = np.meshgrid(np.arange(-2.5, 16.51, 0.02), np.arange(4.5, -4.51, -0.02))
    fine = offline.WorldSurface.from_heights(
        coarse.height(x, y) + forms.relief(x, y, 300.0), 0.02, -2.5, 4.5)
    seabed = SeabedWithBedforms(coarse, forms, 300.0)
    rotation = straight_line(yaw=1.3).sensor_poses(np.zeros(1), sonar_mount())[0][0]
    rays = offline.fan_rays() @ rotation.T
    one, other = (surface.cast(np.array([1.0, 0.0, -0.4]), rays) for surface in (seabed, fine))
    both = np.isfinite(one) & np.isfinite(other) & (other < 11.0)
    assert both.sum() > 4000
    assert np.abs(one[both] - other[both]).max() < 1e-3


def test_sonar_sees_the_motion_of_bedforms():
    # The vessel lies still, the crests move 0.4 m from the first second to the last one.
    motion, mount = straight_line(speed=0.0, duration=12.0, yaw=0.0), sonar_mount()
    forms = Bedforms(0.2, 1.6, direction_deg=-90.0, speed=0.05, irregular=0.0)
    ways = np.arange(0.0, 1.6, 0.01)

    def compare(bedforms):
        """Median distance [m] of the points of both seconds from the pattern, for ways that it
        moved."""
        pings = offline.simulate_sonar(
            flat(-3.0), motion, mount, 0.0, 9.1, materials=no_materials(), seed=3,
            surface_reflection=0.0, bottom_reflection=0.0, workers=2, bedforms=bedforms)
        echo = pings['power'] > 16.0
        time = np.repeat(pings['ping_time'], pings['ping_size'])[echo]
        distance = 0.5 * 1488.95 * pings['tof'][echo]
        angle = pings['angle'][echo] + math.radians(45.0)
        lateral, z = distance * np.sin(angle), -0.5 - distance * np.cos(angle)
        result = []
        for start in (0.0, 8.0):                    # to starboard, that is to the south
            near = (lateral > 1.0) & (lateral < 6.0) & (time >= start) & (time < start + 1.0)
            assert near.sum() > 1000
            result.append(np.array([np.median(np.abs(z[near] + 3.0 - forms.relief(
                0.4, way - lateral[near], 0.0))) for way in ways]))
        return result

    for errors, way in zip(compare(forms), (0.025, 0.425)):
        assert ways[errors.argmin()] == pytest.approx(way, abs=0.03)
        assert errors.min() < 0.02 and errors.max() > 0.08
    # Flat ground does not fit to any place of the pattern.
    assert np.ptp(compare(None)[0]) < 0.02


@needs_terrain
def test_crests_of_a_survey_stay_sand():
    # The material map takes points above its ground for objects, but not those on bedforms.
    materials = MaterialMap('nbs_surf_epoch0', share_dir=str(PACKAGE))
    raster = materials.surface
    materials = materials.with_heights(np.full(raster.z.shape, -3.0))
    sand = raster.cls == materials.table.id('sand_seabed')
    row, column = np.argwhere(sand)[np.sum(sand) // 2]
    place = [raster.x_west + raster.dx * column, raster.y_north - raster.dx * row, 0.0]
    motion = offline.Motion(np.array([0.0, 2.0]), np.tile(place, (2, 1)),
                            np.tile([0.0, 0.0, 0.0, 1.0], (2, 1)))
    pings = offline.simulate_sonar(
        flat(-3.0, 400), motion, sonar_mount(), 0.0, 1.0, materials=materials, seed=3, workers=2,
        bedforms=Bedforms(0.4, 3.2, direction_deg=-90.0))
    assert np.mean(pings['label'][:, 0] == materials.table.id('sand_seabed')) > 0.5
    assert not np.any(pings['label'][:, 0] == materials.object_id)
