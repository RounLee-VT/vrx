"""Tests of LiDAR and sonar for a known motion. They need open3d, which is optional."""

from importlib.util import find_spec
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from vrx_gz import offline_sensors as offline
from vrx_gz.coastal_materials import MaterialMap

pytestmark = pytest.mark.skipif(find_spec('open3d') is None, reason='open3d is not installed')
PACKAGE = Path(__file__).resolve().parents[1]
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


def test_world_file():
    surface = offline.WorldSurface.from_world('nbs_surf_epoch1', str(PACKAGE))
    z = np.load(PACKAGE / 'worlds/coastal/ground_truth/nbs_surf_epoch1.npz')['z']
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


def test_other_heights_keep_their_materials():
    materials = MaterialMap('nbs_surf_epoch0', share_dir=str(PACKAGE))
    raised = materials.with_heights(materials.surface.z + 1.0)
    row, column = 250, 320
    point = np.array([[column - 320.0, 320.0 - row, materials.surface.z[row, column] + 1.0]])
    assert raised.classify(point)[0][0] == materials.surface.cls[row, column]
    assert materials.classify(point)[0][0] == materials.object_id
