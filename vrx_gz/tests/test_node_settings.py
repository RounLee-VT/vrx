"""Parameters of the sensor nodes that are changed while the nodes run (ros2 param set)."""

import importlib.util
from pathlib import Path

from builtin_interfaces.msg import Time
import numpy as np
import pytest
import rclpy
from rclpy.parameter import Parameter
from std_msgs.msg import Header

from vrx_gz.ros_helpers import make_cloud

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
FIELDS = [('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4'), ('ring', '<u2')]


@pytest.fixture
def make_node():
    """Node of a script, in a ROS domain away from a running simulation."""
    rclpy.init(domain_id=77)
    nodes = []

    def make(script, name):
        spec = importlib.util.spec_from_file_location(script, SCRIPTS / f'{script}.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        nodes.append(getattr(module, name)())
        return nodes[-1]

    yield make
    for node in nodes:
        node.destroy_node()
    rclpy.shutdown()


def organised_cloud(points, milliseconds):
    """Message of a grid of points (rows, columns, 3) at a time."""
    records = np.zeros(points.shape[:2], dtype=FIELDS)
    records['x'], records['y'], records['z'] = np.moveaxis(points, -1, 0)
    records['ring'] = np.arange(len(points))[:, None]
    header = Header(stamp=Time(sec=1, nanosec=1_000_000 * milliseconds), frame_id='sensor')
    cloud = make_cloud(header, records.ravel())
    cloud.height, cloud.width = points.shape[:2]
    cloud.row_step = cloud.point_step * cloud.width
    return cloud


def test_lidar_uses_the_present_limit_of_the_reflectivity(make_node):
    node = make_node('lidar_sim', 'LidarSim')
    azimuth, elevation = np.meshgrid(np.radians(np.arange(0.0, 360.0, 2.0)),
                                     np.radians(np.linspace(-10.0, 10.0, 16)))
    points = 20.0 * np.stack([np.cos(elevation) * np.cos(azimuth),
                              np.cos(elevation) * np.sin(azimuth), np.sin(elevation)], axis=-1)
    pose = (np.eye(3), np.array([0.0, 0.0, 10.0]))      # above the water
    returns, original = [], node.filter

    def count(*arguments):
        returns.append(original(*arguments))
        return returns[-1]

    node.filter = count
    for i, limit in enumerate((0.0, 1e6, 0.0)):
        node.set_parameters([Parameter('detection_min_reflectivity', value=limit)])
        node.process(organised_cloud(points, 20 * (i + 1)), pose)
    block = 16 * 180 // 5                               # a fifth of the columns per snapshot
    assert [len(r) for r in returns] == [block, 0, block]


def test_sonar_uses_the_present_water_level(make_node):
    node = make_node('omniscan3d_sim', 'Omniscan3DSim')
    across = np.radians(np.linspace(-55.0, 55.0, 601))
    along = np.radians([-0.4, 0.0, 0.4])
    points = 3.0 * np.stack(np.broadcast_arrays(1.0, np.tan(across), np.tan(along)[:, None]),
                            axis=-1)                    # flat ground 3 m below the sonar
    down = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    pose = (down, np.array([0.0, 0.0, -1.0]))           # 1 m below the water surface
    echoes = []
    node.publish = lambda header, up, signal, found, material: echoes.append(
        np.count_nonzero(found['ray'] >= 0))
    for i, level in enumerate((0.0, -5.0, 0.0)):
        node.set_parameters([Parameter('water_level', value=level)])
        node.process(organised_cloud(points, 100 * (i + 1)), pose, pose)
    assert echoes[0] > 50 and echoes[1] == 0 and echoes[2] > 50
