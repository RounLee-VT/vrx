"""The vessel files of wamv_gazebo give complete robots that float as stated."""

import math
import os
import xml.etree.ElementTree as ElementTree

from ament_index_python.packages import get_package_share_directory
import pytest
import xacro
import yaml

from vrx_gz.model import without_rendering

URDF = os.path.join(get_package_share_directory('wamv_gazebo'), 'urdf')
VESSELS = sorted(f[:-5] for f in os.listdir(os.path.join(URDF, 'vessels')) if f.endswith('.yaml'))
DENSITY = 1014.0    # water of the coastal worlds [kg/m^3]


def load(name):
    """Vessel file and expanded robot description."""
    with open(os.path.join(URDF, 'vessels', f'{name}.yaml')) as f:
        vessel = yaml.safe_load(f)
    document = xacro.process_file(os.path.join(URDF, 'wamv_survey.urdf.xacro'),
                                  mappings={'vessel': name, 'vrx_sensors_enabled': 'true'})
    return vessel, ElementTree.fromstring(document.toxml())


def lidar_scan(robot, axis):
    """Samples, first and last angle [rad] of the LiDAR."""
    lidar = next(s for s in robot.iter('sensor') if s.get('name') == 'lidar_wamv_sensor')
    return [float(lidar.find(f'ray/scan/{axis}/{tag}').text)
            for tag in ('samples', 'min_angle', 'max_angle')]


def displacement(hull, draft):
    """Mass of the water displaced by both demihulls [kg]."""
    if 'radius' in hull:
        r = hull['radius']
        area = (r * r * math.acos((r - draft) / r)
                - (r - draft) * math.sqrt(2 * r * draft - draft ** 2))
    else:
        area = hull['width'] * draft
    return 2 * DENSITY * hull['length'] * area


@pytest.mark.parametrize('name', VESSELS)
def test_draft_carries_the_vessel(name):
    vessel, robot = load(name)
    mass = sum(float(m.get('value')) for m in robot.iter('mass'))
    assert displacement(vessel['hull'], vessel['hull']['draft']) == pytest.approx(mass, rel=0.03)


@pytest.mark.parametrize('name', VESSELS)
def test_lidar_is_an_os1_64(name):
    robot = load(name)[1]
    columns, left, right = lidar_scan(robot, 'horizontal')
    rings, down, up = lidar_scan(robot, 'vertical')
    assert rings == 64
    assert [math.degrees(down), math.degrees(up)] == pytest.approx([-21.2, 21.2])
    # One turn without a direction twice, about as many columns as the mode 2048x10
    assert right - left == pytest.approx(2 * math.pi * (1 - 1 / columns))
    assert columns == pytest.approx(2048, rel=0.005)
    # More than 512 columns per 90 deg: Gazebo renders depth maps with 1024 pixels
    assert int(columns / 4) > 512


@pytest.mark.parametrize('name', VESSELS)
def test_shared_memory_holds_lidar_snapshots(name):
    """With the default of Fast DDS, an eighth of one, up to 1.4 % were lost."""
    robot = load(name)[1]
    points = lidar_scan(robot, 'horizontal')[0] * lidar_scan(robot, 'vertical')[0]
    profile = ElementTree.parse(os.path.join(
        get_package_share_directory('vrx_gz'), 'config', 'fastdds_large_messages.xml'))
    segment = next(e for e in profile.iter() if e.tag.endswith('segment_size'))
    assert int(segment.text) > 3 * 32 * points      # 32 bytes per point


@pytest.mark.parametrize('name', VESSELS)
def test_links_and_thrusters(name):
    vessel, robot = load(name)
    links = {link.get('name') for link in robot.iter('link')}
    for sensor in ('front_camera_link', 'gps_wamv_link', 'imu_wamv_link', 'lidar_wamv_link',
                   'omniscan3d_link'):
        assert f'wamv/{sensor}' in links
    thrusters = [p for p in robot.iter('plugin') if p.get('name') == 'gz::sim::systems::Thruster']
    assert [p.find('topic').text for p in thrusters] == ['thrusters/left/thrust',
                                                         'thrusters/right/thrust']
    joints = {j.get('name') for j in robot.iter('joint')}
    assert all(p.find('joint_name').text in joints for p in thrusters)
    for p in thrusters:
        assert float(p.find('max_thrust_cmd').text) >= vessel['thrusters']['max_thrust']
    positions = [[float(v) for v in j.find('origin').get('xyz').split()]
                 for j in robot.iter('joint') if j.find('origin') is not None]
    assert vessel['thrusters']['left'] in positions
    assert vessel['thrusters']['right'] in positions


def test_without_rendering():
    _, robot = load('wamv16')
    slow = ElementTree.fromstring(without_rendering(ElementTree.tostring(robot, 'unicode')))
    rates = {sensor.get('type'): (float(sensor.findtext('update_rate')),
                                  float(same.findtext('update_rate')))
             for sensor, same in zip(slow.iter('sensor'), robot.iter('sensor'))
             if sensor.find('update_rate') is not None}
    assert {kind for kind, (new, _) in rates.items() if new < 1e-3} == {
        'camera', 'gpu_ray', 'gpu_lidar'}
    assert all(new == old for new, old in rates.values() if new >= 1e-3) and 'imu' in rates
    assert len(list(slow.iter())) == len(list(robot.iter()))
