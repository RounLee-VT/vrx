"""Tests of the survey conditions and their application to a world file."""

import math
import os
import re
from xml.etree import ElementTree

import pytest
import yaml

from vrx_gz import survey_conditions

PACKAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
CONFIG = os.path.join(PACKAGE, 'config', 'survey_conditions.yaml')
WORLD = os.path.join(PACKAGE, 'worlds', 'nbs_surf_epoch0.sdf')


def load(name, overrides=''):
    return survey_conditions.load(name, overrides, CONFIG)


def wave_parameters(text):
    message = re.search(r'topic="/vrx/wavefield/parameters".*?</message>', text, re.S).group()
    return dict(survey_conditions.WAVE_PARAMETER.findall(message))


def test_every_set_loads():
    with open(CONFIG) as f:
        table = yaml.safe_load(f)
    for name in table['sets']:
        for gnss in table['gnss']:
            conditions = load(name, f'gnss={gnss}')
            assert conditions['gnss'] == table['gnss'][gnss]


def test_overrides():
    conditions = load('moderate', 'waves.period=4 water_level=0.3 time_offset.lidar=-0.01')
    assert conditions['waves']['period'] == 4
    assert conditions['waves']['significant_height'] == 0.5
    assert conditions['water_level'] == 0.3
    assert conditions['time_offset'] == {'lidar': -0.01, 'sonar': 0.0, 'gnss': 0.0, 'imu': 0.0}


def test_whole_numbers():
    """ROS nodes stop if a parameter of type double gets an integer."""
    conditions = load('moderate', 'water_level=1 time_offset.gnss=1 gnss=rtk_interrupted')
    assert isinstance(conditions['water_level'], float)
    assert isinstance(conditions['time_offset']['gnss'], float)
    for sensor in ('gnss', 'imu'):
        assert not any(isinstance(v, int) for v in conditions[sensor].values())


@pytest.mark.parametrize('name, overrides', [
    ('moderate', 'wave.period=4'), ('moderate', 'waves.hs=4'), ('moderate', 'gnss=good'),
    ('moderate', 'imu=good'),
    ('moderate', 'waves=4'), ('moderate', 'water_level'), ('stormy', '')])
def test_mistakes_are_refused(name, overrides):
    with pytest.raises(ValueError):
        load(name, overrides)


def test_own_file(tmp_path):
    path = tmp_path / 'mine.yaml'
    path.write_text('waves: {significant_height: 0.8}\nwater_level: -0.2\n')
    conditions = load(str(path))
    assert conditions['waves']['significant_height'] == 0.8
    assert conditions['water_level'] == -0.2


def test_world_file_unchanged_by_default(tmp_path):
    target = tmp_path / 'world.sdf'
    resolved = survey_conditions.write_world(WORLD, target, load('world'), 1)
    with open(WORLD) as f:
        before = wave_parameters(f.read())
    after = wave_parameters(target.read_text())
    assert before.keys() == after.keys()
    for key in before:
        assert yaml.safe_load(after[key]) == yaml.safe_load(before[key])
    assert resolved['waves']['significant_height'] == 0.5
    assert resolved['wind']['speed'] == 0.0


def test_world_file_with_conditions(tmp_path):
    target = tmp_path / 'world.sdf'
    survey_conditions.write_world(
        WORLD, target, load('rough', 'water_level=0.4 waves.direction_deg=-60'), 7,
        [0.1, 0.2, 0.3])
    text = target.read_text()
    waves = {k: yaml.safe_load(v) for k, v in wave_parameters(text).items()}
    assert waves['model'] == 'JONSWAP' and waves['seed'] == 7 and waves['number'] == 100
    assert waves['significant_height'] == 1.0 and waves['period'] == 4.5
    assert waves['direction'] == pytest.approx(math.radians(-60))
    assert waves['depth'] == pytest.approx(2.5)        # 2.1 m plus the tide
    assert '<pose>0 0 0.4 0 0 0</pose>' in text
    assert float(re.search('<wind_direction>(.*?)<', text).group(1)) == pytest.approx(-60)
    assert '<wind_mean_velocity>8.7<' in text and '<random_seed>7<' in text
    assert '<coeff_vector>0.1 0.2 0.3<' in text


def test_window_opens_at_the_vessel(tmp_path):
    target = tmp_path / 'world.sdf'
    survey_conditions.write_world(WORLD, target, load('world'), 1, start=(-60.0, 43.0))
    before, after = ([float(v) for v in ElementTree.parse(f).findtext('.//camera_pose').split()]
                     for f in (WORLD, target))
    x, y, z, roll, pitch, yaw = after
    assert [roll, pitch, yaw] == pytest.approx(before[3:], abs=1e-3)
    to_water = z / math.tan(pitch)      # to where the middle of the view meets the water
    assert (x + to_water * math.cos(yaw), y + to_water * math.sin(yaw)) == pytest.approx(
        (-60.0, 43.0), abs=0.1)
    assert math.hypot(to_water, z) == pytest.approx(survey_conditions.VIEW_DISTANCE, abs=0.1)


def test_speed_of_the_simulation(tmp_path):
    target = tmp_path / 'world.sdf'
    for given, expected in ((None, 1.0), (8.0, 8.0)):
        survey_conditions.write_world(WORLD, target, load('world'), 1, real_time_factor=given)
        factor = ElementTree.parse(target).findtext('world/physics/real_time_factor')
        assert float(factor) == expected
