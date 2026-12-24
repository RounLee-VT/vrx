"""Conditions of a survey: waves, water level, current, wind, GNSS and IMU quality.

The format is described in config/survey_conditions.yaml. The launch file loads
a set of conditions and applies it to the world file, the vessel and the sensor
nodes.
"""

import copy
import math
import os
import re
import xml.etree.ElementTree as ElementTree

import yaml


def as_float(value):
    """ROS parameters of type double refuse whole numbers without a decimal point."""
    whole = isinstance(value, int) and not isinstance(value, bool)
    return float(value) if whole else value


def merge(base, changes, where=''):
    """Copy of the nested dict `base` with `changes` applied. Keys that `base`
    does not have are refused, so that a typing error cannot go unnoticed."""
    result = copy.deepcopy(base)
    for key, value in changes.items():
        if key not in base:
            raise ValueError(f"unknown survey condition '{where}{key}', "
                             f'use one of {sorted(base)}')
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"survey condition '{where}{key}' needs {sorted(base[key])}")
            value = merge(base[key], value, f'{where}{key}.')
        result[key] = as_float(value) if isinstance(base[key], float) else value
    return result


def parse_overrides(text):
    """'waves.period=4 water_level=0.3' as a nested dict."""
    result = {}
    for item in text.split():
        path, separator, value = item.partition('=')
        if not separator:
            raise ValueError(f"'{item}' is not of the form key=value")
        *parents, key = path.split('.')
        level = result
        for parent in parents:
            level = level.setdefault(parent, {})
        level[key] = yaml.safe_load(value)
    return result


def load(name, overrides='', config=None):
    """Complete conditions for a set name or the path of a file with one set."""
    if config is None:
        from ament_index_python.packages import get_package_share_directory
        config = os.path.join(get_package_share_directory('vrx_gz'), 'config',
                              'survey_conditions.yaml')
    with open(config) as f:
        table = yaml.safe_load(f)
    if name in table['sets']:
        chosen = table['sets'][name]
    elif os.path.isfile(name):
        with open(name) as f:
            chosen = yaml.safe_load(f) or {}
    else:
        raise ValueError(f"no survey conditions '{name}': use one of "
                         f"{list(table['sets'])} or the path of a file")
    conditions = merge(merge(table['defaults'], chosen), parse_overrides(overrides))
    for sensor in ('gnss', 'imu'):
        name, entries = conditions[sensor], table[sensor]
        if name not in entries:
            raise ValueError(f"no entry '{name}' for {sensor}, use one of {list(entries)}")
        conditions[sensor] = {key: as_float(value) for key, value in entries[name].items()}
    return conditions


VIEW_DISTANCE = 40.0    # between the vessel and the first view of the Gazebo window [m]

# One parameter of the wavefield message in a world file (protobuf text format)
WAVE_PARAMETER = re.compile(
    r'key:\s*"(\w+)"\s*value\s*\{\s*type:\s*\w+\s+\w+:\s*("[^"]*"|[^\s}]+)\s*\}')


def world_origin(world_file):
    """Latitude, longitude [deg] and altitude [m] of the origin of a world."""
    origin = ElementTree.parse(world_file).find('.//spherical_coordinates')
    return [float(origin.findtext(k)) for k in ('latitude_deg', 'longitude_deg', 'elevation')]


def write_world(source, target, conditions, seed, wind_coefficients=None, start=None,
                real_time_factor=None):
    """Write a copy of the world file `source` with the given conditions.

    start: x, y of the vessel. The Gazebo window opens there, with the view
    direction of the world file.
    real_time_factor: highest speed of the simulation. None: that of the world file

    Fills in the conditions that were left to the world file and returns them.
    """
    conditions = copy.deepcopy(conditions)
    tree = ElementTree.parse(source)
    level = conditions['water_level']

    message = next(m for m in tree.iter('message')
                   if m.get('topic') == '/vrx/wavefield/parameters')
    waves = {key: yaml.safe_load(value) for key, value in WAVE_PARAMETER.findall(message.text)}
    if waves.get('model') != 'JONSWAP':
        raise ValueError(f'{source} has no JONSWAP wavefield')
    if conditions['waves']['depth'] is None and waves['depth'] > 0:
        # The depth in the world file belongs to water level zero.
        waves['depth'] = max(waves['depth'] + level, 0.5)
    for key, value in conditions['waves'].items():
        if value is not None and key != 'direction_deg':
            waves[key] = value
    if conditions['waves']['direction_deg'] is not None:
        waves['direction'] = math.radians(conditions['waves']['direction_deg'])
    waves['seed'] = seed
    integers = ('number', 'seed')
    text = ['params { key: "model" value { type: STRING string_value: '
            f'"{waves.pop("model")}" }} }}']
    for key, value in waves.items():
        kind = 'INT32 int_value' if key in integers else 'DOUBLE double_value'
        value = int(value) if key in integers else float(value)
        text.append(f'params {{ key: "{key}" value {{ type: {kind}: {value} }} }}')
    message.text = '\n'.join(text)

    water = next(i for i in tree.iter('include') if i.findtext('uri') == 'irregular_waves')
    water.find('pose').text = f'0 0 {level} 0 0 0'

    wind = conditions['wind']
    if wind['direction_deg'] is None:
        wind['direction_deg'] = round(math.degrees(waves['direction']), 3)
    plugin = next(p for p in tree.iter('plugin') if p.get('name') == 'vrx::USVWind')
    for tag, value in (('wind_direction', wind['direction_deg']),
                       ('wind_mean_velocity', wind['speed']),
                       ('var_wind_gain_constants', wind['gust_std']),
                       ('var_wind_time_constants', wind['gust_time']),
                       ('random_seed', seed)):
        plugin.find(tag).text = str(value)
    if wind_coefficients is not None:
        plugin.find('wind_obj/coeff_vector').text = ' '.join(str(c) for c in wind_coefficients)

    if start is not None:
        camera = tree.find('.//camera_pose')
        roll, pitch, yaw = (float(v) for v in camera.text.split()[3:])
        back = VIEW_DISTANCE * math.cos(pitch)
        view = (start[0] - back * math.cos(yaw), start[1] - back * math.sin(yaw),
                level + VIEW_DISTANCE * math.sin(pitch), roll, pitch, yaw)
        camera.text = ' '.join(f'{v:.3f}' for v in view)

    if real_time_factor is not None:
        tree.find('world/physics/real_time_factor').text = str(real_time_factor)

    tree.write(target)
    conditions['waves'] = {
        'direction_deg': round(math.degrees(waves.pop('direction')), 3),
        **{key: value for key, value in waves.items() if key != 'seed'}}
    return conditions
