"""Repeated surveys: launch arguments of all runs and a summary of their recordings."""

from pathlib import Path

from nav_msgs.msg import Odometry
import numpy as np
from rclpy.serialization import deserialize_message
import rosbag2_py
from sensor_msgs.msg import BatteryState
from std_msgs.msg import String
import yaml

from vrx_gz.path_following import read_lines
from vrx_gz.ros_helpers import seconds

ODOMETRY = '/wamv/ground_truth/odometry'
LEG = '/wamv/survey/leg'
BATTERY = '/wamv/battery'
# Topics of the sensors that ranging:=false switches off (coastal_survey.launch.py)
RANGING_TOPICS = '/wamv/sensors/lidars', '/wamv/sensors/sonars'
COUNTS = {
    'lidar_scans': '/wamv/sensors/lidars/lidar_wamv_sensor/points_filtered',
    'sonar_pings': '/wamv/sensors/sonars/omniscan3d/points',
    'gnss_fixes': '/wamv/sensors/gps/gps/fix'}


def read_runs(path, allowed):
    """Launch arguments of each run by its name '<run>_seed<n>', from a YAML file.

    The file has the keys `common` (launch arguments of all runs), `seeds` (list)
    and `runs` (name: launch arguments). Arguments of a run replace common ones.

    allowed   names of the arguments; others are refused, since ros2 launch would
              ignore them and make a survey that was not asked for
    """
    with open(path) as f:
        config = yaml.safe_load(f)
    if min(config['seeds']) < 1:
        raise ValueError('seeds must be 1 or more')
    runs = {name: {**config.get('common', {}), **(own or {})}
            for name, own in config['runs'].items()}
    for name, arguments in runs.items():
        wrong = [key for key, value in arguments.items() if key not in allowed or value is None]
        if wrong:
            raise ValueError(f'run {name}: {wrong} unknown, without value or set by '
                             'run_surveys.py itself (a list needs quotes: lines: "3,4")')
    return {f'{name}_seed{seed}': {**arguments, 'seed': seed}
            for name, arguments in runs.items() for seed in config['seeds']}


def read_messages(bag, types):
    """Messages of a recording by topic as lists of (time [s], message).

    types   message class by topic
    """
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id='mcap'),
                rosbag2_py.ConverterOptions('', ''))
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(types)))
    messages = {topic: [] for topic in types}
    while reader.has_next():
        topic, data, nanoseconds = reader.read_next()
        messages[topic].append((nanoseconds * 1e-9, deserialize_message(data, types[topic])))
    return messages


def cross_track_errors(times, positions, legs, lines):
    """Distances of the vessel from the survey lines [m] while it followed them.

    times, positions   true trajectory, (n,) and (n, 2)
    legs               (time, name) whenever another leg began
    lines              Leg by its name
    """
    ends = [t for t, _ in legs[1:]] + [np.inf]
    errors = [lines[name].locate(position)[1]
              for (start, name), end in zip(legs, ends) if name in lines
              for position in positions[(times >= start) & (times < end)]]
    return np.array(errors)


def summarize(folder, topics):
    """Main numbers of a recording made with record:=folder, from the ground truth.

    topics   those that should have messages
    """
    folder = Path(folder)
    if not (folder / 'bag' / 'metadata.yaml').exists():
        return {'status': 'no recording'}
    survey = yaml.safe_load((folder / 'survey.yaml').read_text())
    arguments = survey['arguments']
    metadata = yaml.safe_load((folder / 'bag' / 'metadata.yaml').read_text())
    count = {t['topic_metadata']['name']: t['message_count'] for t in
             metadata['rosbag2_bagfile_information']['topics_with_message_count']}
    summary = {'status': 'incomplete', 'version': survey['version'], 'world': survey['world'],
               'vessel': survey['vessel'], 'seed': survey['seed'],
               'missing_topics': ' '.join(t for t in topics if not count.get(t) and not (
                   arguments.get('ranging', 'true').lower() != 'true'
                   and t.startswith(RANGING_TOPICS)))}
    summary.update({name: count.get(topic, 0) for name, topic in COUNTS.items()})

    messages = read_messages(folder / 'bag', {ODOMETRY: Odometry, LEG: String,
                                              BATTERY: BatteryState})
    poses = [m for _, m in messages[ODOMETRY]]
    if not poses:
        return summary
    times = np.array([seconds(m.header.stamp) for m in poses])
    positions = np.array([[m.pose.pose.position.x, m.pose.pose.position.y] for m in poses])
    each_second = np.arange(times[0], times[-1], 1.0)   # leaves out the motion in the waves
    track = np.stack([np.interp(each_second, times, p) for p in positions.T], axis=1)
    summary['duration_s'] = round(times[-1] - times[0], 1)
    summary['distance_m'] = round(np.hypot(*np.diff(track, axis=0).T).sum(), 1)

    batteries = [m for _, m in messages[BATTERY]]
    if batteries:
        summary['energy_wh'] = round(
            (batteries[0].charge - batteries[-1].charge) * batteries[0].voltage, 2)

    legs = [(t, m.data) for t, m in messages[LEG]]
    if legs and legs[-1][1] in ('finished', 'capsized'):
        summary['status'] = legs[-1][1]
    if (folder / 'transects.yaml').exists():
        lines = read_lines(folder / 'transects.yaml', arguments['lines'],
                           float(arguments['line_offset']))
        errors = cross_track_errors(times, positions, legs, {leg.name: leg for leg in lines})
        if len(errors):
            summary['cross_track_rms_m'] = round(np.sqrt(np.mean(errors ** 2)), 3)
            summary['cross_track_max_m'] = round(np.abs(errors).max(), 3)
    return summary
