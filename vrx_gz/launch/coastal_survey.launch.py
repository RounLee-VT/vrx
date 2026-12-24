"""Launch a coastal survey world (vrx_gz/worlds) with a survey vessel.

  ros2 launch vrx_gz coastal_survey.launch.py world:=nbs_surf_epoch0
  ros2 launch vrx_gz coastal_survey.launch.py world:=cliff_coast_epoch0 rviz:=false
  ros2 launch vrx_gz coastal_survey.launch.py world:=ocean_view_norfolk headless:=true
  ros2 launch vrx_gz coastal_survey.launch.py world:=claytor_lake_calm x:=0 y:=0 yaw:=0
  ros2 launch vrx_gz coastal_survey.launch.py conditions:=moderate seed:=2 \\
      set:="water_level=0.3 gnss=rtk_interrupted"
  ros2 launch vrx_gz coastal_survey.launch.py vessel:=blueboat transects:=auto lines:=3,4
  ros2 launch vrx_gz coastal_survey.launch.py transects:=auto pose:=gnss \\
      record:=/data/run1 exit_when_done:=true headless:=true rviz:=false
  ros2 launch vrx_gz coastal_survey.launch.py transects:=auto ranging:=false \\
      record:=/data/motion1 exit_when_done:=true headless:=true rviz:=false

Waves, tide, current, wind, GNSS and IMU quality and time stamp errors come from
config/survey_conditions.yaml. The world file with these conditions, the robot
description and a summary (survey.yaml) are kept in the log folder of the launch.

With transects:=auto the vessel follows the survey lines of the world
(config/*_survey_transects.yaml) from the start of the first one; with
transects:=plan it waits for a nav_msgs/Path on /wamv/survey/plan.

Besides the standard VRX bridges this starts:
  * /wamv/sensors/lidars/lidar_wamv_sensor/points contains uncompensated raw
    sequential sweeps with a per-point 'time' field by default. The original
    instantaneous Gazebo snapshots are available as .../points_instantaneous.
    Set lidar_scan_mode:=instantaneous to output single-time scans with time=0.
  * static TF wamv/base_link -> wamv/wamv/base_link, joining the world pose
    tree (pose_tf_broadcaster) with the robot_state_publisher / sensor tree,
    so everything resolves in the 'world' frame
  * ground truth, all in the world frame, 50 Hz and with equal stamps:
    /wamv/ground_truth/odometry (nav_msgs/Odometry), .../water_surface
    (PoseStamped, height and tilt of the water at the hull), .../water_velocity
    (TwistStamped, waves plus current at the hull), .../current and .../wind
    (TwistStamped)
  * gnss_sim: /wamv/sensors/gps/gps/fix with receiver errors; the exact
    position is /wamv/ground_truth/gps/fix
  * imu_sim: /wamv/sensors/imu/imu/data with noise, bias and errors of the
    orientation; /wamv/ground_truth/imu has none
  * lidar_sim: /wamv/sensors/lidars/lidar_wamv_sensor/points_filtered
    (same time-sliced scan as a near-IR LiDAR would report it: no below-water
    or own-hull returns, material-dependent intensity, detection limit)
  * omniscan3d_sim: /wamv/sensors/sonars/omniscan3d/points (x y z angle tof pwr
    pt_type material path), .../os3d_point_set and .../end_ping_info (Cerulean
    Ping Protocol packets, ids 3104 and 3010), from echoes at signal level
  * battery_sim: /wamv/battery (sensor_msgs/BatteryState), energy used by the
    thrusters and the hotel load of the vessel
  * path_follower (with transects:=...): thrust commands, /wamv/survey/...
  * ros2 bag record of the topics in config/survey_recording.yaml (record:=...)
  * RViz with config/coastal_survey.rviz (rviz:=true, default)

See vrx_gz/worlds/coastal/README.md.
"""

import json
import math
import os
import shutil

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, LogInfo,
                            OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.logging import launch_config
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

import vrx_gz.launch
from vrx_gz import path_following
from vrx_gz import survey_conditions
from vrx_gz import water as water_properties
from vrx_gz.model import Model
from vrx_gz.survey_batch import RANGING_TOPICS


FASTEST = 8.0           # real-time factor without LiDAR, sonar and camera


def launch(context, known_arguments):
    cfg = lambda k: LaunchConfiguration(k).perform(context)  # noqa: E731
    share = get_package_share_directory('vrx_gz')
    world = os.path.splitext(cfg('world'))[0]
    headless = cfg('headless').lower() == 'true'
    paused = cfg('paused').lower() == 'true'
    sim_mode = cfg('sim_mode')
    lidar_scan_mode = cfg('lidar_scan_mode').lower()
    if lidar_scan_mode not in ('sequential', 'instantaneous'):
        raise ValueError('lidar_scan_mode must be sequential or instantaneous')
    ranging = cfg('ranging').lower() == 'true'

    seed = int(cfg('seed'))
    if seed < 1:                # the wind plugin takes 0 for a random seed
        raise ValueError('seed must be 1 or more')
    wamv_share = get_package_share_directory('wamv_gazebo')
    vessel_file = os.path.join(wamv_share, 'urdf', 'vessels', f"{cfg('vessel')}.yaml")
    with open(vessel_file) as f:
        vessel = yaml.safe_load(f)
    conditions = survey_conditions.load(cfg('conditions'), cfg('set'))
    log_dir = launch_config.log_dir
    if cfg('record'):
        log_dir = os.path.abspath(os.path.expanduser(cfg('record')))
        os.makedirs(log_dir)        # fails if it exists: recordings are never overwritten
    water_level = conditions['water_level']
    water = conditions['water']
    if water['salinity'] is None:
        water['salinity'] = 0.0 if world.startswith('claytor_lake') else 20.0

    transects = cfg('transects')
    if transects == 'auto':     # lines of this world or of all its epochs
        transects = os.path.join(share, 'config', f'{world}_survey_transects.yaml')
        if not os.path.exists(transects):
            group = world.split('_')[0]
            transects = os.path.join(share, 'config', f'{group}_survey_transects.yaml')
    if transects not in ('', 'plan'):
        transects = os.path.abspath(os.path.expanduser(transects))
        shutil.copy(transects, os.path.join(log_dir, 'transects.yaml'))
    with open(os.path.join(share, 'config', 'coastal_spawn_poses.yaml')) as f:
        pose = list(yaml.safe_load(f).get(world, [0, 0, 0, 0, 0, 0]))
    if transects not in ('', 'plan'):
        first = path_following.read_lines(transects, cfg('lines'), float(cfg('line_offset')))[0]
        pose[:2] = first.start.tolist()
        pose[5] = first.direction
    for i, k in enumerate(['x', 'y', 'z', 'R', 'P', 'yaw']):
        if cfg(k) != '':
            pose[i] = float(cfg(k))
        elif k == 'z':
            pose[i] += water_level - vessel['hull']['draft']

    world_file = os.path.join(share, 'worlds', f'{world}.sdf')
    conditions = survey_conditions.write_world(
        world_file, os.path.join(log_dir, f'{world}.sdf'), conditions, seed, vessel['wind'],
        pose[:2], None if ranging else FASTEST)
    origin = survey_conditions.world_origin(world_file)
    with open(os.path.join(share, 'version.txt')) as f:
        version = f.read().strip()
    summary = {'version': version, 'world': world, 'origin': origin, 'vessel': cfg('vessel'),
               'seed': seed, 'conditions': conditions,
               'arguments': dict(context.launch_configurations)}
    with open(os.path.join(log_dir, 'survey.yaml'), 'w') as f:
        yaml.safe_dump(summary, f, sort_keys=False)

    urdf = cfg('urdf') or os.path.join(wamv_share, 'urdf', 'wamv_survey.urdf.xacro')
    robot = Model('wamv', 'wam-v', pose)
    robot.set_urdf(urdf)
    robot.rendering = ranging
    if sim_mode == 'full':
        robot.output_dir = log_dir
    if not cfg('urdf'):
        current = conditions['current']
        direction = math.radians(current['direction_deg'])
        robot.xacro_args = {
            'vessel': cfg('vessel'),
            'water_level': water_level,
            'water_density': round(water_properties.density(
                water['temperature'], water['salinity']), 1),
            'current': f"{current['speed'] * math.cos(direction):.4f} "
                       f"{current['speed'] * math.sin(direction):.4f}",
            'current_std': current['std'],
            'current_seed': seed,
            'sonar_tilt_deg': cfg('sonar_tilt')}
    # lidar_sim, gnss_sim and imu_sim publish realistic data under the original names.
    robot.topic_overrides = {
        'sensors/lidars/lidar_wamv_sensor/points':
            'sensors/lidars/lidar_wamv_sensor/points_instantaneous',
        'sensors/gps/gps/fix': 'ground_truth/gps/fix'}
    if not cfg('urdf'):         # another robot has the noise of its IMU in Gazebo
        robot.topic_overrides['sensors/imu/imu/data'] = 'ground_truth/imu'

    actions = [LogInfo(msg=f"Survey conditions: {os.path.join(log_dir, 'survey.yaml')}")]
    unknown = sorted(set(context.launch_configurations) - known_arguments)
    if unknown:                 # ros2 launch says nothing about misspelled arguments
        actions.append(LogInfo(msg=f'WARNING: no such arguments, ignored: {unknown}'))
    if 'GZ_IP' not in os.environ:
        # Gazebo announces its topics on every network interface. With several
        # of them (docker) the UDP buffers overflow and a bridge can miss its
        # topic for good, typically /clock. Set GZ_IP to connect other computers.
        actions.append(SetEnvironmentVariable('GZ_IP', '127.0.0.1'))
    actions += vrx_gz.launch.simulation(os.path.join(log_dir, world), headless, paused,
                                        f"--seed {seed} {cfg('extra_gz_args')}")
    large_messages = {}         # Fast DDS settings of the senders of LiDAR clouds
    if 'FASTRTPS_DEFAULT_PROFILES_FILE' not in os.environ:
        large_messages['FASTRTPS_DEFAULT_PROFILES_FILE'] = os.path.join(
            share, 'config', 'fastdds_large_messages.xml')
    actions += vrx_gz.launch.spawn(sim_mode, world, [robot], 'wamv', large_messages)
    if sim_mode in ('full', 'bridge'):
        actions += vrx_gz.launch.competition_bridges(world, False)
        actions.append(Node(
            package='ros_gz_bridge', executable='parameter_bridge',
            name='coastal_survey_bridge', output='screen',
            arguments=['/model/wamv/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry',
                       '/vrx/water/surface@geometry_msgs/msg/PoseStamped[gz.msgs.Pose',
                       '/vrx/water/velocity@geometry_msgs/msg/TwistStamped[gz.msgs.Twist',
                       '/vrx/water/current@geometry_msgs/msg/TwistStamped[gz.msgs.Twist',
                       '/vrx/wind/velocity@geometry_msgs/msg/TwistStamped[gz.msgs.Twist'],
            remappings=[('/model/wamv/odometry', '/wamv/ground_truth/odometry'),
                        ('/vrx/water/surface', '/wamv/ground_truth/water_surface'),
                        ('/vrx/water/velocity', '/wamv/ground_truth/water_velocity'),
                        ('/vrx/water/current', '/wamv/ground_truth/current'),
                        ('/vrx/wind/velocity', '/wamv/ground_truth/wind')]))
        actions.append(Node(
            package='tf2_ros', executable='static_transform_publisher',
            name='wamv_frame_join', output='log',
            arguments=['--frame-id', 'wamv/base_link',
                       '--child-frame-id', 'wamv/wamv/base_link'],
            parameters=[{'use_sim_time': True}]))
        if ranging:
            actions.append(Node(
                package='vrx_gz', executable='lidar_sim.py',
                name='lidar_sim', output='screen', additional_env=large_messages,
                parameters=[{'use_sim_time': True, 'world': world,
                             'water_level': water_level, 'margin': 0.0,
                             'self_box_min': [float(v) for v in vessel['sensors']['self_box'][0]],
                             'self_box_max': [float(v) for v in vessel['sensors']['self_box'][1]],
                             'time_offset': conditions['time_offset']['lidar'],
                             'range_noise': [0.0, 0.0] if cfg('urdf') else [0.005, 0.03],
                             'seed': seed, 'scan_mode': lidar_scan_mode}]))
            waves = {**conditions['waves'], 'seed': seed}
            actions.append(Node(
                package='vrx_gz', executable='omniscan3d_sim.py',
                name='omniscan3d_sim', output='screen',
                parameters=[{'use_sim_time': True, 'world': world,
                             'water_level': water_level,
                             'temperature': float(water['temperature']),
                             'salinity': float(water['salinity']),
                             'assumed_sound_speed': float(water['sonar_sound_speed'] or 0.0),
                             'wind_speed': float(conditions['wind']['speed']),
                             'waves': ParameterValue(json.dumps(waves), value_type=str),
                             'time_offset': conditions['time_offset']['sonar'],
                             'publish_channels': cfg('sonar_channels').lower() == 'true',
                             'seed': seed}]))
        gnss = dict(conditions['gnss'])
        gnss['outages'] = json.dumps(gnss.get('outages', []))
        actions.append(Node(
            package='vrx_gz', executable='gnss_sim.py',
            name='gnss_sim', output='screen',
            parameters=[{'use_sim_time': True, 'seed': seed,
                         'time_offset': conditions['time_offset']['gnss'], **gnss}]))
        if not cfg('urdf'):
            actions.append(Node(
                package='vrx_gz', executable='imu_sim.py',
                name='imu_sim', output='screen',
                parameters=[{'use_sim_time': True, 'seed': seed,
                             'time_offset': conditions['time_offset']['imu'],
                             **conditions['imu']}]))
        actions.append(Node(
            package='vrx_gz', executable='battery_sim.py',
            name='battery_sim', output='screen',
            parameters=[{'use_sim_time': True, 'vessel_file': vessel_file}]))
        if transects:
            follower = Node(
                package='vrx_gz', executable='path_follower.py',
                name='path_follower', output='screen',
                parameters=[{'use_sim_time': True, 'vessel_file': vessel_file,
                             'transects': '' if transects == 'plan' else transects,
                             'lines': ParameterValue(cfg('lines'), value_type=str),
                             'line_offset': float(cfg('line_offset')),
                             'speed': float(cfg('speed')), 'pose': cfg('pose'),
                             'origin': origin,
                             'exit_when_done': cfg('exit_when_done').lower() == 'true'}])
            actions.append(follower)
            if cfg('exit_when_done').lower() == 'true':
                actions.append(RegisterEventHandler(OnProcessExit(
                    target_action=follower,
                    on_exit=[EmitEvent(event=Shutdown(reason='survey finished'))])))
        if cfg('record'):
            with open(os.path.join(share, 'config', 'survey_recording.yaml')) as f:
                topics = [topic for topic in yaml.safe_load(f)
                          if ranging or not topic.startswith(RANGING_TOPICS)]
            actions.append(ExecuteProcess(
                cmd=['ros2', 'bag', 'record', '--use-sim-time', '--storage', 'mcap',
                     '--storage-preset-profile', 'zstd_fast',
                     '--output', os.path.join(log_dir, 'bag'), '--topics', *topics],
                name='recorder', output='screen'))
        if cfg('rviz').lower() == 'true':
            actions.append(Node(
                package='rviz2', executable='rviz2', name='rviz2', output='log',
                arguments=['-d', cfg('rviz_config') or
                           os.path.join(share, 'config', 'coastal_survey.rviz')],
                parameters=[{'use_sim_time': True}]))
    return actions


def generate_launch_description():
    args = [
        DeclareLaunchArgument('world', default_value='nbs_surf_epoch0',
                              description='claytor_lake_calm | cliff_coast_epoch{0,1,2} | '
                                          'nbs_surf_epoch{0,1,2} | ocean_view_norfolk'),
        DeclareLaunchArgument('conditions', default_value='world',
                              description='world | calm | light | moderate | rough | '
                                          'path of a YAML file (config/survey_conditions.yaml)'),
        DeclareLaunchArgument('set', default_value='',
                              description='single conditions, e.g. "water_level=0.3 gnss=single"'),
        DeclareLaunchArgument('seed', default_value='1',
                              description='random draw of waves, gusts and sensor errors, '
                                          '1 or more'),
        DeclareLaunchArgument('vessel', default_value='wamv16',
                              description='wamv16 | blueboat (wamv_gazebo/urdf/vessels)'),
        DeclareLaunchArgument('rviz', default_value='true',
                              description='start RViz with the survey layout'),
        DeclareLaunchArgument('sonar_tilt', default_value='0',
                              description='boresight of the sonar from the nadir to '
                                          'starboard [deg]'),
        DeclareLaunchArgument('sonar_channels', default_value='false',
                              description='publish the signal of the 16 sonar receivers'),
        DeclareLaunchArgument('lidar_scan_mode', default_value='sequential',
                              description='sequential (default) | instantaneous'),
        DeclareLaunchArgument('transects', default_value='',
                              description='follow survey lines: auto (those of the world) | '
                                          'path of a YAML file | plan (wait for a path)'),
        DeclareLaunchArgument('lines', default_value='',
                              description='ids of the lines, e.g. 3,4,5 (default: all)'),
        DeclareLaunchArgument('line_offset', default_value='0.0',
                              description='shift of all lines to their left [m]'),
        DeclareLaunchArgument('speed', default_value='1.0',
                              description='speed over ground on the lines [m/s]'),
        DeclareLaunchArgument('pose', default_value='ground_truth',
                              description='position used for steering: ground_truth | gnss | '
                                          'odometry topic'),
        DeclareLaunchArgument('exit_when_done', default_value='false',
                              description='stop everything after the last line'),
        DeclareLaunchArgument('record', default_value='',
                              description='new folder for a recording with all settings'),
        DeclareLaunchArgument('ranging', default_value='true',
                              description='false: no LiDAR, sonar and camera, several times '
                                          'faster (their data: vrx_gz/offline_sensors.py)'),
        DeclareLaunchArgument('rviz_config', default_value='',
                              description='RViz config (default: config/coastal_survey.rviz)'),
        DeclareLaunchArgument('sim_mode', default_value='full',
                              description='full | sim | bridge'),
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('paused', default_value='false'),
        DeclareLaunchArgument('extra_gz_args', default_value=''),
        DeclareLaunchArgument('urdf', default_value='',
                              description='another robot (xacro), with its own noise of IMU and '
                                          'LiDAR; without the conditions that act on the hull'),
    ]
    for k in ['x', 'y', 'z', 'R', 'P', 'yaw']:
        args.append(DeclareLaunchArgument(
            k, default_value='', description=f'spawn {k} override'))
    names = {argument.name for argument in args}
    return LaunchDescription(args + [OpaqueFunction(function=launch, args=[names])])
