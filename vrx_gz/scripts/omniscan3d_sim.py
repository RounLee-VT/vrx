#!/usr/bin/env python3
"""Simulated Cerulean Omniscan 3D 450 SS, from sound waves to point sets.

Gazebo only delivers the geometry: a fan of rays that is wider than the beam
of the sonar. For every ping this node covers the hit surfaces with point
scatterers and lets src/SonarAcoustics.cc add up their echoes as complex
pressure on the 16 receivers. A beamformer then finds the angle of the strongest
echo in every range step. Speckle, the limited angular resolution, noise, echoes
over the water surface and the seafloor, and the motion of the vessel until an
echo arrives therefore act on the points as in a real sonar.

One angle per range step is what the device reports: in its four public
recordings all travel times are different, and no angle is beyond 59 deg. Of two
echoes from the same range, one to port and one to starboard, only the stronger
one becomes a point. This matters most for a sonar that looks straight down.

Outputs, with the time of transmission as stamp:
  points           PointCloud2 in the sensor frame (x boresight, y positive
                   angles, z aft): x y z angle tof pwr pt_type, and as ground
                   truth: material (config/coastal_materials.yaml) and path
                   (0 direct echo, 1 over the water surface, 2 over the
                   seafloor, 3 over both, -1 noise or side lobe)
  os3d_point_set   the same points as Ping Protocol packets, as the device
                   sends them (vrx_gz/omniscan3d.py)
  end_ping_info    packets with window, attitude and settings of each ping
  channels         optional: complex signal of the receivers, channels x range
                   steps, as 32FC2 image

pwr is the beam power in dB over noise. Like the device, the node reports weak
echoes too: use pwr_med as cut-off for most applications, pwr_high is the level
of the vendor's public recordings.

Calibration: noise and pwr_high (one free value, their difference), and the two
reflection factors were adjusted to these recordings. The array
spacing of half a wavelength, pwr_med and pwr_low are assumptions, all other
values are vendor specifications or formulas from the literature.
"""

from collections import deque
import math

import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Duration, Time
from sensor_msgs.msg import Image, PointCloud2
from sensor_msgs_py import point_cloud2 as pc2
from std_msgs.msg import Header, UInt8MultiArray
import tf2_ros

from vrx_gz import sonar_acoustics as acoustics
from vrx_gz import water
from vrx_gz.coastal_materials import MaterialMap
from vrx_gz.omniscan3d import encode_end_ping_info, encode_point_set
from vrx_gz.ros_helpers import make_cloud, quat_to_matrix, run_node, seconds, shift_stamp

POINT_DTYPE = np.dtype({
    'names': ['x', 'y', 'z', 'angle', 'tof', 'pwr', 'pt_type', 'material', 'path'],
    'formats': ['<f4'] * 6 + ['|u1', '|u1', '|i1'],
    'offsets': [0, 4, 8, 12, 16, 20, 24, 25, 26], 'itemsize': 28})
FAN_QOS = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)


class Omniscan3DSim(Node):
    def __init__(self):
        super().__init__('omniscan3d_sim')
        p = self.declare_parameter
        p('input_topic', '/wamv/sensors/lidars/omniscan3d_sensor/points')
        p('output_topic', '/wamv/sensors/sonars/omniscan3d/points')
        p('packet_topic', '/wamv/sensors/sonars/omniscan3d/os3d_point_set')
        p('ping_info_topic', '/wamv/sensors/sonars/omniscan3d/end_ping_info')
        p('channel_topic', '/wamv/sensors/sonars/omniscan3d/channels')
        p('publish_channels', False)
        # Water
        p('world', '')
        p('world_frame', 'world')
        p('water_level', 0.0)
        p('temperature', 15.0)                 # [deg C]
        p('salinity', 20.0)                    # [psu]
        p('wind_speed', 0.0)                   # roughness of the water surface [m/s]
        # Settings of the device
        p('assumed_sound_speed', 0.0)          # [m/s], 0: the true one
        p('range_min', 0.0)                    # [m], at least 5 % of range_max
        p('range_max', 35.0)                   # [m]
        p('range_steps', 1000)
        p('pulse_steps', 1.5)                  # length of the pulse in range steps
        # Device
        p('frequency', 451127.0)               # [Hz]
        p('channels', 16)
        p('element_spacing', 0.00166)          # [m]
        p('tx_edge_loss_db', 10.0)             # at +/- 45 deg
        p('along_track_beam_deg', 0.8)         # -3 dB, transmitter
        p('max_angle_deg', 59.0)               # from the boresight
        p('noise_db', -165.0)                  # in 1 Hz, re source level at 1 m
        p('pwr_high', 16.0)                    # [dB over noise]
        p('pwr_med', 13.0)
        p('pwr_low', 10.0)
        # Simulation
        p('surface_reflection', 0.4)           # reflected part of the pressure
        p('bottom_reflection', 0.2)
        p('bottom_slope', 0.1)                 # roughness of the seafloor
        p('density', 20.0)                     # scatterers per range step
        p('backscatter_mu_db', -27.0)          # where no material map exists
        p('time_offset', 0.0)                  # error added to the stamps [s]
        p('tf_wait_sec', 0.3)                  # sim time a ping may wait for its TF
        p('seed', 1)
        p('threads', 4)
        g = self.g = lambda k: self.get_parameter(k).value  # noqa: E731

        true_speed = water.sound_speed(g('temperature'), g('salinity'))
        self.sound_speed = g('assumed_sound_speed') or true_speed
        self.range_min = max(g('range_min'), 0.05 * g('range_max'))
        self.window = 2.0 * g('range_max') / self.sound_speed
        self.step = (g('range_max') - self.range_min) / g('range_steps')
        absorption = water.absorption(g('frequency'), g('temperature'), g('salinity'))
        self.sonar = acoustics.SonarAcoustics(
            frequency=g('frequency'), sound_speed=true_speed,
            assumed_sound_speed=self.sound_speed, absorption=absorption, noise=g('noise_db'),
            element_spacing=g('element_spacing'), range_min=self.range_min,
            range_max=g('range_max'), pulse_steps=g('pulse_steps'),
            tx_edge_loss=g('tx_edge_loss_db'), tx_half_angle=math.radians(45.0),
            along_track_beam=math.radians(g('along_track_beam_deg')),
            surface_reflection=g('surface_reflection'),
            bottom_reflection=g('bottom_reflection'),
            surface_slope=water.surface_slope(g('wind_speed')),
            bottom_slope=g('bottom_slope'), density=g('density'), threshold=g('pwr_low'),
            max_angle=math.radians(g('max_angle_deg')), channels=g('channels'),
            range_steps=g('range_steps'), threads=g('threads'))
        self.materials = MaterialMap(g('world'))
        if not self.materials.available:
            self.get_logger().warn(f"no material map for world '{g('world')}': "
                                   f"using backscatter_mu_db={g('backscatter_mu_db')}")

        self.pending = deque()
        self.ping = 0
        self.power_up = None                   # stamp of the first ping [ms]
        self.window_end = -math.inf
        self.fans = self.pings = self.without_tf = 0
        self.reported = (0, 0, 0)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.points_pub = self.create_publisher(PointCloud2, g('output_topic'), 5)
        self.packet_pub = self.create_publisher(UInt8MultiArray, g('packet_topic'), 5)
        self.info_pub = self.create_publisher(UInt8MultiArray, g('ping_info_topic'), 5)
        self.channel_pub = None
        if g('publish_channels'):
            self.channel_pub = self.create_publisher(Image, g('channel_topic'), 5)
        self.create_subscription(PointCloud2, g('input_topic'), self.cb, FAN_QOS)
        self.watchdog = self.create_timer(5.0, self.report)
        self.get_logger().info(
            f"sound speed {true_speed:.1f} m/s (sonar set to {self.sound_speed:.1f}), "
            f"absorption {1000 * absorption:.0f} dB/km, window {self.range_min:.2f} to "
            f"{g('range_max'):.1f} m in steps of {100 * self.step:.1f} cm, seed {g('seed')}")

    def report(self):
        now = (self.fans, self.pings, self.without_tf)
        fans, pings, without_tf = (a - b for a, b in zip(now, self.reported))
        self.reported = now
        if fans == 0:
            self.get_logger().warn(f"no input on {self.g('input_topic')} in the last 5 s")
        elif without_tf:
            self.get_logger().warn(f'{without_tf} of {fans} pings left out: no TF from '
                                   f"{self.g('world_frame')} to the sonar")
        elif pings < 0.9 * fans:
            self.get_logger().info(f'{pings} pings for {fans} fans: the next ping waits for the '
                                   f'end of the window of {1000 * self.window:.0f} ms')

    def lookup(self, frame, time):
        """(R, t) world <- frame, or None. Does not wait, see lidar_sim.py."""
        try:
            tf = self.tf_buffer.lookup_transform(self.g('world_frame'), frame, time)
        except tf2_ros.TransformException:
            return None
        t = tf.transform.translation
        return quat_to_matrix(tf.transform.rotation), np.array([t.x, t.y, t.z])

    def cb(self, msg):
        now = seconds(msg.header.stamp)
        if self.pending and now <= seconds(self.pending[-1].header.stamp):
            self.pending.clear()               # simulation was reset
            self.window_end = -math.inf
        self.fans += 1
        if now < self.window_end - 5e-4:
            return                             # still listening to the last ping
        self.window_end = now + self.window
        self.pending.append(msg)
        # The attitude at transmission and at the end of the window are needed.
        while self.pending:
            header = self.pending[0].header
            stamp = Time.from_msg(header.stamp)
            start = self.lookup(header.frame_id, stamp)
            end = self.lookup(header.frame_id, stamp + Duration(seconds=self.window))
            if start is None or end is None:
                if now - seconds(header.stamp) < self.g('tf_wait_sec'):
                    return
                self.pending.popleft()
                self.without_tf += 1
                continue
            self.process(self.pending.popleft(), start, end)

    def process(self, msg, start, end):
        g = self.g
        rows, columns = msg.height, msg.width
        fan = pc2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=False)
        points = np.stack([fan['x'], fan['y'], fan['z']], -1).astype(np.float64)
        points[~np.isfinite(points).all(axis=-1)] = 0.0

        (rotation, position), (rotation_end, position_end) = start, end
        up = rotation[2]                       # world z axis in the sensor frame
        surface = g('water_level') - position[2]
        hit = points.any(axis=-1) & (points @ up < surface)
        material = np.full(len(points), self.materials.unknown_id, np.uint8)
        backscatter = np.full(len(points), g('backscatter_mu_db'))
        if self.materials.available:
            material[hit] = self.materials.classify(points[hit] @ rotation.T + position)[0]
            backscatter = self.materials.table.mu_db[material]
        strength = np.where(hit, 10.0 ** (backscatter / 20.0), 0.0)
        if surface <= 0.0:                     # the sonar is out of the water
            strength[:] = 0.0

        points = points.reshape(rows, columns, 3)
        signal, found = self.sonar.ping(
            points, strength.reshape(rows, columns), up, max(surface, 0.0),
            acoustics.fit_seafloor(points, hit.reshape(rows, columns), up),
            (g('seed') << 32) + round(1000 * seconds(msg.header.stamp)),
            rotation_end.T @ rotation, rotation_end.T @ (position - position_end))
        self.publish(msg.header, up, signal, found, material)
        self.ping = (self.ping + 1) & 0xFFFFFFFF
        self.pings += 1

    def publish(self, fan_header, up, signal, found, material):
        g = self.g
        stamp = shift_stamp(fan_header.stamp, g('time_offset'))
        if stamp is None:
            return
        header = Header(frame_id=fan_header.frame_id, stamp=stamp)
        distance = 0.5 * self.sound_speed * found['time']
        out = np.zeros(len(found), POINT_DTYPE)
        out['x'] = distance * np.cos(found['angle'])
        out['y'] = distance * np.sin(found['angle'])
        out['angle'], out['tof'], out['pwr'] = found['angle'], found['time'], found['power']
        out['material'] = np.where(found['ray'] >= 0, material[found['ray']],
                                   self.materials.unknown_id)
        out['path'] = found['path']
        self.points_pub.publish(make_cloud(header, out))

        stamp = header.stamp.sec * 1000 + header.stamp.nanosec // 1_000_000
        if self.power_up is None:
            self.power_up = stamp
        since_power_up = (stamp - self.power_up) & 0xFFFFFFFF
        thresholds = (g('pwr_high'), g('pwr_med'), g('pwr_low'))
        self.packet_pub.publish(UInt8MultiArray(data=encode_point_set(
            self.ping, self.sound_speed, stamp, since_power_up, thresholds,
            found['angle'], found['time'], found['power'])))
        step_time = 2.0 * self.step / self.sound_speed
        self.info_pub.publish(UInt8MultiArray(data=encode_end_ping_info(
            self.ping, self.range_min, g('range_max'), up, g('frequency'),
            round(1e6 * g('pulse_steps') * step_time), g('range_steps'),
            round(4.0 * g('frequency') * step_time), stamp, since_power_up)))
        if self.channel_pub is not None:
            image = Image(header=header, height=signal.shape[0], width=signal.shape[1],
                          encoding='32FC2', is_bigendian=0, step=signal.shape[1] * 8)
            image.data = signal.tobytes()
            self.channel_pub.publish(image)


if __name__ == '__main__':
    run_node(Omniscan3DSim)
