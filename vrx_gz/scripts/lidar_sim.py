#!/usr/bin/env python3
"""Simulated Ouster OS1-64: time-sliced sweeps with material-dependent returns.

Gazebo renders full 360-degree snapshots at 50 Hz. Five successive snapshots
contribute one 72-degree sector each to an uncompensated 10-Hz sweep, clockwise
from the back like the device (vrx_gz/rolling_scan.py). Both output clouds share
the sweep header and the per-point ``time`` field (seconds since header.stamp);
neither is deskewed.

  points           every ray return with range noise, including the seabed seen
                   through the water: VRX LiDARs ignore the wave visual
                   (visibility_mask 7). Geometry only, intensity is always 0.
  points_filtered  what a near-IR LiDAR would report. Returns below the water
                   level and from the own hull are removed, intensity follows
                   from surface material and incidence angle, and returns below
                   the detection limit are dropped (vrx_gz/lidar_returns.py).
                   Extra fields: material (ground-truth label, see
                   config/coastal_materials.yaml) and signal_db.

The noise depends on the seed and the time of the snapshot only.
"""

from collections import deque

import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2 as pc2
from std_msgs.msg import Header

from vrx_gz.coastal_materials import MaterialMap
from vrx_gz.lidar_returns import grid_normals, surface_returns
from vrx_gz.rolling_scan import RollingScanAssembler
from vrx_gz.ros_helpers import TransformReader, make_cloud, run_node, seconds, shift_stamp

# A snapshot is ~4 MB, sent as many DDS fragments. With best effort one lost
# fragment discards the whole snapshot: only 25-33 of the 50 Hz arrived at 1 MB.
# 50 of them, 1 s, may wait while the computer is busy.
SNAPSHOT_QOS = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)

FAR = 143.0         # range of the OS1 on an 80 % target with 2048 columns [m]

RAW_DTYPE = np.dtype({
    'names': ['x', 'y', 'z', 'intensity', 'ring', 'time'],
    'formats': ['<f4', '<f4', '<f4', '<f4', '<u2', '<f4'],
    'offsets': [0, 4, 8, 12, 16, 20], 'itemsize': 24})
FILTERED_DTYPE = np.dtype({
    'names': ['x', 'y', 'z', 'intensity', 'ring', 'material', 'time', 'signal_db'],
    'formats': ['<f4', '<f4', '<f4', '<f4', '<u2', '|u1', '<f4', '<f4'],
    'offsets': [0, 4, 8, 12, 16, 18, 20, 24], 'itemsize': 28})


class LidarSim(Node):
    def __init__(self):
        super().__init__('lidar_sim')
        p = self.declare_parameter
        p('input_topic', '/wamv/sensors/lidars/lidar_wamv_sensor/points_instantaneous')
        p('raw_output_topic', '/wamv/sensors/lidars/lidar_wamv_sensor/points')
        p('output_topic', '/wamv/sensors/lidars/lidar_wamv_sensor/points_filtered')
        p('scan_mode', 'sequential')
        p('scan_slices', 5)
        p('sensor_rate_hz', 50.0)
        p('world', '')
        p('world_frame', 'world')
        p('water_level', 0.0)
        p('margin', 0.0)
        p('time_offset', 0.0)                  # error added to the output stamps [s]
        p('tf_wait_sec', 0.2)                  # sim time a snapshot may wait for its TF
        p('self_frame', 'wamv/wamv/base_link')
        p('self_box_min', [-2.7, -1.4, -0.6])
        p('self_box_max', [2.7, 1.4, 2.25])
        p('range_noise', [0.005, 0.03])        # near and at FAR [m] (1 sigma)
        p('reflectivity_noise', 0.05)          # relative (1 sigma)
        p('detection_ref_range', 76.0)         # a 10 % target is just detected [m]
        p('detection_falloff', 3.27)           # and an 80 % target at FAR
        p('detection_min_reflectivity', 0.10)  # 0 keeps every return
        p('default_incidence_cos', 0.7)
        p('seed', 1)
        self.g = lambda k: self.get_parameter(k).value  # noqa: E731
        self.materials = MaterialMap(self.g('world'))
        if not self.materials.available:
            self.get_logger().warn(f"no material map for world '{self.g('world')}': "
                                   "using 'unknown' material everywhere")
        self.assembler = RollingScanAssembler(
            self.g('scan_slices'), self.g('sensor_rate_hz'), self.g('scan_mode'))
        self.pending = deque()
        self.hull_pose = None
        self.input_count = self.sweeps = self.sweeps_without_tf = 0
        self.reported = (0, 0, 0, 0)
        self.transforms = TransformReader()
        self.raw_pub = self.create_publisher(PointCloud2, self.g('raw_output_topic'), 5)
        self.filtered_pub = self.create_publisher(PointCloud2, self.g('output_topic'), 5)
        self.subscription = self.create_subscription(
            PointCloud2, self.g('input_topic'), self.cb, SNAPSHOT_QOS)
        self.watchdog = self.create_timer(5.0, self.check_input)
        self.get_logger().info(f"waiting for native LiDAR on {self.g('input_topic')} "
                               f"(noise seed {self.g('seed')})")

    def check_input(self):
        if self.input_count == 0:
            self.get_logger().warn(f"no LiDAR input on {self.g('input_topic')}; "
                                   "check bridge, simulator and workspace sourcing")
            return
        now = (self.input_count, self.assembler.missed_snapshots,
               self.sweeps, self.sweeps_without_tf)
        got, missed, sweeps, no_tf = (a - b for a, b in zip(now, self.reported))
        self.reported = now
        self.get_logger().info(f'last 5 s: {got} snapshots, {missed} missed, {sweeps} sweeps')
        if missed > 0.05 * (got + missed):
            self.get_logger().warn('missed snapshots make sweeps longer and less frequent')
        if no_tf:
            self.get_logger().warn(f"{no_tf} sweeps left out of points_filtered: no TF "
                                   f"from {self.g('world_frame')} to the LiDAR")

    def cb(self, msg):
        self.input_count += 1
        now = seconds(msg.header.stamp)
        if self.pending and now <= seconds(self.pending[-1].header.stamp):
            self.pending.clear()               # simulation was reset
        self.pending.append(msg)
        # Use the TF at the scan time: the hull pitches/rolls in waves, and a
        # 1 deg attitude error is ~1.7 m in height at 100 m range.
        self.transforms.update()
        while self.pending:
            header = self.pending[0].header
            pose = self.transforms.lookup(self.g('world_frame'), header.frame_id,
                                          Time.from_msg(header.stamp))
            if pose is None and now - seconds(header.stamp) < self.g('tf_wait_sec'):
                return
            self.process(self.pending.popleft(), pose)

    def process(self, msg, pose):
        stamp = seconds(msg.header.stamp)
        columns = self.assembler.columns(stamp, msg.header, msg.width)
        if columns is None:
            return
        # One extra column on each side, for the surface normals only.
        cols = np.arange(columns[0] - 1, columns[1] + 1) % msg.width
        grid = pc2.read_points(msg, skip_nans=False).reshape(msg.height, msg.width)[:, cols]
        x, y, z = grid['x'], grid['y'], grid['z']
        valid = (np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
                 & ((x != 0.0) | (y != 0.0) | (z != 0.0)))
        points = np.stack([x[valid], y[valid], z[valid]], -1).astype(np.float64)
        rng = np.random.default_rng([*b'lidar', self.g('seed'), round(1000 * stamp)])
        ranges = np.linalg.norm(points, axis=-1, keepdims=True)
        sigma = np.interp(ranges, [0.0, FAR], self.g('range_noise'))
        P = np.zeros((*grid.shape, 3))
        P[valid] = points * (1.0 + rng.normal(0.0, sigma) / ranges)
        own = valid.copy()                     # without the extra columns
        own[:, [0, -1]] = False

        raw = np.zeros(int(own.sum()), dtype=RAW_DTYPE)
        raw['x'], raw['y'], raw['z'] = P[own].T
        raw['intensity'], raw['ring'] = grid['intensity'][own], grid['ring'][own]
        filtered = None
        if pose is not None:
            filtered = self.filter(grid, P, valid, own, pose, msg.header.frame_id, rng)

        complete = self.assembler.add(stamp, msg.header, raw, filtered)
        if complete is None:
            return
        header, raw_sweep, filtered_sweep = complete
        out_stamp = shift_stamp(header.stamp, self.g('time_offset'))
        if out_stamp is None:
            return
        header = Header(frame_id=header.frame_id, stamp=out_stamp)
        self.sweeps += 1
        self.raw_pub.publish(make_cloud(header, raw_sweep))
        if filtered_sweep is None:
            self.sweeps_without_tf += 1
        else:
            self.filtered_pub.publish(make_cloud(header, filtered_sweep))

    def filter(self, grid, P, valid, own, pose, frame, rng):
        g = self.g
        rot, trans = pose
        keep = own & (P @ rot[2] + trans[2] >= g('water_level') + g('margin'))
        if self.hull_pose is None:             # rigid mount: look it up once
            self.hull_pose = self.transforms.lookup(g('self_frame'), frame, Time())
        if self.hull_pose is not None:
            row, col = np.nonzero(keep)
            on_vessel = P[row, col] @ self.hull_pose[0].T + self.hull_pose[1]
            inside = np.all((on_vessel >= g('self_box_min')) &
                            (on_vessel <= g('self_box_max')), axis=-1)
            keep[row[inside], col[inside]] = False

        points = P[keep]
        normals, has_normal = grid_normals(P, valid, keep)
        intensity, signal_db, material, detected = surface_returns(
            points, normals, has_normal, rot, trans, self.materials, rng,
            noise=g('reflectivity_noise'), ref_range=g('detection_ref_range'),
            falloff=g('detection_falloff'), min_reflectivity=g('detection_min_reflectivity'),
            default_cos=g('default_incidence_cos'))
        out = np.zeros(int(detected.sum()), dtype=FILTERED_DTYPE)
        out['x'], out['y'], out['z'] = points[detected].T
        out['intensity'] = intensity[detected]
        out['ring'] = grid['ring'][keep][detected]
        out['material'] = material[detected]
        out['signal_db'] = signal_db[detected]
        return out


if __name__ == '__main__':
    run_node(LidarSim)
