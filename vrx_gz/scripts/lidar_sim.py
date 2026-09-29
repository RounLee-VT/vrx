#!/usr/bin/env python3
"""Publish time-sliced LiDAR scans, with an optional water-only filtered copy.

The raw and filtered topics share the same frame, sweep header and per-point
``time`` field. Neither cloud is deskewed. ``points_filtered`` drops only
returns below the world-frame water level; the intensity and ring are unchanged.
"""

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2 as pc2
import tf2_ros

from vrx_gz.rolling_scan import RollingScanAssembler

DTYPE = np.dtype({
    'names': ['x', 'y', 'z', 'intensity', 'ring', 'time'],
    'formats': ['<f4', '<f4', '<f4', '<f4', '<u2', '<f4'],
    'offsets': [0, 4, 8, 12, 16, 20], 'itemsize': 24})
FIELDS = [
    PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
    PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
    PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
    PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
    PointField(name='ring', offset=16, datatype=PointField.UINT16, count=1),
    PointField(name='time', offset=20, datatype=PointField.FLOAT32, count=1),
]


def quat_to_matrix(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)]])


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
        p('world_frame', 'world')
        p('water_level', 0.0)
        p('margin', 0.0)
        self.g = lambda k: self.get_parameter(k).value  # noqa: E731
        self.assembler = RollingScanAssembler(
            self.g('scan_slices'), self.g('sensor_rate_hz'), self.g('scan_mode'))
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.raw_pub = self.create_publisher(PointCloud2, self.g('raw_output_topic'), 5)
        self.filtered_pub = self.create_publisher(PointCloud2, self.g('output_topic'), 5)
        self.subscription = self.create_subscription(
            PointCloud2, self.g('input_topic'), self.cb, qos_profile_sensor_data)
        self.input_count = 0
        self.warned_tf = False
        self.watchdog = self.create_timer(5.0, self.check_input)
        self.get_logger().info(f"waiting for native LiDAR on {self.g('input_topic')}")

    def check_input(self):
        if self.input_count == 0:
            self.get_logger().warn(f"no LiDAR input on {self.g('input_topic')}; "
                                   "check bridge, simulator and workspace sourcing")
        else:
            self.get_logger().info(f"LiDAR snapshots so far: {self.input_count}; "
                                   f"incomplete sweeps dropped: {self.assembler.dropped_incomplete}")

    def cb(self, msg):
        self.input_count += 1
        if self.assembler.mode == 'instantaneous' and self.assembler.index:
            self.assembler.index = (self.assembler.index + 1) % self.assembler.slices
            return
        raw = pc2.read_points(msg, skip_nans=False)
        names = raw.dtype.names
        xyz = np.stack([raw['x'], raw['y'], raw['z']], -1)
        valid = np.isfinite(xyz).all(axis=-1) & (np.linalg.norm(xyz, axis=-1) > 0)
        records = np.zeros(int(valid.sum()), dtype=DTYPE)
        records['x'], records['y'], records['z'] = xyz[valid].T
        records['intensity'] = raw['intensity'][valid] if 'intensity' in names else 0
        if 'ring' in names:
            records['ring'] = raw['ring'][valid]
        elif msg.height > 1:
            records['ring'] = np.broadcast_to(
                np.arange(msg.height, dtype=np.uint16)[:, None],
                (msg.height, msg.width)).ravel()[valid]

        # Publish raw even if TF has not yet arrived. Filter each snapshot
        # before stitching, so moving hull orientation is respected.
        filtered = np.empty(0, dtype=DTYPE)
        try:
            tf = self.tf_buffer.lookup_transform(
                self.g('world_frame'), msg.header.frame_id,
                Time.from_msg(msg.header.stamp), timeout=Duration(seconds=0.01))
            t, q = tf.transform.translation, tf.transform.rotation
            z_axis = quat_to_matrix(q)[2]
            world_z = (records['x'] * z_axis[0] + records['y'] * z_axis[1] +
                       records['z'] * z_axis[2] + t.z)
            filtered = records[world_z >= self.g('water_level') + self.g('margin')].copy()
        except tf2_ros.TransformException as exc:
            if not self.warned_tf:
                self.get_logger().warn(f"waiting for TF {self.g('world_frame')} <- "
                                       f"{msg.header.frame_id}: {exc}; raw still published")
                self.warned_tf = True

        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        complete = self.assembler.add(stamp, msg.header, records, filtered)
        if complete is None:
            return
        header, raw_sweep, filtered_sweep = complete
        self.raw_pub.publish(self.make_cloud(header, raw_sweep))
        self.filtered_pub.publish(self.make_cloud(header, filtered_sweep))

    @staticmethod
    def make_cloud(header, records):
        cloud = PointCloud2()
        cloud.header = header
        cloud.height, cloud.width = 1, len(records)
        cloud.fields = FIELDS
        cloud.is_bigendian = False
        cloud.point_step = DTYPE.itemsize
        cloud.row_step = cloud.point_step * cloud.width
        cloud.is_dense = True
        cloud.data = records.tobytes()
        return cloud


def main():
    rclpy.init()
    node = LidarSim()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
