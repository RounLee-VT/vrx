"""Helpers of the simulated sensors: stamps, rotations, PointCloud2, main loop."""

import signal

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
import tf2_ros

from sensor_msgs.msg import PointCloud2, PointField

FIELD_TYPES = {'<f4': PointField.FLOAT32, '<u2': PointField.UINT16,
               '|u1': PointField.UINT8, '|i1': PointField.INT8}


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def shift_stamp(stamp, offset):
    """The stamp `offset` seconds later. None before zero: ROS has no such time."""
    nanoseconds = Time.from_msg(stamp).nanoseconds + round(1e9 * offset)
    return Time(nanoseconds=nanoseconds).to_msg() if nanoseconds >= 0 else None


def quat_to_matrix(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)]])


def make_cloud(header, records):
    """PointCloud2 with one field per member of the structured array `records`."""
    dtype = records.dtype
    cloud = PointCloud2()
    cloud.header = header
    cloud.height, cloud.width = 1, len(records)
    cloud.fields = [PointField(name=name, offset=dtype.fields[name][1], count=1,
                               datatype=FIELD_TYPES[dtype.fields[name][0].str])
                    for name in dtype.names]
    cloud.is_bigendian = False
    cloud.point_step = dtype.itemsize
    cloud.row_step = cloud.point_step * cloud.width
    cloud.is_dense = True
    cloud.data = records.tobytes()
    return cloud


class TransformReader:
    """Buffer of /tf and /tf_static that is filled when update() is called.

    With a usual listener the node wakes up for each of the 320 messages per
    second on /tf, and while another callback is slow it falls behind: rclpy
    takes one message per round from every subscription.
    """

    def __init__(self):
        self.buffer = tf2_ros.Buffer()
        # None: the listener gets a node of its own. No executor spins that node.
        # 1000 messages, 3 s, may wait for update().
        self.listener = tf2_ros.TransformListener(self.buffer, None, qos=1000)

    def update(self):
        """Handle all messages that have arrived since the last call."""
        for subscription in (self.listener.tf_static_sub, self.listener.tf_sub):
            with subscription.handle:
                while True:
                    taken = subscription.handle.take_message(
                        subscription.msg_type, subscription.raw)
                    if taken is None:          # no message is waiting
                        break
                    message, _info = taken
                    subscription.callback(message)

    def lookup(self, target, frame, stamp):
        """(R, t) target <- frame, or None. Does not wait."""
        try:
            tf = self.buffer.lookup_transform(target, frame, stamp)
        except tf2_ros.TransformException:
            return None
        t = tf.transform.translation
        return quat_to_matrix(tf.transform.rotation), np.array([t.x, t.y, t.z])


def run_node(node_class):
    """Create a node and spin it until it is stopped or ends itself with rclpy.try_shutdown().

    A signal is only noted, and the node stops after the current callback. The
    usual KeyboardInterrupt can arrive anywhere, even while rclpy converts a
    message, and a second time during the clean-up: Ctrl+C reaches a node from
    the terminal and from ros2 launch.
    """
    signals = []
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda number, frame: signals.append(number))
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = node_class()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    while not signals and rclpy.ok():
        executor.spin_once(timeout_sec=0.5)    # without messages look twice per second
    # At its end Python restores the default action, which would kill the process.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    executor.shutdown()
    node.destroy_node()
    rclpy.try_shutdown()
