"""Tests of the helpers of the simulated sensors."""

import os
import signal
import subprocess
import sys
import time

from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped
import numpy as np
import rclpy
from tf2_msgs.msg import TFMessage

from vrx_gz.ros_helpers import TransformReader, shift_stamp

# Most of the time rclpy converts the large messages of this node.
NODE = """
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from tf2_msgs.msg import TFMessage
from vrx_gz.ros_helpers import run_node


class BusyNode(Node):
    def __init__(self):
        super().__init__('busy_node')
        self.message = TFMessage(transforms=[TransformStamped() for _ in range(1000)])
        self.publisher = self.create_publisher(TFMessage, '~/transforms', 1)
        self.create_subscription(TFMessage, '~/transforms', self.cb, 1)
        self.create_timer(0.01, lambda: self.publisher.publish(self.message))

    def cb(self, message):
        print('ready', flush=True)


run_node(BusyNode)
"""

# Like the path follower at the end of a survey
NODE_THAT_ENDS_ITSELF = """
import rclpy
from rclpy.node import Node
from vrx_gz.ros_helpers import run_node


class EndingNode(Node):
    def __init__(self):
        super().__init__('ending_node')
        self.create_timer(0.1, rclpy.try_shutdown)


run_node(EndingNode)
"""


def test_shifted_stamps():
    stamp = Time(sec=1, nanosec=4_000_000)
    assert shift_stamp(stamp, 0.5) == Time(sec=1, nanosec=504_000_000)
    assert shift_stamp(stamp, -0.02) == Time(sec=0, nanosec=984_000_000)


def test_no_stamps_before_zero():
    assert shift_stamp(Time(sec=0, nanosec=4_000_000), -0.02) is None


def test_all_waiting_transforms_are_read_at_once():
    rclpy.init(domain_id=77)            # away from the /tf of a running simulation
    reader = TransformReader()
    node = rclpy.create_node('example_node')
    publisher = node.create_publisher(TFMessage, '/tf', 500)
    while not publisher.get_subscription_count():
        time.sleep(0.01)
    stamps = [Time(sec=1, nanosec=1_000_000 * i) for i in range(500)]
    for i, stamp in enumerate(stamps):
        transform = TransformStamped(child_frame_id='vessel')
        transform.header.frame_id, transform.header.stamp = 'world', stamp
        transform.transform.translation.x = float(i)
        publisher.publish(TFMessage(transforms=[transform]))
    time.sleep(0.2)
    assert reader.lookup('world', 'vessel', stamps[0]) is None
    reader.update()
    for i, stamp in enumerate(stamps):
        rotation, position = reader.lookup('world', 'vessel', stamp)
        assert np.array_equal(rotation, np.eye(3)) and position.tolist() == [i, 0.0, 0.0]
    node.destroy_node()
    rclpy.shutdown()


def test_nodes_may_end_themselves():
    node = subprocess.run([sys.executable, '-c', NODE_THAT_ENDS_ITSELF], text=True, timeout=30,
                          env={**os.environ, 'ROS_DOMAIN_ID': '77'}, capture_output=True)
    assert node.returncode == 0, node.stderr


def test_nodes_stop_cleanly_after_several_interrupts():
    """Ctrl+C arrives at any moment, from the terminal and from ros2 launch."""
    nodes = [subprocess.Popen([sys.executable, '-c', NODE], text=True,
                              env={**os.environ, 'ROS_DOMAIN_ID': str(60 + i)},
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
             for i in range(8)]
    for node in nodes:
        assert node.stdout.readline() == 'ready\n'
    for node in nodes:
        while node.poll() is None:
            node.send_signal(signal.SIGINT)
            time.sleep(0.01)
        assert node.returncode == 0, node.stderr.read()
