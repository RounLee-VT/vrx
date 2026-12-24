"""Tests of the helpers of the simulated sensors."""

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

NODE = """
from rclpy.node import Node
from vrx_gz.ros_helpers import run_node


class ExampleNode(Node):
    def __init__(self):
        super().__init__('example_node')
        print('ready', flush=True)


run_node(ExampleNode)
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


def test_node_stops_cleanly_after_several_interrupts():
    """Ctrl+C arrives from the terminal and from ros2 launch."""
    node = subprocess.Popen([sys.executable, '-c', NODE], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert node.stdout.readline() == 'ready\n'
    time.sleep(0.5)
    while node.poll() is None:
        node.send_signal(signal.SIGINT)
        time.sleep(0.01)
    assert node.returncode == 0, node.stderr.read()
