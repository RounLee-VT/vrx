"""Tests of the helpers of the simulated sensors."""

import signal
import subprocess
import sys
import time

from builtin_interfaces.msg import Time

from vrx_gz.ros_helpers import shift_stamp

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
