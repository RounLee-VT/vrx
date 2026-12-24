"""Tests of the helpers of the simulated sensors."""

from builtin_interfaces.msg import Time

from vrx_gz.ros_helpers import shift_stamp


def test_shifted_stamps():
    stamp = Time(sec=1, nanosec=4_000_000)
    assert shift_stamp(stamp, 0.5) == Time(sec=1, nanosec=504_000_000)
    assert shift_stamp(stamp, -0.02) == Time(sec=0, nanosec=984_000_000)


def test_no_stamps_before_zero():
    assert shift_stamp(Time(sec=0, nanosec=4_000_000), -0.02) is None
