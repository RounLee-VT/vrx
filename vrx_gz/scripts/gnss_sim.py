#!/usr/bin/env python3
"""Simulated GNSS receiver: turns the ideal Gazebo fix into a realistic one.

The input is the exact antenna position (/wamv/ground_truth/gps/fix). The
output has the usual name, a lower rate, mode-dependent errors, interrupted
RTK corrections and outages (vrx_gz/gnss_errors.py), a matching covariance and
the status codes of common receiver drivers: RTK 2 (GBAS), differential 1
(SBAS), single 0, no fix -1 with NaN coordinates. The mode is also published
as text on <output_topic>_mode, which a real receiver reports as well.
"""

import json

import numpy as np
from rclpy.node import Node
from rclpy.time import Duration, Time
from sensor_msgs.msg import NavSatFix, NavSatStatus
from std_msgs.msg import String

from vrx_gz.gnss_errors import MODES, NO_FIX, GnssErrors, ModeSchedule, shift_position
from vrx_gz.ros_helpers import run_node, seconds


class GnssSim(Node):
    def __init__(self):
        super().__init__('gnss_sim')
        p = self.declare_parameter
        p('input_topic', '/wamv/ground_truth/gps/fix')
        p('output_topic', '/wamv/sensors/gps/gps/fix')
        p('rate_hz', 5.0)
        p('solution', 'rtk_fixed')              # best mode, see gnss_errors.MODES
        p('fallback', 'differential')           # mode without corrections
        p('interruption_fraction', 0.0)         # share of the time without corrections
        p('interruption_duration', 30.0)        # mean [s]
        p('outages', '[]')                      # JSON [[start, duration], ...] in sim time [s]
        p('time_offset', 0.0)                   # added to the stamps [s]
        p('seed', 1)
        g = self.g = lambda k: self.get_parameter(k).value  # noqa: E731
        for mode in (g('solution'), g('fallback')):
            if mode not in MODES:
                raise ValueError(f'unknown GNSS solution {mode}, use one of {list(MODES)}')
        self.period = 1.0 / g('rate_hz')
        self.mode = None
        self.restart()
        self.fix_pub = self.create_publisher(NavSatFix, g('output_topic'), 10)
        self.mode_pub = self.create_publisher(String, g('output_topic') + '_mode', 10)
        self.create_subscription(NavSatFix, g('input_topic'), self.cb, 10)
        self.get_logger().info(
            f"{g('solution')}, corrections interrupted {100 * g('interruption_fraction'):.0f} % "
            f"of the time, outages {g('outages')}, seed {g('seed')}")

    def restart(self):
        """Start with the first random numbers of the seed."""
        g = self.g
        rng = np.random.default_rng(g('seed'))
        self.errors = GnssErrors(rng, ModeSchedule(
            rng, g('solution'), g('fallback'), g('interruption_fraction'),
            g('interruption_duration'), json.loads(g('outages'))))
        self.count = -1                         # solutions since the time zero

    def cb(self, msg):
        # The slack is for the rounding of the stamps.
        count = int(seconds(msg.header.stamp) / self.period + 1e-3)
        if count < self.count:
            self.restart()                      # simulation was reset
        if count == self.count:
            return
        # Also those without an input message, so that the errors depend on the time only
        while self.count < count:
            self.count += 1
            mode, error, sigma = self.errors.step(self.count * self.period)
        if mode != self.mode:
            self.mode = mode
            self.get_logger().info(f'{self.errors.t:.1f} s: GNSS solution {mode}')

        out = msg
        if mode == NO_FIX:
            out.status.status = NavSatStatus.STATUS_NO_FIX
            out.latitude = out.longitude = out.altitude = float('nan')
            out.position_covariance_type = NavSatFix.COVARIANCE_TYPE_UNKNOWN
        else:
            out.status.status = MODES[mode].status
            out.latitude, out.longitude, out.altitude = (float(v) for v in shift_position(
                msg.latitude, msg.longitude, msg.altitude, error))
            out.position_covariance = np.diag(sigma ** 2).ravel().tolist()
            out.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN
        out.header.stamp = (Time.from_msg(msg.header.stamp) +
                            Duration(seconds=self.g('time_offset'))).to_msg()
        self.fix_pub.publish(out)
        self.mode_pub.publish(String(data=mode))


if __name__ == '__main__':
    run_node(GnssSim)
