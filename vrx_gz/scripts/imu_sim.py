#!/usr/bin/env python3
"""Simulated IMU: adds the errors of a real one to the ideal IMU of Gazebo.

The input /wamv/ground_truth/imu has no errors. The output has the usual name,
noise and bias, and an orientation with errors (vrx_gz/imu_errors.py), with
matching covariances.
"""

import math

import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import Imu

from vrx_gz.imu_errors import WHITE, ImuErrors
from vrx_gz.ros_helpers import run_node, seconds, shift_stamp


class ImuSim(Node):
    def __init__(self):
        super().__init__('imu_sim')
        p = self.declare_parameter
        p('input_topic', '/wamv/ground_truth/imu')
        p('output_topic', '/wamv/sensors/imu/imu/data')
        p('tilt_deg', 0.0)                      # error of roll and pitch (1 sigma)
        p('heading_deg', 0.0)
        p('time_offset', 0.0)                   # added to the stamps [s]
        p('seed', 1)
        g = lambda k: self.get_parameter(k).value  # noqa: E731
        tilt, heading = math.radians(g('tilt_deg')), math.radians(g('heading_deg'))
        self.errors = ImuErrors(g('seed'), tilt, heading)
        self.offset = g('time_offset')
        self.covariances = [np.diag(np.square(s)).ravel() for s in (
            [tilt, tilt, heading], WHITE[:3], WHITE[3:])]
        self.pub = self.create_publisher(Imu, g('output_topic'), 50)
        self.create_subscription(Imu, g('input_topic'), self.cb, 50)
        self.get_logger().info(f"orientation error {g('tilt_deg')} deg in roll and pitch, "
                               f"{g('heading_deg')} deg in heading, seed {g('seed')}")

    def cb(self, msg):
        stamp = shift_stamp(msg.header.stamp, self.offset)
        if stamp is None:
            return
        errors, turn = self.errors.at(seconds(msg.header.stamp))
        w, a, q = msg.angular_velocity, msg.linear_acceleration, msg.orientation
        w.x, w.y, w.z, a.x, a.y, a.z = (
            np.array([w.x, w.y, w.z, a.x, a.y, a.z]) + errors).tolist()
        # Product of the quaternions of the small rotation and the orientation
        half, vector = 0.5 * turn, np.array([q.x, q.y, q.z])
        product = np.array([*(vector + q.w * half + np.cross(half, vector)), q.w - half @ vector])
        q.x, q.y, q.z, q.w = (product / np.linalg.norm(product)).tolist()
        (msg.orientation_covariance, msg.angular_velocity_covariance,
         msg.linear_acceleration_covariance) = self.covariances
        msg.header.stamp = stamp
        self.pub.publish(msg)


if __name__ == '__main__':
    run_node(ImuSim)
