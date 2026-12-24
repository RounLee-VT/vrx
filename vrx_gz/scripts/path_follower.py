#!/usr/bin/env python3
"""Drive the vessel along survey lines or along a path from a planner.

The lines come from a file in config/ (*_survey_transects.yaml). A
nav_msgs/Path in the world frame on /wamv/survey/plan replaces them at any time,
also many times in a row: the vessel goes on with the part of the path next to it.

Parameter `pose`, where the position for steering comes from:
  ground_truth   exact pose and velocity of the simulation
  gnss           /wamv/sensors/gps/gps/fix with the heading of the IMU
  <topic>        nav_msgs/Odometry of base_link in the world frame, e.g. from SLAM; the
                 velocity is estimated from the positions, the yaw rate is that of the IMU
When gnss or the topic gives no position for 2 s, the vessel goes on by dead
reckoning with its heading, its thrust and the drift estimated before.

Outputs: /wamv/thrusters/{left,right}/thrust [N], /wamv/survey/leg (name of the
leg: 'line <id>', 'transfer', 'plan', 'finished' or 'capsized'), /wamv/survey/path and
/wamv/survey/cross_track_error [m] (to the left of the leg, from the pose used
for steering). After the last leg the thrust is zero. The vessel waits a few
seconds before it starts, which algorithms may need for their initialization.
"""

import math

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Imu, NavSatFix, NavSatStatus
from std_msgs.msg import Float64, String
import yaml

from vrx_gz.geodesy import to_world
from vrx_gz.path_following import (PathFollower, PositionFilter, plan_legs, plan_survey,
                                   read_lines)
from vrx_gz.ros_helpers import quat_to_matrix, run_node, seconds

ODOMETRY_SIGMA = 0.05       # assumed error of a position from an odometry topic [m]
OUTAGE = 2.0                # time without a position after which dead reckoning begins [s]
DELAY = 0.04                # age at which messages are used, all have arrived by then [s]
CONNECTED = 1.0             # older messages may get lost while the nodes connect [s]


class PathFollowerNode(Node):
    def __init__(self):
        super().__init__('path_follower')
        p = self.declare_parameter
        p('vessel_file', '')            # wamv_gazebo/urdf/vessels/*.yaml
        p('transects', '')              # file with the survey lines, empty: wait for a plan
        p('lines', '')                  # ids in the order of the survey, empty: all
        p('line_offset', 0.0)           # shift of all lines to their left [m]
        p('speed', 1.0)                 # over ground [m/s]
        p('pose', 'ground_truth')
        p('origin', [0.0, 0.0, 0.0])    # latitude, longitude [deg], altitude [m] of the world
        p('start_delay', 5.0)           # the vessel waits after the first pose [s]
        p('rate_hz', 20.0)
        p('exit_when_done', False)
        g = self.g = lambda k: self.get_parameter(k).value  # noqa: E731
        with open(g('vessel_file')) as f:
            self.vessel = yaml.safe_load(f)
        self.lines = read_lines(g('transects'), g('lines'), g('line_offset')) \
            if g('transects') else []
        self.restart()

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.thrust_pubs = [self.create_publisher(Float64, f'/wamv/thrusters/{side}/thrust', 1)
                            for side in ('left', 'right')]
        self.leg_pub = self.create_publisher(String, '/wamv/survey/leg', latched)
        self.path_pub = self.create_publisher(Path, '/wamv/survey/path', latched)
        self.error_pub = self.create_publisher(Float64, '/wamv/survey/cross_track_error', 10)
        self.create_subscription(Path, '/wamv/survey/plan', self.on_plan, 1)
        if g('pose') == 'ground_truth':
            self.listen(Odometry, '/wamv/ground_truth/odometry', self.on_truth)
        else:
            self.listen(Imu, '/wamv/sensors/imu/imu/data', self.on_imu)
            if g('pose') == 'gnss':
                self.listen(NavSatFix, '/wamv/sensors/gps/gps/fix', self.on_fix)
            else:
                self.listen(Odometry, g('pose'), self.on_odometry)
        self.create_timer(1.0 / g('rate_hz'), self.step)
        self.get_logger().info(
            f"{len(self.lines)} survey lines, {g('speed')} m/s, position from {g('pose')}")

    def restart(self):
        """Forget everything about the vessel, also after a reset of the simulation."""
        self.t = 0.0                    # time of the last step [s]
        self.inbox = []                 # stamp, type, handler and message, see read_inbox()
        self.follower = None
        self.first = None               # time and position at the beginning
        self.leg_name = None
        self.early_plan = None          # plan from the time before the first position
        self.filter = PositionFilter()
        self.truth = None               # time, position, heading, velocity, yaw rate
        self.rotation = None            # vessel to world, 3 x 3
        self.yaw_rate = None
        self.capsized = False

    # Pose sources ---------------------------------------------------------

    def listen(self, kind, topic, handler):
        """Subscribe to a topic. read_inbox() passes its messages to the handler."""
        def keep(msg):
            self.inbox.append((seconds(msg.header.stamp), kind.__name__, handler, msg))
        self.create_subscription(kind, topic, keep, 10)

    def read_inbox(self, t):
        """Use the messages in the order of their stamps, all with the same delay.
        Which of them arrived first varies, and equal runs would differ."""
        self.inbox.sort(key=lambda item: item[:2])
        while self.inbox and self.inbox[0][0] <= t - DELAY:
            stamp, _, handler, msg = self.inbox.pop(0)
            if stamp >= CONNECTED:
                handler(msg)

    def on_truth(self, msg):
        R = quat_to_matrix(msg.pose.pose.orientation)
        v, w = msg.twist.twist.linear, msg.twist.twist.angular
        p = msg.pose.pose.position
        self.truth = (seconds(msg.header.stamp), np.array([p.x, p.y]),
                      math.atan2(R[1, 0], R[0, 0]), (R @ [v.x, v.y, v.z])[:2], w.z)
        self.capsized |= bool(R[2, 2] < 0.0)

    def on_imu(self, msg):
        self.yaw_rate = msg.angular_velocity.z
        R = quat_to_matrix(msg.orientation)
        self.capsized |= bool(R[2, 2] < 0.0)
        if self.g('pose') == 'gnss':
            self.rotation = R

    def on_fix(self, msg):
        if msg.status.status == NavSatStatus.STATUS_NO_FIX or self.rotation is None:
            return
        antenna = to_world(msg.latitude, msg.longitude, msg.altitude, self.g('origin'))
        position = antenna - self.rotation @ self.vessel['sensors']['gps']
        sigma = math.sqrt(max(msg.position_covariance[0], 1e-6))
        self.filter.update(seconds(msg.header.stamp), position[:2], sigma)

    def on_odometry(self, msg):
        p = msg.pose.pose.position
        self.filter.update(seconds(msg.header.stamp), [p.x, p.y], ODOMETRY_SIGMA)
        self.rotation = quat_to_matrix(msg.pose.pose.orientation)

    def state(self, t):
        """Position, heading, velocity and yaw rate, or None without a pose yet."""
        if self.g('pose') == 'ground_truth':
            if self.truth is None:
                return None
            stamp, position, heading, velocity, yaw_rate = self.truth
            return position + (t - stamp) * velocity, heading, velocity, yaw_rate
        if self.rotation is None or self.yaw_rate is None or self.filter.t is None:
            return None
        heading = math.atan2(self.rotation[1, 0], self.rotation[0, 0])
        if self.follower and t - self.filter.measured > OUTAGE:
            self.filter.coast(t, self.follower.expected_velocity(heading))
        position, velocity = self.filter.predict(t)
        return position, heading, velocity, self.yaw_rate

    # Path and control -----------------------------------------------------

    def follow(self, legs, position):
        """Begin to follow the legs, or replace the current ones."""
        if self.follower is None or self.follower.finished:
            self.get_logger().info(
                f'{len(legs)} legs, {sum(leg.length for leg in legs):.0f} m')
        if self.follower is None:
            self.follower = PathFollower(legs, self.g('speed'), self.vessel,
                                         self.mean_velocity(position))
        else:
            self.follower.follow(legs)
        path = Path()
        path.header.frame_id = 'world'
        path.header.stamp = self.get_clock().now().to_msg()
        for x, y in [legs[0].start] + [leg.end for leg in legs]:
            pose = PoseStamped(header=path.header)
            pose.pose.position.x, pose.pose.position.y = float(x), float(y)
            pose.pose.orientation.w = 1.0
            path.poses.append(pose)
        self.path_pub.publish(path)

    def on_plan(self, msg):
        state = self.state(self.now())
        if state is None:
            self.early_plan = msg
            return
        problem = ('it is empty' if not msg.poses else
                   f"its frame is '{msg.header.frame_id}', not 'world'"
                   if msg.header.frame_id not in ('', 'world') else '')
        if problem:
            self.get_logger().warn(f'plan ignored: {problem}')
            return
        points = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        self.follow(plan_legs(points, state[0]), state[0])

    def mean_velocity(self, position):
        """Velocity since the first pose. Without thrust yet this is the drift."""
        t, start = self.first or (self.now(), position)
        return (position - start) / max(self.now() - t, 1.0)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def step(self):
        t, before = self.now(), self.t
        self.t = t
        if t < before:
            self.restart()
            return
        self.read_inbox(t)
        state = self.state(t)
        if state is None:
            if t > 5.0:
                self.get_logger().warn(f"no position from {self.g('pose')} yet, its stamps have "
                                       'to be simulation time', throttle_duration_sec=10.0)
            return
        if self.first is None:
            self.first = self.now(), state[0]
        if self.early_plan:
            self.on_plan(self.early_plan)
            self.early_plan = None
        if self.follower is None:
            if not self.lines or self.now() < self.first[0] + self.g('start_delay'):
                return
            self.follow(plan_survey(self.lines, state[0]), state[0])
        thrust = self.follower.step(self.now(), *state) if not self.capsized else (0.0, 0.0)
        for pub, value in zip(self.thrust_pubs, thrust):
            pub.publish(Float64(data=float(value)))
        name = self.follower.leg_name if not self.capsized else 'capsized'
        done = name in ('finished', 'capsized')
        if name != self.leg_name:
            self.leg_name = name
            self.leg_pub.publish(String(data=name))
            self.get_logger().info(f'{self.now():.1f} s: {name}')
            if done and self.g('exit_when_done'):
                self.create_timer(1.0, rclpy.try_shutdown)  # time to send the last messages
        if not done:
            self.error_pub.publish(Float64(data=float(self.follower.cross_track)))


if __name__ == '__main__':
    run_node(PathFollowerNode)
