#!/usr/bin/env python3
"""Battery of the vessel: energy used by the thrusters and everything else.

Power = coefficient * |thrust|^1.5 per thruster (constant efficiency of the
propeller) + hotel load, with the values of the vessel file. The thrust is the
command, limited to the largest thrust. /wamv/battery (sensor_msgs/BatteryState)
is published once per second; its current is the mean since the last message, so
that the sum of -voltage * current * time is the energy used. An empty battery
is reported but does not stop the vessel.
"""

from functools import partial

from rclpy.node import Node
from sensor_msgs.msg import BatteryState
from std_msgs.msg import Float64
import yaml

from vrx_gz.ros_helpers import run_node

NAN = float('nan')


class BatterySim(Node):
    def __init__(self):
        super().__init__('battery_sim')
        self.declare_parameter('vessel_file', '')   # wamv_gazebo/urdf/vessels/*.yaml
        with open(self.get_parameter('vessel_file').value) as f:
            vessel = yaml.safe_load(f)
        self.power = vessel['power']
        self.max_thrust = vessel['thrusters']['max_thrust']
        self.thrust = {'left': 0.0, 'right': 0.0}
        self.t = None
        self.t_published = None
        self.used = 0.0                 # [Wh]
        self.used_published = 0.0
        self.pub = self.create_publisher(BatteryState, '/wamv/battery', 10)
        for side in self.thrust:
            # partial() fills in the first argument of on_thrust
            self.create_subscription(Float64, f'/wamv/thrusters/{side}/thrust',
                                     partial(self.on_thrust, side), 10)
        self.create_timer(1.0, self.publish)

    def integrate(self):
        """Add the energy since the last call and return the time [s]."""
        t = self.get_clock().now().nanoseconds * 1e-9
        if self.t is not None and t > self.t:
            watts = self.power['hotel'] + self.power['coefficient'] * sum(
                abs(f) ** 1.5 for f in self.thrust.values())
            self.used += watts * (t - self.t) / 3600.0
        self.t = t
        return t

    def on_thrust(self, side, msg):
        self.integrate()
        self.thrust[side] = min(max(msg.data, -self.max_thrust), self.max_thrust)

    def publish(self):
        t = self.integrate()
        if self.t_published is not None and t > self.t_published:
            volts, capacity = self.power['voltage'], self.power['battery']
            watts = 3600.0 * (self.used - self.used_published) / (t - self.t_published)
            left = max(capacity - self.used, 0.0)
            if self.used >= capacity > self.used_published:
                self.get_logger().warn('battery empty')
            msg = BatteryState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.voltage = volts
            msg.temperature = NAN
            msg.current = -watts / volts
            msg.charge = left / volts                               # [Ah]
            msg.capacity = msg.design_capacity = capacity / volts   # [Ah]
            msg.percentage = left / capacity                        # 0 to 1
            msg.power_supply_status = BatteryState.POWER_SUPPLY_STATUS_DISCHARGING
            msg.present = True
            self.pub.publish(msg)
        self.t_published, self.used_published = t, self.used


if __name__ == '__main__':
    run_node(BatterySim)
