"""Follow survey lines with a vessel that has one thruster on each side.

Guidance: line of sight to a point ahead on the leg (Fossen, Handbook of Marine
Craft Hydrodynamics and Motion Control) gives the velocity over ground that the
vessel should have. Less the drift, which is the part of its velocity that does
not come from its own thrust, this is the velocity it needs through the water,
and that is where it heads. The drift by current, waves and wind is estimated in
the world frame from the measured velocity over ground and the speed through the
water at which the drag equals the thrust. Control: the heading error sets a yaw
rate, a PI controller with the drag as feedforward turns the vessel at this
rate, and a P controller with the drag as feedforward holds the speed. The
vessel slows down at the end of a leg and turns on the spot. All its data come
from the vessel file (wamv_gazebo).
"""

from dataclasses import dataclass
import math

import numpy as np
import yaml

SMOOTHING = 2.0         # time constant of measured speed and thrust, against waves [s]
DRIFT_TIME = 10.0       # time constant of the drift estimate [s]
STEERAGE = 0.3          # least speed through the water, part of the wanted speed
HEADING_GAIN = 0.5      # yaw rate per heading error [1/s]
INTEGRAL_TIME = 8.0     # of the yaw controller [s]
ON_COURSE = 0.3         # heading error below which drift and integral change [rad]
STOP_TIME = 3.0         # slows down when the corner is nearer than speed * this [s]
CORNER_SPEED = 0.5      # speed at a corner, part of the wanted speed
CORNER = 0.35           # change of direction that counts as a corner [rad]
AT_START = 5.0          # distance from which the first line starts right away [m]


@dataclass
class Leg:
    """Straight part of the path."""

    name: str           # 'line <id>', 'transfer' or 'plan'
    start: np.ndarray   # world x, y [m]
    end: np.ndarray

    @property
    def length(self):
        return float(np.hypot(*(self.end - self.start)))

    @property
    def direction(self):
        """From east to north [rad]."""
        d = self.end - self.start
        return math.atan2(d[1], d[0])

    def locate(self, position):
        """Distance of a position along the leg and to its left [m]."""
        r = np.asarray(position) - self.start
        c, s = math.cos(self.direction), math.sin(self.direction)
        return c * r[0] + s * r[1], -s * r[0] + c * r[1]

    def distance(self, position):
        """Shortest distance between a position and the leg [m]."""
        along, left = self.locate(position)
        return math.hypot(max(-along, along - self.length, 0.0), left)


def read_lines(path, ids='', offset=0.0):
    """Survey lines of a YAML file as legs.

    ids      lines to use, in this order, e.g. '3,4,7'; empty for all
    offset   shift of all lines to their left [m], for another route
    """
    with open(path) as f:
        table = {line['id']: line for line in yaml.safe_load(f)['lines']}
    chosen = [int(i) for i in ids.replace(',', ' ').split()] or list(table)
    unknown = [i for i in chosen if i not in table]
    if unknown:
        raise ValueError(f'no survey lines {unknown} in {path}, it has {list(table)}')
    legs = []
    for i in chosen:
        start, end = (np.array(table[i][k], float) for k in ('start', 'end'))
        d = (end - start) / np.hypot(*(end - start))
        shift = offset * np.array([-d[1], d[0]])
        legs.append(Leg(f'line {i}', start + shift, end + shift))
    return legs


def connect(a, b):
    """Way points from the end of leg a to the start of leg b.

    Between parallel lines the vessel crosses where both exist: the longer one
    may pass an obstacle that ends the shorter one.
    """
    da, db = a.end - a.start, b.end - b.start
    if abs(da @ db) < 0.98 * a.length * b.length:
        return [b.start]
    d = da / a.length
    level = min(d @ a.end, d @ b.start)
    return [a.end + d * (level - d @ a.end), b.start + d * (level - d @ b.start), b.start]


def plan_survey(lines, position=None):
    """Legs through all survey lines, each from the end next to the vessel."""
    legs = []
    for line in lines:
        if legs:
            here = legs[-1].end
            if np.hypot(*(line.end - here)) < np.hypot(*(line.start - here)):
                line = Leg(line.name, line.end, line.start)
            points = connect(legs[-1], line)
        else:
            here = line.start if position is None else np.asarray(position, float)
            points = [line.start] if np.hypot(*(line.start - here)) > AT_START else []
        for point in points:
            if np.hypot(*(point - here)) > 0.5:
                legs.append(Leg('transfer', here, point))
                here = point
        legs.append(line)
    return legs


def plan_legs(points, position):
    """Legs along the points of a planned path.

    A planner needs time: the vessel may have passed the first points already. It
    begins with the part of the path next to it, or goes to the first point if
    that is far away.
    """
    legs = []
    here, *others = np.asarray(points, float)
    for point in others:
        if np.hypot(*(point - here)) > 0.01:        # without repeated points
            legs.append(Leg('plan', here, point))
            here = point
    first = 0
    while (first + 1 < len(legs)
           and legs[first + 1].distance(position) <= legs[first].distance(position)):
        first += 1
    if legs and legs[first].distance(position) <= AT_START:
        return legs[first:]
    begin = legs[0].start if legs else here
    return [Leg('plan', np.asarray(position, float), begin)] + legs


def wrap(angle):
    """Angle in [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def clip(value, limit):
    return min(max(value, -limit), limit)


class PathFollower:
    """Thrust commands that keep a vessel on a list of legs.

    legs     list of Leg
    speed    over ground [m/s]
    vessel   content of the vessel file
    drift    first guess of the velocity over ground without thrust, world x, y [m/s]
    """

    def __init__(self, legs, speed, vessel, drift=(0.0, 0.0)):
        self.follow(legs)
        self.speed = speed
        self.coefficients = vessel['drag']
        self.arm = abs(vessel['thrusters']['left'][1])
        self.max_thrust = vessel['thrusters']['max_thrust']
        self.lookahead = vessel['control']['lookahead'] * speed     # [m]
        self.max_yaw_rate = vessel['control']['yaw_rate']
        self.t = None
        self.forward = 0.0                  # smoothed speed ahead over ground [m/s]
        self.thrust = 0.0                   # smoothed sum of both thrusters [N]
        self.drift = np.array(drift, float)
        self.moment = 0.0                   # integral part of the yaw controller [N m]

    def follow(self, legs):
        """Replace the legs. What was learned about speed and drift is kept."""
        self.legs = legs
        self.index = 0
        self.cross_track = 0.0              # to the left of the leg [m]

    @property
    def finished(self):
        return self.index >= len(self.legs)

    @property
    def leg_name(self):
        return 'finished' if self.finished else self.legs[self.index].name

    def look_ahead(self, to_go):
        """Direction of the path where a turn that begins now takes effect [rad], and
        distance to the next corner or the end [m].

        to_go: rest of the current leg [m]. The path of a planner can be a curve
        of many short legs; only a sharp bend counts as a corner.
        """
        direction = last = self.legs[self.index].direction
        for leg in self.legs[self.index + 1:]:
            if to_go > STOP_TIME * self.speed or abs(wrap(leg.direction - last)) > CORNER:
                break
            last = leg.direction
            if to_go < self.speed / HEADING_GAIN:
                direction = last
            to_go += leg.length
        return direction, to_go

    def drag(self, speed):
        """Drag [N] at a speed ahead through the water [m/s]."""
        return self.coefficients['xU'] * speed + self.coefficients['xUU'] * speed * abs(speed)

    def speed_from(self, thrust):
        """Speed ahead through the water [m/s] at which the drag equals the thrust [N]."""
        a, b = self.coefficients['xUU'], self.coefficients['xU']
        return math.copysign((math.sqrt(b * b + 4.0 * a * abs(thrust)) - b) / (2.0 * a), thrust)

    def expected_velocity(self, heading):
        """Velocity over ground from thrust and drift, world x, y [m/s]."""
        ahead = np.array([math.cos(heading), math.sin(heading)])
        return self.speed_from(self.thrust) * ahead + self.drift

    def step(self, t, position, heading, velocity, yaw_rate):
        """Thrust of the left and the right thruster [N].

        t in seconds, position and velocity over ground in the world frame,
        heading from east to north [rad], yaw rate to the left [rad/s].
        """
        dt = min(max(t - self.t, 0.0), 0.5) if self.t is not None else 0.0
        self.t = t
        ahead = np.array([math.cos(heading), math.sin(heading)])
        self.forward += dt / (SMOOTHING + dt) * (ahead @ velocity - self.forward)

        while not self.finished:
            leg = self.legs[self.index]
            along, self.cross_track = leg.locate(position)
            to_go = leg.length - along
            if to_go > 0.0:
                break
            self.index += 1
        if self.finished:
            self.thrust -= dt / (SMOOTHING + dt) * self.thrust
            return 0.0, 0.0

        # Wanted velocity over ground, and from it the one through the water
        direction, to_corner = self.look_ahead(to_go)
        speed = min(self.speed, max(to_corner / STOP_TIME, CORNER_SPEED * self.speed))
        course = direction - math.atan2(self.cross_track, self.lookahead)
        to_line = np.array([math.cos(course), math.sin(course)])
        own = speed * to_line - self.drift
        own += max(STEERAGE * speed - own @ to_line, 0.0) * to_line
        error = wrap(math.atan2(own[1], own[0]) - heading)
        on_course = abs(error) < ON_COURSE
        if on_course:
            self.drift += dt / DRIFT_TIME * (
                velocity - self.speed_from(self.thrust) * ahead - self.drift)

        d = self.coefficients
        rate = clip(HEADING_GAIN * error, self.max_yaw_rate)
        gain = d['nR'] + 2.0 * d['nRR'] * abs(rate)
        moment = d['nR'] * rate + d['nRR'] * rate * abs(rate) + gain * (rate - yaw_rate)
        if on_course:
            self.moment += d['nR'] * HEADING_GAIN * error * dt / INTEGRAL_TIME
        self.moment = clip(self.moment, d['nR'] * self.max_yaw_rate)

        speed = math.hypot(*own) * max((math.cos(error) - 0.7) / 0.3, 0.0)  # 0 above 45 deg
        gain = d['xU'] + 2.0 * d['xUU'] * self.speed
        force = self.drag(speed) + 0.5 * gain * (speed + self.drift @ ahead - self.forward)

        turn = clip((moment + self.moment) / (2.0 * self.arm), self.max_thrust)
        push = clip(force / 2.0, self.max_thrust - abs(turn))
        self.thrust += dt / (SMOOTHING + dt) * (2.0 * push - self.thrust)
        return push - turn, push + turn


class PositionFilter:
    """Kalman filter for the horizontal position and velocity of the vessel.

    Both axes have the same variances. The velocity changes by white noise with
    the density `acceleration` [m/s^2/sqrt(Hz)].
    """

    def __init__(self, acceleration=0.3):
        self.q = acceleration ** 2
        self.t = None
        self.measured = None            # time of the last measurement [s]
        self.x = np.zeros((2, 2))       # rows: position, velocity; columns: x, y

    def predict(self, t):
        """Position and velocity at time t [s]."""
        dt = t - self.t
        return self.x[0] + dt * self.x[1], self.x[1].copy()

    def advance(self, t):
        """Go on to time t [s] without a measurement."""
        dt = max(t - self.t, 0.0)
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = self.q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.t = t

    def coast(self, t, velocity):
        """Go on to time t [s] with a known velocity: dead reckoning in an outage."""
        self.x[1] = velocity
        self.advance(t)

    def update(self, t, position, sigma):
        """Use a measured position with the standard deviation sigma [m]."""
        self.measured = t
        if self.t is None:
            self.t = t
            self.x[0] = position
            self.P = np.diag([sigma ** 2, 1.0])
            return
        self.advance(t)
        gain = self.P[:, 0] / (self.P[0, 0] + sigma ** 2)
        self.x = self.x + np.outer(gain, np.asarray(position) - self.x[0])
        self.P = self.P - np.outer(gain, self.P[0])
