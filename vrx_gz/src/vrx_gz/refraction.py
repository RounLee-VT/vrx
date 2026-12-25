"""Bent rays of sound in water whose sound speed changes with the depth.

The speed is linear between the depths of a profile. There a ray is an arc of a circle, and
p = cos(angle to the horizontal) / speed is the same along the whole ray (Snell's law). For
a layer in which the speed goes from a to b, with the sines A and B of the angle at its ends,

  horizontal distance = p (a + b) / (A + B) * thickness
  travel time         = (artanh(A) - artanh(B)) / (b - a) * thickness

The ray that connects the sonar with a point (eigenray) is found by Newton's method, so that
nothing is approximated: the layers can be thick and the gradients large.

The layers are horizontal and at rest. Internal waves, and the motion of the layers with the
waves of the surface, are not modelled.
"""

from __future__ import annotations

import numpy as np

from vrx_gz.roots import find_root
from vrx_gz.sonar_acoustics import fan_directions

FAR = 1e4                       # end of the constant layers above and below a profile [m]
CLOSEST = 1e-6                  # smallest horizontal and vertical distance of a point [m]
ACCURACY = 1e-7                 # of the horizontal distance at which a ray ends [m]


class SoundSpeedProfile:
    """Sound speed that is linear between some depths, constant above and below them."""

    def __init__(self, nodes: list):
        """nodes   pairs (depth below the mean water surface [m], speed [m/s]), downwards"""
        depths, speeds = np.array(nodes, float).reshape(-1, 2).T
        if len(depths) == 0 or np.any(np.diff(depths) <= 0.0) or np.any(speeds <= 0.0):
            raise ValueError('a profile needs pairs (depth, speed) with increasing depths')
        self.edges = np.concatenate([[-FAR], depths, [FAR]])                    # of the layers
        self.speeds = np.concatenate([speeds[:1], speeds, speeds[-1:]])         # at the edges
        self.gradients = np.diff(self.speeds) / np.diff(self.edges)             # in the layers

    def speed(self, depth):
        """Sound speed at some depths [m/s]."""
        return np.interp(depth, self.edges, self.speeds)

    def _layers(self, one: np.ndarray, other: np.ndarray) -> tuple:
        """Parts of the layers between two depths (n,), as arrays (layers, n): thickness [m]
        and speeds at both ends [m/s]. Layers that are not in between have no thickness."""
        first, last = self.edges[:-1, None], self.edges[1:, None]
        upper = np.clip(np.minimum(one, other), first, last)
        lower = np.clip(np.maximum(one, other), first, last)
        start, gradient = self.speeds[:-1, None], self.gradients[:, None]
        return lower - upper, start + gradient * (upper - first), start + gradient * (lower - first)

    @staticmethod
    def _path(layers: tuple, fastest: np.ndarray, square: np.ndarray) -> tuple:
        """Horizontal distance [m] and travel time [s] of rays through layers.

        fastest   a speed that is at least as high as those in the layers [m/s]
        square    squared sine of the angle where the ray has (or would have) this speed

        The third result is the sum of distance / (A B), needed for a derivative.
        """
        thickness, a, b = layers
        inside = thickness > 0.0

        def sine(speed):
            """1 - (p speed)^2, written without the difference of nearly equal numbers."""
            slower = (fastest - speed) * (fastest + speed) / fastest ** 2
            return np.sqrt(square + (1.0 - square) * np.maximum(slower, 0.0))

        p = np.sqrt(1.0 - square) / fastest
        sine_a, sine_b = sine(a), sine(b)
        with np.errstate(divide='ignore', invalid='ignore'):
            distance = np.where(inside, p * (a + b) * thickness / (sine_a + sine_b), 0.0)
            slope = np.where(inside, distance / (sine_a * sine_b), 0.0)
            # The formula for the time, in a form that is also right for a = b
            share = ((a + b) * (1.0 + sine_a * sine_b)
                     / ((sine_a + sine_b) * (a ** 2 + b ** 2 - (p * a * b) ** 2)))
            u = share * (b - a)
            stretch = np.where(np.abs(u) < 1e-4, 1.0 + u ** 2 / 3.0, np.arctanh(u) / u)
            time = np.where(inside, thickness * share * stretch, 0.0)
        return distance.sum(axis=0), time.sum(axis=0), slope.sum(axis=0)

    def eigenrays(self, depth: float, distance: np.ndarray, target: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
        """Rays from the sonar to points.

        depth      of the sonar [m]
        distance   horizontal, from the sonar to the points [m]
        target     depths of the points [m]

        Returns the travel time in one direction [s] and the sine of the angle at the
        sonar, positive for a ray that leaves downwards. NaN: no direct ray gets there.
        """
        distance = np.maximum(distance, CLOSEST)
        apart = np.where(np.abs(target - depth) < CLOSEST, CLOSEST, target - depth)
        layers = self._layers(np.full(len(apart), depth), depth + apart)
        fastest = np.where(layers[0] > 0.0, np.maximum(layers[1], layers[2]), 0.0).max(axis=0)
        # The ray that is horizontal where the speed is highest gets furthest. Points beyond
        # its end are reached by rays that turn, or not at all.
        turns = distance > self._path(layers, fastest, np.zeros(len(apart)))[0]
        # Newton's method for the tangent of the angle to the horizontal at the fastest place,
        # from the one of the straight line on. 1 / distance is nearly linear in this tangent.
        tangent = np.abs(apart) / distance
        for _ in range(20):
            square = tangent ** 2 / (1.0 + tangent ** 2)
            reached, time, slope = self._path(layers, fastest, square)
            missing = np.where(turns, 0.0, distance - reached)
            if np.abs(missing).max(initial=0.0) < ACCURACY:
                break
            step = missing * reached / distance * (1.0 + tangent ** 2) / (slope * tangent)
            tangent = np.maximum(tangent - step, 0.1 * tangent)
        cosine = np.sqrt(1.0 - square) / fastest * self.speed(depth)
        if turns.any():
            time[turns], cosine[turns], apart[turns] = self._turning_rays(
                depth, distance[turns], depth + apart[turns], fastest[turns])
        return time, np.sign(apart) * np.sqrt(np.maximum(1.0 - cosine ** 2, 0.0))

    def _turning_rays(self, depth: float, distance: np.ndarray, target: np.ndarray,
                      fastest: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rays that leave the faster end away from the other end, turn and come back.

        They connect ends of nearly the same depth. Only rays that turn in the layer of the
        faster end are found. Points that need others get no echo.

        fastest   highest speed between both ends [m/s]

        Returns travel time [s], cosine of the angle at the sonar, and the direction: 1 for a
        ray that turns below both ends, -1 above them.
        """
        source = np.full(len(target), depth)
        top, bottom = np.minimum(source, target), np.maximum(source, target)
        down = self.speed(bottom) > self.speed(top)
        fast = np.where(down, bottom, top)
        end = np.where(down, self.edges[np.searchsorted(self.edges, bottom, side='right')],
                       self.edges[np.searchsorted(self.edges, top, side='left') - 1])
        time, cosine = np.full((2, len(target)), np.nan)
        # The speed has to grow beyond the faster end, and it must not be higher in between.
        some = np.flatnonzero((self.speed(end) > self.speed(fast))
                              & (fastest <= self.speed(fast) + 1e-9))
        source, target, distance, fast, end = (
            values[some] for values in (source, target, distance, fast, end))

        def ray(share):
            """Distance [m], time [s] and highest speed of a ray that turns between fast (share
            0) and end (share 1). The distance is nearly linear in this share."""
            # Not beyond `end` by a rounding error: there the ray would stay horizontal
            turn = np.clip(fast + share ** 2 * (end - fast), np.minimum(fast, end),
                           np.maximum(fast, end))
            highest = self.speed(turn)
            parts = [self._path(self._layers(z, turn), highest, np.zeros(len(turn)))
                     for z in (source, target)]
            return parts[0][0] + parts[1][0], parts[0][1] + parts[1][1], highest

        near, far = np.zeros(len(some)), np.ones(len(some))
        too_short, too_long = ray(near)[0] - distance, ray(far)[0] - distance
        share = find_root(lambda s: ray(s)[0] - distance, near, far, too_short,
                          np.abs(too_long), steps=12)
        _, seconds, highest = ray(share)
        time[some] = np.where(too_long >= 0.0, seconds, np.nan)
        cosine[some] = np.where(too_long >= 0.0, self.speed(depth) / highest, np.nan)
        return time, cosine, np.where(down, 1.0, -1.0)

    def apparent_points(self, points: np.ndarray, up: np.ndarray, depth: float) -> np.ndarray:
        """Where points seem to be for a sonar that knows the sound speed at its own place.

        The echo of a point arrives with the travel time and from the direction of the bent
        ray. The apparent point lies in this direction, as far away as sound with the speed
        at the sonar travels in this time. NaN: no direct ray gets to the point.

        points   (n, 3) relative to the sonar [m], in any frame
        up       unit vector to the zenith in this frame
        depth    of the sonar below the mean water surface [m]
        """
        height = points @ up
        across = points - height[:, None] * up
        distance = np.maximum(np.linalg.norm(across, axis=1), CLOSEST)
        time, sine = self.eigenrays(depth, distance, depth - height)
        direction = (np.sqrt(1.0 - sine ** 2) / distance)[:, None] * across - sine[:, None] * up
        return self.speed(depth) * time[:, None] * direction


def visible(points: np.ndarray, hit: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Which apparent points a sonar sees: those that no nearer ground hides.

    Bent rays can end at points that straight rays reach, only after they have gone through
    the ground. On the way outwards from the nadir such points do not appear further out than
    the points before them.

    points   (rows, columns, 3) apparent hits of a fan of rays in the sensor frame [m]
    hit      (rows, columns) False where a ray has no hit
    up       unit vector to the zenith in this frame
    """
    across, _ = fan_directions(up)
    angle = np.abs(np.arctan2(points @ across, -(points @ up)))     # from the nadir
    reached = hit & np.isfinite(angle)
    angle = np.where(reached, angle, 0.0)
    start = np.where(reached, angle, np.inf).min(axis=0).argmin()   # column at the nadir
    before = np.concatenate([np.maximum.accumulate(angle[:, start::-1], axis=1)[:, :0:-1],
                             np.maximum.accumulate(angle[:, start:], axis=1)], axis=1)
    return reached & (angle >= before)
