"""The irregular sea of the coastal worlds in Python (JONSWAP model of src/Wavefield.cc).

The same parameters and seed give the same waves as in Gazebo.
"""

import math

import numpy as np

GRAVITY = 9.8                   # as in Wavefield.cc [m/s^2]


class WaveField:
    """Linear waves: a sum of cosines with fixed amplitudes, frequencies and directions."""

    def __init__(self, significant_height, period, direction_deg, seed, depth=0.0, number=100,
                 gamma=3.3, spreading=4.0, tau=2.0):
        """Names and units as in the conditions of a survey and in Wavefield.hh."""
        self.depth, self.tau = depth, tau
        peak = 2.0 * math.pi / period
        step = 3.5 * peak / 2000
        omega = 0.5 * peak + step * np.arange(2001)
        width = np.where(omega <= peak, 0.07, 0.09) * peak
        spectrum = (omega ** -5.0 * np.exp(-1.25 * (peak / omega) ** 4)
                    * gamma ** np.exp(-0.5 * ((omega - peak) / width) ** 2))
        if depth > 0.0:         # TMA spectrum
            kd = self._wavenumber(omega) * depth
            spectrum *= np.tanh(kd) ** 2 / (1.0 + 2.0 * kd / np.sinh(2.0 * kd))
        energy = np.concatenate([[0.0], np.cumsum(0.5 * (spectrum[1:] + spectrum[:-1]) * step)])

        generator = np.random.MT19937()
        generator._legacy_seeding(seed)             # the seeding of std::mt19937

        def uniform():
            return generator.random_raw() / 2.0 ** 32

        components = []
        for i in range(number):
            target = energy[-1] * (i + uniform()) / number
            phase = 2.0 * math.pi * uniform()
            angle = 0.0
            if spreading >= 0.0:
                while True:
                    angle = math.pi * (uniform() - 0.5)
                    if uniform() <= math.cos(angle) ** spreading:
                        break
            components.append((np.interp(target, energy, omega), phase, angle))
        self.omega, self.phase, angle = np.array(components).T
        angle += math.radians(direction_deg)
        self.amplitude = significant_height / 4.0 * math.sqrt(2.0 / number)
        self.wave_vector = (self._wavenumber(self.omega)
                            * np.stack([np.cos(angle), np.sin(angle)])).T

    def _wavenumber(self, omega):
        """Solution k of omega^2 = g k tanh(k depth)."""
        deep = omega ** 2 / GRAVITY
        if self.depth <= 0.0:
            return deep
        y = deep * self.depth
        x = y / np.sqrt(np.tanh(y))
        for _ in range(10):
            t = np.tanh(x)
            x = x - (x * t - y) / (t + x * (1.0 - t * t))
        return x / self.depth

    def surface(self, positions, time):
        """Elevation (n,) [m] and slope (n, 2) at horizontal positions (n, 2)."""
        theta = positions @ self.wave_vector.T - self.omega * time + self.phase
        growth = self.amplitude * (1.0 - math.exp(-time / self.tau))
        return growth * np.cos(theta).sum(axis=1), -growth * np.sin(theta) @ self.wave_vector

    def mean_square_slope(self):
        """Variance of the slope, sum of both directions."""
        return 0.5 * self.amplitude ** 2 * (self.wave_vector ** 2).sum()
