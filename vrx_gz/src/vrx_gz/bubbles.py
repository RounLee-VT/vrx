"""Clouds of bubbles near the hull that weaken the sound of the sonar for some seconds.

Breaking waves, the hull itself and propellers, also those of an earlier line, carry air
into the water. The loss of sound is modelled as shot noise: clouds reach the sonar at random
times (Poisson process), and the loss that each of them causes decays exponentially,

  loss(t) = sum over the earlier clouds of  peak * exp(-(t - arrival) / duration)   [dB]

with peaks from an exponential distribution. The loss is that of the way out and back
together. It weakens all echoes of a ping alike, but not the noise of the receiver. The sonar
model then loses points or measures worse angles because of the lower signal-to-noise ratio.

Not modelled: clouds that cover only a part of the fan, and echoes from the bubbles.
"""

from __future__ import annotations

import math

import numpy as np

BLOCK = 60.0                    # the clouds are drawn for blocks of this length [s]
MEMORY = 15.0                   # a cloud is forgotten after so many durations


class BubbleClouds:
    """Loss of sound over time. The same seed gives the same clouds at the same times."""

    def __init__(self, seed: int, rate: float, duration: float, attenuation: float):
        """
        rate          mean number of clouds per minute
        duration      time constant with which the loss of a cloud decays [s]
        attenuation   mean loss when a cloud arrives, way out and back together [dB]
        """
        if rate < 0.0 or duration <= 0.0 or attenuation < 0.0:
            raise ValueError('bubbles need rate >= 0, duration > 0 and attenuation >= 0')
        self.seed, self.rate, self.duration = seed, rate, duration
        self.attenuation = attenuation

    def clouds(self, block: int) -> tuple[np.ndarray, np.ndarray]:
        """Arrival [s] and peak loss [dB] of all clouds of one block of time."""
        rng = np.random.default_rng([*b'bubbles', self.seed, block % 2 ** 32])
        number = rng.poisson(self.rate * BLOCK / 60.0)
        return BLOCK * (block + rng.uniform(size=number)), rng.exponential(self.attenuation, number)

    def loss(self, time) -> np.ndarray:
        """Loss [dB] at one or many times [s]."""
        first = math.floor((np.min(time) - MEMORY * self.duration) / BLOCK)
        total = np.zeros(np.shape(time))
        for block in range(first, math.floor(np.max(time) / BLOCK) + 1):
            arrival, peak = self.clouds(block)
            since = np.subtract.outer(time, arrival)                # (times, clouds) [s]
            decay = np.where(since >= 0.0, np.exp(-np.maximum(since, 0.0) / self.duration), 0.0)
            total = total + decay @ peak
        return total


def whitecap_clouds(wind_speed: float, wave_period: float, vessel_speed: float) -> dict:
    """Arguments of BubbleClouds for the breaking waves of a sea state, without those bubbles
    that the vessel makes itself.

    wind_speed     10 m above the water [m/s]
    wave_period    peak period [s]
    vessel_speed   through the water [m/s]

    From the literature:
      Share of the time in clouds: whitecap coverage 3.84e-6 * wind_speed^3.41 (Monahan and
      O'Muircheartaigh 1980, J. Phys. Oceanogr. 10, 2094-2099). It counts the foam at the
      surface, the bubbles below may cover more.
      A drifting buoy saw dense clouds for 12 s, two mean periods of the wind sea (Derakhti et
      al. 2024, J. Geophys. Res. Oceans 129, e2023JC019753, wind 11 m/s). In a storm it was
      40 s, four periods. These are averages of the longest third of the clouds. Faint clouds
      stayed for 100 s and 200 s.
    Assumed:
      All clouds stay for two peak periods.
      A cloud is as long as a tenth of the wavelength. The vessel leaves it after this way.
      The mean loss is 10 dB: 0.4 m of water with a share of 1e-4 of air in bubbles with a
      radius of 0.1 mm, passed twice (12.7 dB/m at 451 kHz, from the extinction cross section
      of single bubbles). Bubbles of other sizes change this number much.
    """
    coverage = 3.84e-6 * wind_speed ** 3.41
    length = 0.1 * 9.81 * wave_period ** 2 / (2.0 * math.pi)        # of a cloud [m], deep water
    duration = 1.0 / (vessel_speed / length + 1.0 / (2.0 * wave_period))
    return {'rate': 60.0 * coverage / duration, 'duration': duration, 'attenuation': 10.0}
