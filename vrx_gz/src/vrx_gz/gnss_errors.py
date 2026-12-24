"""Errors of a GNSS receiver whose solution changes between modes.

Each mode has a slowly varying error (first-order Gauss-Markov process per
axis) and white noise. A receiver starts in its best mode and leaves it during
interruptions of the RTK corrections (it falls back to another mode) and during
outages (no position at all). Every change of the mode makes the position jump.

Sizes of the errors, per axis:
  rtk_fixed     ZED-F9P data sheet UBX-21023276: 0.01 m + 1 ppm CEP horizontal
                and R50 vertical, here for a 10 km baseline
  rtk_float, differential, single
                DRMS horizontal and RMS vertical of a ZED-F9P in static tests,
                https://pmc.ncbi.nlm.nih.gov/articles/PMC10346409/ (Sensors 2023)
  white noise   zero-baseline RTK in the same tests
Time constants: 1000 s for single follows from the spread within and between
200 s records in arXiv 2606.06358, Table I. The others are assumptions.
"""

from dataclasses import dataclass

import numpy as np

from sensor_msgs.msg import NavSatStatus

NO_FIX = 'none'


@dataclass(frozen=True)
class Mode:
    sigma_h: float     # slowly varying error, east and north [m]
    sigma_v: float     # slowly varying error, up [m]
    tau: float         # its time constant [s]
    status: int        # as reported in NavSatFix


MODES = {
    'rtk_fixed': Mode(0.017, 0.030, 100.0, NavSatStatus.STATUS_GBAS_FIX),
    'rtk_float': Mode(0.35, 0.93, 100.0, NavSatStatus.STATUS_GBAS_FIX),
    'differential': Mode(0.90, 2.5, 300.0, NavSatStatus.STATUS_SBAS_FIX),
    'single': Mode(1.5, 3.6, 1000.0, NavSatStatus.STATUS_FIX),
}
WHITE_H, WHITE_V = 0.001, 0.002     # [m]


class ModeSchedule:
    """Mode of the solution over time.

    best            mode without disturbances
    fallback        mode while the corrections are interrupted
    fraction        share of the time with interrupted corrections
    mean_duration   mean duration of an interruption [s] (exponential)
    outages         list of (start, duration) without any position [s]
    refix_mean/std  time from the end of an interruption or outage until the
                    best mode is back [s]. RTK stays in rtk_float meanwhile.
    """

    def __init__(self, rng, best='rtk_fixed', fallback='differential', fraction=0.0,
                 mean_duration=30.0, outages=(), refix_mean=11.0, refix_std=4.0):
        if not 0.0 <= fraction < 1.0:
            raise ValueError('fraction of interruptions must be in [0, 1)')
        self.rng = rng
        self.best, self.fallback = best, fallback
        self.fraction, self.mean_duration = fraction, mean_duration
        self.outages = sorted((float(s), float(s) + float(d)) for s, d in outages)
        self.refix_mean, self.refix_std = refix_mean, refix_std
        self.refix_until = -np.inf
        self.interrupted = False
        self.next_change = self.draw_interval() if fraction > 0.0 else np.inf

    def draw_interval(self):
        """Time until the next change between corrections and no corrections."""
        mean = self.mean_duration
        if not self.interrupted:
            mean *= (1.0 - self.fraction) / self.fraction
        return self.rng.exponential(mean)

    def start_refix(self, end):
        if self.best == 'rtk_fixed':
            wait = max(self.rng.normal(self.refix_mean, self.refix_std), 2.0)
            self.refix_until = max(self.refix_until, end + wait)

    def mode(self, t):
        """Mode at time t [s]. Times must not decrease."""
        while t >= self.next_change:
            if self.interrupted:
                self.start_refix(self.next_change)
            self.interrupted = not self.interrupted
            self.next_change += self.draw_interval()
        while self.outages and t >= self.outages[0][1]:
            self.start_refix(self.outages.pop(0)[1])
        if self.outages and t >= self.outages[0][0]:
            return NO_FIX
        if self.interrupted:
            return self.fallback
        return 'rtk_float' if t < self.refix_until else self.best


class GnssErrors:
    """East, north and up error of the reported position."""

    def __init__(self, rng, schedule):
        self.rng = rng
        self.schedule = schedule
        self.t = None
        sigma = np.array([[m.sigma_h, m.sigma_h, m.sigma_v] for m in MODES.values()])
        self.sigma = dict(zip(MODES, sigma))
        self.slow = {name: s * rng.standard_normal(3) for name, s in self.sigma.items()}

    def step(self, t):
        """(mode, error ENU [m], standard deviation ENU [m]) at time t [s]."""
        dt = 0.0 if self.t is None else t - self.t
        self.t = t
        for name, mode in MODES.items():
            decay = np.exp(-dt / mode.tau)
            self.slow[name] = (decay * self.slow[name] + np.sqrt(1.0 - decay ** 2)
                               * self.sigma[name] * self.rng.standard_normal(3))
        mode = self.schedule.mode(t)
        if mode == NO_FIX:
            return mode, np.full(3, np.nan), np.full(3, np.nan)
        white = np.array([WHITE_H, WHITE_H, WHITE_V])
        error = self.slow[mode] + white * self.rng.standard_normal(3)
        return mode, error, np.hypot(self.sigma[mode], white)


def shift_position(lat_deg, lon_deg, alt, enu):
    """Move a WGS84 position by a small east, north, up offset [m]."""
    a, e2 = 6378137.0, 6.69437999014e-3
    lat = np.radians(lat_deg)
    w = np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
    meridian = a * (1.0 - e2) / w ** 3
    normal = a / w
    return (lat_deg + np.degrees(enu[1] / (meridian + alt)),
            lon_deg + np.degrees(enu[0] / ((normal + alt) * np.cos(lat))),
            alt + enu[2])
