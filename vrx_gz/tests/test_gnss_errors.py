"""Tests of the GNSS error model."""

import numpy as np
import pytest

from vrx_gz.gnss_errors import (
    GnssErrors, MODES, ModeSchedule, NO_FIX, shift_position)


def run(seed=1, duration=600.0, rate=5.0, **schedule):
    """Modes, errors and reported standard deviations of one simulated receiver."""
    rng = np.random.default_rng(seed)
    receiver = GnssErrors(rng, ModeSchedule(rng, **schedule))
    t = np.arange(0.0, duration, 1.0 / rate)
    steps = [receiver.step(x) for x in t]
    return t, np.array([s[0] for s in steps]), np.array([s[1] for s in steps]), \
        np.array([s[2] for s in steps])


@pytest.mark.parametrize('mode', list(MODES))
def test_error_size(mode):
    # Many receivers at one instant: independent samples of the slow error.
    errors = np.array([run(seed, 1.0, best=mode)[2][-1] for seed in range(3000)])
    m = MODES[mode]
    assert errors.std(0) == pytest.approx([m.sigma_h, m.sigma_h, m.sigma_v], rel=0.05)
    assert np.abs(errors.mean(0)).max() < 4 * m.sigma_v / np.sqrt(3000)


def test_correlation_time():
    lag = 30.0
    pairs = np.array([run(seed, lag + 1.0, best='rtk_float')[2][[0, int(lag * 5)]]
                      for seed in range(3000)])
    correlation = np.corrcoef(pairs[:, 0, 0], pairs[:, 1, 0])[0, 1]
    assert correlation == pytest.approx(np.exp(-lag / MODES['rtk_float'].tau), abs=0.05)


def test_interruptions():
    _, modes, _, _ = run(3, 100000.0, 1.0, fraction=0.35, mean_duration=30.0)
    # The specified share is without corrections, RTK float follows each one.
    assert (modes == 'differential').mean() == pytest.approx(0.35, abs=0.03)
    changes = np.flatnonzero(modes[1:] != modes[:-1])
    after = {modes[i + 1] for i in changes if modes[i] == 'differential'}
    assert after == {'rtk_float'}


def test_outage_and_refix():
    t, modes, errors, _ = run(5, 200.0, outages=[[60, 20], [120, 10]])
    dark = modes == NO_FIX
    assert np.array_equal(dark, ((t >= 60) & (t < 80)) | ((t >= 120) & (t < 130)))
    assert np.isnan(errors[dark]).all() and np.isfinite(errors[~dark]).all()
    assert (modes[(t >= 80) & (t < 81.9)] == 'rtk_float').all()
    assert modes[-1] == 'rtk_fixed'


def test_same_seed_same_errors():
    a, b = (run(9, 100.0, fraction=0.3, mean_duration=10.0) for _ in range(2))
    assert np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])


def test_shift_position():
    # One minute of latitude is 1849 m at 37 deg, of longitude 1482 m.
    lat, lon, alt = shift_position(37.0, -76.0, 0.0, np.array([1482.4, 1849.7, 3.0]))
    assert lat - 37.0 == pytest.approx(1 / 60, rel=1e-3)
    assert lon + 76.0 == pytest.approx(1 / 60, rel=1e-3)
    assert alt == 3.0
