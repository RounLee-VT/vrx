"""Tests of the water properties against published check values."""

import pytest

from vrx_gz import water


def test_density():
    # Check values of the UNESCO equation of state
    assert water.density(5.0, 0.0) == pytest.approx(999.96675, abs=1e-4)
    assert water.density(5.0, 35.0) == pytest.approx(1027.67547, abs=1e-4)
    assert water.density(25.0, 35.0) == pytest.approx(1023.34306, abs=1e-4)


def test_sound_speed():
    # Fresh water at 20 deg C: 1482 m/s (Medwin's formula is within 2 m/s)
    assert water.sound_speed(20.0, 0.0) == pytest.approx(1482.0, abs=2.0)
    assert water.sound_speed(10.0, 35.0) == pytest.approx(1490.0, abs=0.5)


def test_absorption():
    # Sea water at 100 kHz and 10 deg C absorbs about 34 dB/km. At 451 kHz
    # fresh water absorbs less than half as much as sea water.
    assert 1000 * water.absorption(100e3, 10.0, 35.0) == pytest.approx(34.0, abs=2.0)
    assert water.absorption(451e3, 15.0, 0.0) < 0.5 * water.absorption(451e3, 15.0, 35.0)


def test_surface_slope():
    # Clean surface at 10 m/s: total variance 0.054
    assert 2 * water.surface_slope(10.0) ** 2 == pytest.approx(0.0542, abs=1e-4)
