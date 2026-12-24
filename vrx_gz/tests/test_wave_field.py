"""Tests of the Python copy of the wave field."""

import math

import numpy as np
import pytest

from vrx_gz.wave_field import WaveField


def test_same_waves_as_the_simulator():
    # Printed by a program that calls Wavefield::ComputeSurface() of src/Wavefield.cc
    sea = WaveField(0.5, 3.5, -90.0, 1, depth=2.1)
    rows = np.array(EXPECTED)
    for time, x, y, elevation, slope_x, slope_y in rows:
        z, slope = sea.surface(np.array([[x, y]]), time)
        assert z[0] == pytest.approx(elevation, abs=1e-9)
        assert slope[0] == pytest.approx([slope_x, slope_y], abs=1e-9)


def test_statistics():
    sea = WaveField(1.0, 4.5, 30.0, 5)
    positions = np.random.default_rng(1).uniform(-2000.0, 2000.0, (20000, 2))
    elevation, slope = sea.surface(positions, 100.0)
    assert 4.0 * elevation.std() == pytest.approx(1.0, abs=0.03)
    assert (slope ** 2).sum(axis=1).mean() == pytest.approx(sea.mean_square_slope(), rel=0.05)
    # The slope is the derivative of the elevation, steepest in the direction of the waves
    step = np.array([[1e-4, 0.0]])
    difference = (sea.surface(positions + step, 100.0)[0] - sea.surface(positions - step, 100.0)[0])
    assert difference / 2e-4 == pytest.approx(slope[:, 0], abs=1e-5)
    direction = np.array([math.cos(math.radians(30.0)), math.sin(math.radians(30.0))])
    assert (slope @ direction).std() > 1.5 * (slope @ [-direction[1], direction[0]]).std()


EXPECTED = [
    (2, -196.9, 89.3, 0.2148564705, 0.02544336057, -0.09181163239),
    (87, -41.9, 54.3, -0.02280962024, -0.04975569609, -0.1731439511),
    (172, 113.1, 19.3, 0.2271331272, -0.00206727712, -0.1034865452),
    (257, 268.1, -15.7, -0.2173572394, 0.05166996567, 0.1012178749)]
