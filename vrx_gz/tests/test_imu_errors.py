"""Errors of the simulated IMU."""

import numpy as np

from vrx_gz.imu_errors import BIAS_MEAN, BIAS_STD, DRIFT_STD, WHITE, ImuErrors


def series(errors, times):
    values = [errors.at(t) for t in times]
    return np.array([a for a, _ in values]), np.array([b for _, b in values])


def test_errors_depend_on_seed_and_time_only():
    times = np.arange(20.0, 25.0, 0.004)
    first = series(ImuErrors(3, 0.01, 0.02), times)
    late = ImuErrors(3, 0.01, 0.02)
    late.at(24.0)               # started later, and the time went back
    assert np.array_equal(first[0], series(late, times)[0])
    assert np.array_equal(first[1], series(late, times)[1])
    assert not np.allclose(first[0], series(ImuErrors(4, 0.01, 0.02), times)[0])


def test_noise_and_bias():
    noise = series(ImuErrors(1), np.arange(0.0, 60.0, 0.004))[0]
    assert np.allclose(noise.std(axis=0), WHITE, rtol=0.05)
    assert np.all(np.abs(noise.mean(axis=0)) < BIAS_MEAN + 4 * BIAS_STD + 4 * DRIFT_STD)
    # White: neighbouring samples are independent
    x = noise - noise.mean(axis=0)
    assert np.abs((x[1:] * x[:-1]).mean(axis=0) / x.var(axis=0)).max() < 0.05


def test_orientation_error():
    turns = np.concatenate([series(ImuErrors(seed, 0.01, 0.03), np.arange(0.0, 1000.0, 10.0))[1]
                            for seed in range(1, 21)])
    assert np.allclose(np.sqrt((turns ** 2).mean(axis=0)), [0.01, 0.01, 0.03], rtol=0.15)
    # It changes slowly, without steps
    fine = series(ImuErrors(1, 0.01, 0.03), np.arange(0.0, 30.0, 0.004))[1]
    assert np.abs(np.diff(fine, axis=0)).max() < 1e-4
