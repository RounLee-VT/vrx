"""Tests of the loss of sound by bubbles: its statistics, and what it does to the echoes."""

import json
import math

import numpy as np
import pytest
from scipy import stats

from vrx_gz.bubbles import BubbleClouds, whitecap_clouds
from vrx_gz.coastal_materials import MaterialMap
from vrx_gz.sonar_model import SonarModel

# Direct echoes only, from 8 to 14 m in steps of 3 cm
QUIET = {'surface_reflection': 0.0, 'bottom_reflection': 0.0, 'range_min': 8.0,
         'range_max': 14.0, 'range_steps': 200}


def test_statistics():
    # Shot noise with exponential peaks and decay has a gamma distribution, and Campbell's
    # theorem gives its mean and variance.
    rate, duration, attenuation = 6.0, 5.0, 8.0
    clouds = BubbleClouds(1, rate, duration, attenuation)
    times = 2.0 * duration * np.arange(20000)           # nearly independent
    loss = np.concatenate([clouds.loss(part) for part in np.split(times, 200)])
    shape = rate / 60.0 * duration                      # mean number of clouds at a time
    assert loss.mean() == pytest.approx(shape * attenuation, rel=0.03)
    assert loss.var() == pytest.approx(shape * attenuation ** 2, rel=0.08)
    for level in (0.5, 4.0, 15.0):
        expected = stats.gamma.sf(level, shape, scale=attenuation)
        assert np.mean(loss > level) == pytest.approx(expected, abs=0.01)


def test_a_cloud_decays():
    clouds = BubbleClouds(3, 0.2, 4.0, 10.0)
    arrivals, peaks = (np.concatenate(values) for values in
                       zip(*(clouds.clouds(block) for block in range(400))))
    order = np.argsort(arrivals)
    alone = order[1:-1][(np.diff(arrivals[order])[:-1] > 60.0)
                        & (np.diff(arrivals[order])[1:] > 60.0)]
    assert len(alone) > 5
    for k in alone:
        before, at_start, later = clouds.loss(arrivals[k] + np.array([-1e-6, 1e-6, 8.0]))
        assert before == pytest.approx(0.0, abs=1e-4)
        assert at_start == pytest.approx(peaks[k], rel=1e-4, abs=1e-4)
        assert later == pytest.approx(peaks[k] * math.exp(-2.0), rel=1e-4, abs=1e-4)


def test_depends_on_seed_and_time_only():
    clouds = BubbleClouds(5, 10.0, 6.0, 10.0)
    times = np.linspace(0.0, 300.0, 301)
    together = clouds.loss(times)
    assert np.array([clouds.loss(time) for time in times]) == pytest.approx(together, abs=1e-5)
    assert np.array_equal(together, BubbleClouds(5, 10.0, 6.0, 10.0).loss(times))
    assert not np.array_equal(together, BubbleClouds(6, 10.0, 6.0, 10.0).loss(times))
    assert np.all(BubbleClouds(5, 0.0, 6.0, 10.0).loss(times) == 0.0)


def test_wrong_values():
    for values in ((-1.0, 1.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, -1.0)):
        with pytest.raises(ValueError):
            BubbleClouds(1, *values)


def test_whitecaps():
    # They cover the share of the time that whitecaps cover of the sea.
    clouds = [whitecap_clouds(wind, period, 1.5) for wind, period in
              ((3.8, 2.5), (5.2, 3.5), (8.7, 4.5))]
    share = [c['rate'] / 60.0 * c['duration'] for c in clouds]
    assert share == pytest.approx([3.64e-4, 1.061e-3, 6.139e-3], rel=0.01)
    # A vessel at rest stays in a cloud as long as it lives, a fast one leaves it.
    assert whitecap_clouds(8.7, 4.5, 0.0)['duration'] == pytest.approx(9.0)
    assert whitecap_clouds(8.7, 4.5, 3.0)['duration'] < 1.1


def target(distance=10.0, size=0.001):
    """A small plate in front of the sonar, 10 m deep, as hits of 2 x 2 rays, and the pose."""
    side = 0.5 * size * np.array([-1.0, 1.0])
    y, z = np.meshgrid(side, 1e-4 * np.array([-1.0, 1.0]))
    points = np.stack([np.full((2, 2), distance), y, z], axis=-1)
    rotation = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]).T
    return points, (rotation, np.array([0.0, 0.0, -10.0]))


class ConstantLoss:
    """Replaces BubbleClouds to test one loss after the other."""

    def __init__(self, decibel):
        self.decibel = decibel

    def loss(self, time):
        return self.decibel


def test_echoes_become_weaker_but_the_noise_does_not():
    materials = MaterialMap('none', map_path='does not exist')
    points, pose = target()
    text = json.dumps({'rate': 30.0, 'duration': 5.0, 'attenuation': 10.0})
    for noise, echo in ((-400.0, True), (-150.0, False)):
        changes = {**QUIET, 'noise_db': noise, 'backscatter_mu_db': 0.0 if echo else -300.0}
        usual, weaker = (SonarModel(materials, **changes, bubbles=b) for b in ('', text))
        for stamp in (10.0, 20.0, 30.0):
            one, other = (np.abs(m.ping(points, pose, pose, stamp)[0]).max()
                          for m in (usual, weaker))
            expected = 10.0 ** (-weaker.bubbles.loss(stamp) / 20.0) if echo else 1.0
            assert weaker.bubbles.loss(stamp) > 0.5
            assert other / one == pytest.approx(expected, rel=1e-4)


def detections(model, decibel, pings=1500):
    """Echoes of the target with a loss [dB]: sine of the angle and power over the noise, at
    most one per ping."""
    model.bubbles = ConstantLoss(decibel)
    points, pose = target()
    found = np.concatenate([model.ping(points, pose, pose, 0.05 * k)[1] for k in range(pings)])
    distance = 0.5 * model.sound_speed * found['time']
    found = found[np.abs(distance - points[0, 0, 0]) < 0.015]
    return np.sin(found['angle']), 10.0 ** (found['power'] / 10.0)


def test_points_get_lost():
    # The power of an echo has an exponential distribution (speckle). The share that a loss
    # pushes below the threshold of 10 dB follows from its mean.
    model = SonarModel(MaterialMap('none', map_path='does not exist'), **QUIET)
    model.settings['backscatter_mu_db'] = 10.0
    mean = np.mean(detections(model, 0.0)[1])
    model.settings['backscatter_mu_db'] = -5.0              # hits the threshold sometimes
    shares = []
    for decibel in (0.0, 6.0, 12.0):
        shares.append(len(detections(model, decibel)[1]) / 1500)
        expected = math.exp(-10.0 / (mean * 10.0 ** (-(15.0 + decibel) / 10.0) + 1.0))
        assert shares[-1] == pytest.approx(expected, abs=0.04)
    assert shares[0] > 0.8 and shares[2] < 0.3


def test_angles_become_noisier():
    # Cramer-Rao bound for the direction of one echo of the power P (over the noise, all N
    # receivers together): variance of the phase from receiver to receiver 6 / (P (N^2 - 1))
    model = SonarModel(MaterialMap('none', map_path='does not exist'), **QUIET,
                       backscatter_mu_db=30.0)
    step = 2.0 * math.pi * model.settings['frequency'] / model.true_speed * 0.00166
    errors = []
    for decibel in (0.0, 10.0, 20.0):
        sine, power = detections(model, decibel)
        expected = np.sqrt(np.mean(6.0 / (power * (16 ** 2 - 1)))) / step
        errors.append(np.sqrt(np.mean(sine ** 2)))
        assert 0.95 * expected < errors[-1] < 1.25 * expected
    assert errors[2] > 5.0 * errors[0]
