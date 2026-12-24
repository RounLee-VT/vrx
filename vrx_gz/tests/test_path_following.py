"""Survey paths and the path following controller on a simple vessel model."""

import math
import os

from ament_index_python.packages import get_package_share_directory
import numpy as np
import pytest
import yaml

from vrx_gz.path_following import (Leg, PathFollower, PositionFilter, connect, plan_survey,
                                   read_lines)

VESSELS = os.path.join(get_package_share_directory('wamv_gazebo'), 'urdf', 'vessels')
MASS = {'wamv16': (283.0, 700.0), 'blueboat': (26.4, 4.86)}     # mass, yaw inertia


def leg(name, start, end):
    return Leg(name, np.array(start, float), np.array(end, float))


def load(name):
    with open(os.path.join(VESSELS, f'{name}.yaml')) as f:
        return yaml.safe_load(f)


def simulate(vessel, mass, follower, position, heading, current=(0.0, 0.0), moment=0.0,
             limit=2000.0, dt=0.05):
    """Drive a vessel in the plane until the path is finished; returns t, position, leg name."""
    d, arm = vessel['drag'], vessel['thrusters']['left'][1]
    position, current = np.array(position, float), np.array(current)
    velocity, rate, t = current.copy(), 0.0, 0.0
    log = []
    while not follower.finished and t < limit:
        left, right = follower.step(t, position, heading, velocity, rate)
        assert max(abs(left), abs(right)) <= vessel['thrusters']['max_thrust'] + 1e-9
        axes = np.array([[math.cos(heading), math.sin(heading)],
                         [-math.sin(heading), math.cos(heading)]])
        u, v = axes @ (velocity - current)
        force = np.array([left + right - d['xU'] * u - d['xUU'] * u * abs(u),
                          -d['yV'] * v - d['yVV'] * v * abs(v)])
        velocity = velocity + dt * (axes.T @ force) / mass[0]
        rate += dt / mass[1] * (arm * (right - left) + moment - d['nR'] * rate -
                                d['nRR'] * rate * abs(rate))
        position = position + dt * velocity
        heading += dt * rate
        t += dt
        log.append((t, *position, follower.leg_name))
    assert follower.finished
    return log


@pytest.mark.parametrize('name', sorted(MASS))
@pytest.mark.parametrize('current', [(0.0, 0.0), (0.0, 0.3), (-0.25, 0.1), (0.6, -0.3)])
def test_stays_on_the_lines(name, current):
    vessel = load(name)
    lines = [leg('line 0', (0, 0), (100, 0)), leg('line 1', (0, 25), (100, 25))]
    follower = PathFollower(plan_survey(lines, (-10, 5)), 1.0, vessel)
    log = simulate(vessel, MASS[name], follower, (-10, 5), 0.0, current,
                   moment=0.05 * vessel['drag']['nR'])
    for line, y in (('line 0', 0.0), ('line 1', 25.0)):
        track = np.array([(t, x, yy) for t, x, yy, leg_name in log if leg_name == line])
        # The drift is unknown at first and learned on the first 50 m.
        done = np.abs(track[:, 1] - track[0, 1])
        inside = track[(done > 50) & (done < 90)]
        assert np.abs(inside[:, 2] - y).max() < 0.3
        speed = np.ptp(inside[:, 1]) / np.ptp(inside[:, 0])
        assert speed == pytest.approx(1.0, abs=0.05)


def test_survey_goes_back_and_forth():
    lines = [leg('line 3', (0, 100), (0, 0)), leg('line 4', (25, 100), (25, 40)),
             leg('line 5', (50, 100), (50, 10))]
    legs = plan_survey(lines, (0, 120))
    names = [a.name for a in legs]
    assert [n for n in names if n != 'transfer'] == ['line 3', 'line 4', 'line 5']
    for a, b in zip(legs[:-1], legs[1:]):
        assert np.allclose(a.end, b.start)
    second = legs[names.index('line 4')]
    assert np.allclose(second.start, (25, 40)) and np.allclose(second.end, (25, 100))


def test_crossing_at_the_end_of_the_shorter_line():
    """The longer line passes an obstacle in front of which the shorter one ends."""
    points = connect(leg('line 0', (0, 100), (0, 0)), leg('line 1', (25, 40), (25, 100)))
    assert np.allclose(points, [(0, 40), (25, 40), (25, 40)])


def test_read_lines_selects_and_shifts(tmp_path):
    path = tmp_path / 'lines.yaml'
    path.write_text('lines:\n  - {id: 2, start: [0, 0], end: [10, 0]}\n'
                    '  - {id: 7, start: [0, 5], end: [10, 5]}\n')
    legs = read_lines(path, '7,2', offset=1.5)
    assert [a.name for a in legs] == ['line 7', 'line 2']
    assert np.allclose(legs[1].start, (0, 1.5))
    with pytest.raises(ValueError):
        read_lines(path, '3')


def test_position_filter_finds_the_velocity():
    rng = np.random.default_rng(1)
    f = PositionFilter()
    # RTK: 2 mm of white noise, most of the stated error changes slowly
    for t in np.arange(0.0, 60.0, 0.2):
        f.update(t, [1.2 * t, -0.4 * t] + 0.002 * rng.standard_normal(2), 0.017)
    position, velocity = f.predict(61.0)
    assert np.allclose(velocity, [1.2, -0.4], atol=0.05)
    assert np.allclose(position, [73.2, -24.4], atol=0.15)
