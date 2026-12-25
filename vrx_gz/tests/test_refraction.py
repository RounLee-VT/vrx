"""Tests of bent rays against a numerical integration of the ray equations and theory."""

import json
import math

import numpy as np
import pytest

from vrx_gz.coastal_materials import MaterialMap
from vrx_gz.refraction import SoundSpeedProfile, visible
from vrx_gz.sonar_model import SonarModel

UP = np.array([0.0, 0.0, 1.0])
# Depth [m] and sound speed [m/s]
WARM_SURFACE = [[0.0, 1492.0], [1.0, 1491.0], [2.0, 1485.0], [4.0, 1484.0]]
FRESH_SURFACE = [[0.0, 1470.0], [1.0, 1472.0], [2.0, 1478.0], [4.0, 1479.0]]
ONE_GRADIENT = [[0.0, 1490.0], [5.0, 1485.0]]
ROUNDED_DEPTHS = [[0.1, 1486.0], [1.1, 1484.0]]     # 0.6 + (0.1 - 0.6) is less than 0.1


def integrate(profile, depth, sine, time, steps=4000):
    """Horizontal distance and depth of the ends of rays after some travel times.

    Runge-Kutta method of order 4 for dx/dt = c cos(a), dz/dt = c sin(a) and
    da/dt = -cos(a) dc/dz, where a is the angle below the horizontal.
    """
    def change(state):
        _, z, angle = state
        c = np.interp(z, profile.edges, profile.speeds)
        gradient = profile.gradients[np.searchsorted(profile.edges, z) - 1]
        return np.stack([c * np.cos(angle), c * np.sin(angle), -np.cos(angle) * gradient])
    state = np.stack([np.zeros(len(sine)), np.full(len(sine), depth), np.arcsin(sine)])
    h = time / steps
    for _ in range(steps):
        first = change(state)
        second = change(state + 0.5 * h * first)
        third = change(state + 0.5 * h * second)
        fourth = change(state + h * third)
        state = state + h / 6.0 * (first + 2.0 * second + 2.0 * third + fourth)
    return state[0], state[1]


@pytest.mark.parametrize('nodes', [WARM_SURFACE, FRESH_SURFACE, ONE_GRADIENT, ROUNDED_DEPTHS])
def test_rays_end_at_the_points(nodes):
    # Points on the ground, and points at the depth of the sonar, which rays reach that turn
    rng = np.random.default_rng(1)
    distance = rng.uniform(0.0, 25.0, 600)
    target = np.concatenate([rng.uniform(1.0, 5.0, 400), rng.uniform(0.4, 0.8, 200)])
    profile = SoundSpeedProfile(nodes)
    time, sine = profile.eigenrays(0.6, distance, target)
    assert np.isfinite(time).all()
    x, z = integrate(profile, 0.6, sine, time)
    assert np.hypot(x - distance, z - target).max() < 1e-3
    # Some of these rays leave upwards and end below the sonar or the other way round
    assert np.any(np.sign(sine) != np.sign(target - 0.6))
    # The straight line would end elsewhere.
    straight = (target - 0.6) / np.hypot(distance, target - 0.6)
    x, z = integrate(profile, 0.6, straight, time)
    assert np.hypot(x - distance, z - target).max() > 0.05


def test_constant_speed_gives_straight_lines():
    rng = np.random.default_rng(2)
    points = rng.uniform([-30.0, -30.0, -6.0], [30.0, 30.0, 0.5], (500, 3))
    for nodes in ([[0.0, 1485.0]], [[0.5, 1485.0], [2.0, 1485.0], [3.0, 1485.0]]):
        apparent = SoundSpeedProfile(nodes).apparent_points(points, UP, 0.6)
        assert np.abs(apparent - points).max() < 1e-9


def test_one_gradient_is_an_arc_of_a_circle():
    # Radius c / (g cos) around a point where the speed would be 0
    gradient, speed, depth = 1.0, 1480.0, 0.5       # [1/s], at the sonar [m/s], [m]
    profile = SoundSpeedProfile([[0.0, speed - 0.5 * gradient], [5.0, speed + 4.5 * gradient]])
    distance, target = np.array([3.0, 8.0, 15.0]), np.array([2.5, 2.0, 3.0])
    time, sine = profile.eigenrays(depth, distance, target)
    centre_depth = depth - speed / gradient
    centre = distance / 2 + ((target - centre_depth) ** 2 - (speed / gradient) ** 2) / 2 / distance
    radius = np.hypot(centre, speed / gradient)
    assert sine == pytest.approx(centre / radius, abs=1e-9)
    start, end = np.arcsin(sine), np.arcsin((centre - distance) / radius)
    expected = np.log(np.tan(np.pi / 4 + start / 2) / np.tan(np.pi / 4 + end / 2)) / gradient
    assert time == pytest.approx(expected, rel=1e-9)


def test_flat_ground_seems_curved():
    # Small angles: a gradient g moves the ground by g x^2 / (2 c), down when it is positive
    x = np.array([2.0, 5.0, 10.0, 15.0])
    ground = np.stack([x, 0.0 * x, np.full(4, -2.0)], axis=1)
    for gradient in (-1.0, 0.5, 2.0):
        nodes = [[0.0, 1490.0], [10.0, 1490.0 + 10.0 * gradient]]
        error = SoundSpeedProfile(nodes).apparent_points(ground, UP, 0.5)[:, 2] + 2.0
        assert error == pytest.approx(-gradient * x ** 2 / (2 * 1490.5), rel=0.08, abs=3e-3)


def test_no_echo_from_the_shadow():
    # The speed grows with the depth, rays are bent upwards. The last one that reaches the
    # ground is horizontal there, further points are hidden.
    profile = SoundSpeedProfile([[0.0, 1480.0], [10.0, 1530.0]])
    depth, bottom = 0.5, 2.0
    farthest = math.sqrt(profile.speed(bottom) ** 2 - profile.speed(depth) ** 2) / 5.0
    x = np.linspace(-40.0, 40.0, 4001)
    ground = np.stack([-np.full(4001, bottom - depth), x, np.zeros(4001)], axis=1)
    up = np.array([1.0, 0.0, 0.0])                  # x of the sonar looks up, y to the side
    apparent = profile.apparent_points(ground, up, depth)[None]
    seen = visible(apparent, np.ones((1, 4001), bool), up)[0]
    assert np.abs(x[seen]).max() == pytest.approx(farthest, abs=0.03) and 29.0 < farthest < 31.0
    assert np.all(seen[np.abs(x) < farthest - 0.03])
    assert not visible(apparent, np.zeros((1, 4001), bool), up).any()


def test_points_without_a_direct_ray():
    # In a layer of 0.2 m a ray cannot turn that ends 30 m away.
    profile = SoundSpeedProfile([[1.0, 1485.0], [1.2, 1484.0]])
    time, sine = profile.eigenrays(1.1, np.array([1.0, 30.0]), np.array([1.1, 1.1]))
    assert np.isfinite(time[0]) and np.isfinite(sine[0])
    assert np.isnan(time[1]) and np.isnan(sine[1])


@pytest.mark.parametrize('nodes', [[], [[1.0, 1480.0], [1.0, 1481.0]], [[0.0, -1.0]]])
def test_wrong_profiles(nodes):
    with pytest.raises(ValueError):
        SoundSpeedProfile(nodes)


def flat_ground(depth, tilt_deg=45.0, below=0.5):
    """Hits of the fan on flat ground, and the pose of a sonar `below` the water surface."""
    fan = np.radians(np.linspace(-75.0, 75.0, 1501))
    track = np.radians(np.linspace(-0.8, 0.8, 5))[:, None]
    rays = np.stack([np.cos(track) * np.cos(fan), np.cos(track) * np.sin(fan),
                     np.sin(track) * np.ones_like(fan)], axis=-1)
    tilt = math.radians(tilt_deg)
    rotation = np.array([[0.0, 0.0, -1.0], [-math.sin(tilt), -math.cos(tilt), 0.0],
                         [-math.cos(tilt), math.sin(tilt), 0.0]])
    down = -(rays @ rotation[2])
    distance = np.where(down > 0.02, (depth - below) / np.maximum(down, 0.02), 0.0)
    return rays * distance[..., None], (rotation, np.array([0.0, 0.0, -below]))


def heights(model, points, pose, pings=60):
    """Lateral distance and height of the echoes, as a sonar computes them."""
    found = np.concatenate([model.ping(points, pose, pose, 0.05 * k)[1] for k in range(pings)])
    found = found[(found['power'] > 16.0) & (found['path'] == 0)]
    distance, angle = 0.5 * model.sound_speed * found['time'], found['angle'] + math.radians(45.0)
    return distance * np.sin(angle), -distance * np.cos(angle)


def test_complete_ping():
    # The points of a ping follow the bent rays: flat ground is lifted with the distance.
    materials = MaterialMap('none', map_path='does not exist')
    points, pose = flat_ground(3.0)
    nodes = [[0.0, 1492.0], [1.0, 1491.0], [3.0, 1483.0]]
    settings = {'materials': materials, 'surface_reflection': 0.0, 'bottom_reflection': 0.0}
    model = SonarModel(**settings, sound_speed_profile=json.dumps(nodes))
    straight = SonarModel(**settings, sound_speed_profile='[[0.0, 1492.0]]')
    x, z = heights(model, points, pose)
    x_straight, z_straight = heights(straight, points, pose)
    lateral = np.linspace(0.0, 20.0, 400)
    ground = np.stack([lateral, 0 * lateral, np.full(400, -2.5)], axis=1)
    expected = model.profile.apparent_points(ground, UP, 0.5) * model.sound_speed / 1491.5
    for middle in (4.0, 8.0, 12.0):
        # The pulse is much longer than the effect, therefore compared with the straight rays
        lifted = (np.median(z[np.abs(x - middle) < 1.0])
                  - np.median(z_straight[np.abs(x_straight - middle) < 1.0]))
        assert lifted == pytest.approx(np.interp(middle, expected[:, 0], expected[:, 2]) + 2.5,
                                       abs=0.01)
    assert lifted > 0.1


def test_water_above_the_sonar_does_not_matter():
    # Slow fresh water on top. From the sonar on the speed is constant: the rays are straight,
    # and travel times and phases are those of the speed at the sonar.
    materials = MaterialMap('none', map_path='does not exist')
    points, pose = flat_ground(3.0)
    usual, layered = (SonarModel(materials, assumed_sound_speed=1490.0, sound_speed_profile=nodes)
                      for nodes in ('[[0.0, 1490.0]]', '[[0.0, 1430.0], [0.4, 1490.0]]'))
    one, other = (m.ping(points, pose, pose, 0.05)[1] for m in (usual, layered))
    assert len(one) == len(other) > 100
    assert np.abs(one['time'] - other['time']).max() < 1e-9
    assert np.abs(one['angle'] - other['angle']).max() < 1e-4


def test_constant_profile_changes_nothing():
    materials = MaterialMap('none', map_path='does not exist')
    points, pose = flat_ground(3.0)
    usual = SonarModel(materials)
    model = SonarModel(materials, sound_speed_profile=f'[[0.0, {usual.true_speed}]]')
    assert model.sound_speed == usual.sound_speed
    one, other = (m.ping(points, pose, pose, 0.05)[1] for m in (usual, model))
    assert len(one) == len(other) > 100
    assert np.array_equal(one['time'], other['time'])
    assert np.abs(one['angle'] - other['angle']).max() < 1e-4
