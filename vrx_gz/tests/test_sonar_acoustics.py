"""Tests of the signal-level sonar simulation against theory."""

import math

import numpy as np
import pytest

from vrx_gz import sonar_acoustics as acoustics

C, F = 1500.0, 451e3
SETTINGS = dict(
    frequency=F, sound_speed=C, assumed_sound_speed=C, absorption=0.12, noise=-300.0,
    element_spacing=C / F / 2, range_min=1.0, range_max=31.0, pulse_steps=1.5,
    tx_edge_loss=10.0, tx_half_angle=math.radians(45.0), along_track_beam=math.radians(0.8),
    surface_reflection=0.0, bottom_reflection=0.0, surface_slope=0.0, bottom_slope=0.0,
    density=20.0, threshold=12.0, max_angle=math.radians(59.0),
    channels=16, range_steps=1000, threads=2)
STEP = 0.03


def sonar(**changes):
    return acoustics.SonarAcoustics(**{**SETTINGS, **changes})


def up_vector(tilt_deg):
    """Zenith in the sensor frame for a boresight turned from the nadir."""
    tilt = math.radians(tilt_deg)
    return np.array([-math.cos(tilt), math.sin(tilt), 0.0])


def target(distance, angle_deg, size=0.02):
    """A small plate that faces the sonar: points and strength of 2 x 2 rays."""
    angle = math.radians(angle_deg)
    centre = distance * np.array([math.cos(angle), math.sin(angle), 0.0])
    side = size / 2 * np.array([-math.sin(angle), math.cos(angle), 0.0])
    track = np.array([0.0, 0.0, 1e-4])
    points = np.array([[centre - side - track, centre + side - track],
                       [centre - side + track, centre + side + track]])
    return points, np.full((2, 2), 1e3)


def seafloor(depth, tilt_deg=45.0, mu_db=-27.0):
    """Fan of rays over a flat seafloor: points, strength, zenith."""
    fan = np.radians(np.arange(-75.0, 75.05, 0.1))
    track = np.radians(np.linspace(-0.8, 0.8, 5))[:, None]
    rays = np.stack([np.cos(track) * np.cos(fan), np.cos(track) * np.sin(fan),
                     np.sin(track) * np.ones_like(fan)], -1)
    up = up_vector(tilt_deg)
    down = -(rays @ up)
    hit = down > 0.02
    distance = np.where(hit, depth / np.where(hit, down, 1.0), 0.0)
    return rays * distance[..., None], np.where(hit, 10 ** (mu_db / 20), 0.0), up


def strongest(found):
    return found[np.argmax(found['power'])]


NO_FLOOR = (up_vector(45.0), 0.0)


@pytest.mark.parametrize('angle', [-55.0, -30.0, 0.0, 20.0, 55.0])
def test_point_target(angle):
    points, strength = target(12.34, angle)
    # Boresight to the horizon, far below the surface
    _, found = sonar().ping(points, strength, up_vector(90.0), 100.0, NO_FLOOR, 1)
    echo = strongest(found)
    assert echo['time'] * C / 2 == pytest.approx(12.34, abs=STEP)
    assert math.degrees(echo['angle']) == pytest.approx(angle, abs=0.1)
    assert echo['path'] == acoustics.DIRECT and echo['ray'] == 0


def test_one_angle_per_range_step():
    # Two targets at the same range. Their strength is random: in every ping the
    # stronger one hides the other, half of the time the left one.
    (left, strength), (right, _) = target(10.0, -15.0), target(10.0, 15.0)
    points = np.concatenate([left, np.zeros((2, 1, 3)), right], 1)
    both = np.concatenate([strength, np.zeros((2, 1)), strength], 1)     # no hit between them
    model = sonar()
    angles = []
    for seed in range(200):
        _, found = model.ping(points, both, up_vector(90.0), 100.0, NO_FLOOR, seed)
        steps = np.round((found['time'] * C / 2 - 1.0) / STEP - 0.5)
        assert len(np.unique(steps)) == len(steps)
        angles += np.degrees(found['angle'][steps == 300]).tolist()
    assert len(angles) == 200
    # The side lobes of the other target move the peak.
    assert np.mean(np.abs(np.abs(angles) - 15.0) < 1.5) > 0.95
    assert np.mean(np.array(angles) < 0.0) == pytest.approx(0.5, abs=0.12)


def test_sector():
    # The seafloor under a sonar that looks straight down fills more than its sector.
    points, strength, up = seafloor(3.0, tilt_deg=0.0)
    model = sonar(noise=-165.0)
    angles = np.concatenate([model.ping(points, strength, up, 1.0, NO_FLOOR, seed)[1]['angle']
                             for seed in range(20)])
    assert 58.0 < np.degrees(np.abs(angles)).max() <= 59.0


def test_speckle():
    points, strength, up = seafloor(6.0)
    model = sonar()
    power = np.stack([np.abs(model.ping(points, strength, up, 1.0, NO_FLOOR, seed)[0][:, 250:400])
                      ** 2 for seed in range(200)])
    power /= power.mean((0, 1))
    # Exponential distribution: the standard deviation equals the mean.
    assert power.std() == pytest.approx(1.0, abs=0.04)
    assert np.mean(power > 2.0) == pytest.approx(math.exp(-2.0), abs=0.01)


def test_level_of_a_flat_seafloor():
    # Sonar equation: SL - 2 TL + BS + area, for the ground covered by a pulse.
    # The average over a range step shortens the pulse by a third of a step.
    points, strength, up = seafloor(6.0)
    model = sonar()
    power = np.mean([np.abs(model.ping(points, strength, up, 1.0, NO_FLOOR, seed)[0]) ** 2
                     for seed in range(200)], (0, 1))
    for distance in (8.0, 12.0, 20.0):
        cosine = 6.0 / distance
        fan = math.degrees(math.acos(cosine)) - 45.0
        ground = (1.5 - 1 / 3) * STEP / math.sqrt(1.0 - cosine ** 2)
        beam = math.radians(0.8) * math.sqrt(math.pi / (4 * math.log(2)))
        expected = (-40 * math.log10(distance) - 2 * 0.12 * distance - 27.0
                    + 20 * math.log10(cosine) - 10.0 * (fan / 45.0) ** 2
                    + 20 * math.log10(np.sinc(0.5 * math.sin(math.radians(fan))))
                    + 10 * math.log10(ground * beam * distance))
        step = int((distance - 1.0) / STEP)
        level = 10 * math.log10(power[step - 5:step + 6].mean())
        assert level == pytest.approx(expected, abs=0.3)


def test_noise():
    points, strength = target(12.0, 0.0)
    signal, _ = sonar(noise=-150.0).ping(
        points, 0 * strength, up_vector(90.0), 100.0, NO_FLOOR, 1)
    level = 10 * math.log10(np.mean(np.abs(signal) ** 2))
    assert level == pytest.approx(-150.0 + 10 * math.log10(C / 2 / STEP), abs=0.1)


@pytest.mark.parametrize('surface, bottom, path', [
    (0.9, 0.0, acoustics.OVER_SURFACE), (0.9, 0.9, acoustics.OVER_BOTH)])
def test_multipath_of_the_seafloor(surface, bottom, path):
    # Range and angle of the echoes follow from the mirror images: the vertical
    # distance is unfolded and the horizontal one stays. The boresight is close to
    # the horizon, so that echoes from above are in the sector.
    depth, height, tilt = 5.0, 1.0, 70.0
    points, strength, up = seafloor(depth, tilt)
    model = sonar(surface_reflection=surface, bottom_reflection=bottom)
    found = np.concatenate([
        model.ping(points, strength, up, height, (up, depth), seed)[1] for seed in range(60)])
    found = found[found['path'] == path]        # where it is the strongest echo
    assert len(found) > 100
    y = np.linspace(0.0, 40.0, 1000)
    ways = {0: -depth, 1: depth + 2 * height}
    if path == acoustics.OVER_BOTH:
        ways[3] = -(3 * depth + 2 * height)
    curves = []
    for i, out in ways.items():
        for j, back in ways.items():
            if i | j == path:
                distance = (np.hypot(y, out) + np.hypot(y, back)) / 2
                direction = np.stack([y, np.full_like(y, back)], -1) / np.hypot(y, back)[:, None]
                curves.append(distance[:, None] * direction)
    curves = np.concatenate(curves)
    distance = found['time'] * C / 2
    angle = found['angle'] - math.radians(90.0 - tilt)
    seen = np.stack([distance * np.cos(angle), distance * np.sin(angle)], -1)
    error = np.linalg.norm(seen[:, None] - curves[None], axis=-1).min(1) / distance
    assert np.median(error) < 0.02
    assert np.mean(error < 0.06) > 0.9


def test_waves_tilt_the_mirror():
    # Waves that are a tilted plane give the echoes of a sonar under flat water that is
    # tilted. Nothing of the seafloor is close to the surface.
    points, strength, up = seafloor(5.0, 70.0)
    keep = points @ up < -4.0
    strength = strength * keep
    height, slope = 1.0, 0.1
    distance = np.arange(-60.0, 60.0, 0.5)
    waves = (np.stack([slope * distance, np.full(240, slope), np.zeros(240)], 1), -60.0, 0.5)
    across, along = acoustics.fan_directions(up)
    tilted = (up - slope * across) / math.hypot(1.0, slope)
    model = sonar(surface_reflection=0.9, bottom_reflection=0.5)
    signal, _ = model.ping(points, strength, up, height, (up, 5.0), 1, waves=waves)
    same, _ = model.ping(points, strength, tilted, height / math.hypot(1.0, slope), (up, 5.0), 1)
    flat, _ = model.ping(points, strength, up, height, (up, 5.0), 1)
    level = np.abs(same).max()
    assert np.abs(signal - same).max() < 0.01 * level
    assert np.abs(signal - flat).max() > 0.1 * level
    # The directions are horizontal, and the first one is in the fan (x and y)
    assert across @ up == pytest.approx(0.0, abs=1e-12) and across[2] == 0.0
    assert along == pytest.approx([0.0, 0.0, 1.0]) or along == pytest.approx([0.0, 0.0, -1.0])


def test_echoes_over_the_surface_do_not_depend_on_the_lean():
    # A fan that leans over the bow: over a flat mirror the beam would miss the seafloor
    # that it sees directly. Rough water spreads the sound much wider than the beam.
    def level(lean_deg):
        lean = math.radians(lean_deg)
        turn = np.array([[math.cos(lean), 0.0, math.sin(lean)], [0.0, 1.0, 0.0],
                         [-math.sin(lean), 0.0, math.cos(lean)]])
        points, strength, up = seafloor(3.0, 0.0)
        rays = points / np.maximum(np.linalg.norm(points, axis=-1), 1e-9)[..., None]
        up = turn @ up
        down = -(rays @ up)
        points = np.where((down > 0.02)[..., None], rays * (3.0 / np.maximum(down, 0.02))[..., None],
                          0.0)
        strength = np.where(down > 0.02, strength.max(), 0.0)
        power = [np.mean([np.abs(sonar(surface_reflection=part, surface_slope=0.1).ping(
            points, strength, up, 0.7, NO_FLOOR, seed)[0][:, 150:500]) ** 2
                          for seed in range(40)]) for part in (0.0, 1.0)]
        return power[1] / power[0] - 1.0
    assert level(2.0) == pytest.approx(level(0.0), rel=0.25)


def test_wrong_sound_speed():
    points, strength = target(12.0, 30.0)
    _, found = sonar(assumed_sound_speed=1530.0).ping(
        points, strength, up_vector(90.0), 100.0, NO_FLOOR, 1)
    echo = strongest(found)
    assert echo['time'] == pytest.approx(24.0 / C, abs=STEP / C)
    # sin(angle) / sound speed does not change (vendor documentation).
    assert math.sin(echo['angle']) == pytest.approx(math.sin(math.radians(30.0)) * 1.02, abs=2e-3)


def test_motion_during_the_window():
    # The sonar turns by 2 deg within the window of 41.3 ms; the echo from
    # 20 m arrives after 26.7 ms.
    turn = math.radians(2.0)
    rotation = np.array([[math.cos(turn), -math.sin(turn), 0.0],
                         [math.sin(turn), math.cos(turn), 0.0], [0.0, 0.0, 1.0]])
    points, strength = target(20.0, 10.0)
    _, found = sonar().ping(points, strength, up_vector(90.0), 100.0, NO_FLOOR, 1,
                            rotation=rotation, translation=[0.0, 0.0, 0.0])
    angle = math.degrees(strongest(found)['angle'])
    assert angle == pytest.approx(10.0 + 2.0 * 20.0 / 31.0, abs=0.1)


def test_no_echo_from_above_the_water():
    # A wall, of which only the part under water may be seen
    height = np.linspace(-3.0, 3.0, 601)
    points = np.stack([np.full((3, 601), 10.0), np.tile(height, (3, 1)),
                       np.repeat([[-0.1], [0.0], [0.1]], 601, 1)], -1)
    model = sonar()
    found = np.concatenate([model.ping(points, np.full((3, 601), 0.1), up_vector(90.0), 0.8,
                                       NO_FLOOR, seed)[1] for seed in range(20)])
    top = 10.0 * np.tan(found['angle'])
    # Interference shifts some angles by a part of the beam width of 6.4 deg.
    assert np.mean(found['path'] == acoustics.DIRECT) > 0.98
    assert np.percentile(top, 99) < 0.8 + 0.3


def test_result_depends_on_seed_only():
    points, strength, up = seafloor(6.0)
    changes = dict(noise=-154.0, surface_reflection=0.5, bottom_reflection=0.1,
                   surface_slope=0.1, bottom_slope=0.1)
    one = sonar(threads=1, **changes).ping(points, strength, up, 1.0, (up, 6.0), 3)
    three = sonar(threads=3, **changes).ping(points, strength, up, 1.0, (up, 6.0), 3)
    other = sonar(threads=1, **changes).ping(points, strength, up, 1.0, (up, 6.0), 4)
    assert np.array_equal(one[0], three[0]) and np.array_equal(one[1], three[1])
    assert not np.array_equal(one[0], other[0])


def test_seafloor_fit():
    points, strength, up = seafloor(4.0, tilt_deg=40.0)
    normal, distance = acoustics.fit_seafloor(points, strength > 0, up)
    assert distance == pytest.approx(4.0, abs=0.01)
    assert normal @ up == pytest.approx(1.0, abs=1e-4)
