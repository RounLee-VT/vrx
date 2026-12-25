"""Tests of moving bedforms: shape, motion, and where beams meet them."""

import math
from pathlib import Path

import numpy as np
import pytest

from vrx_gz.bedforms import Bedforms, SeabedWithBedforms, sand_cover
from vrx_gz.coastal_materials import MaterialMap
from vrx_gz.offline_sensors import fan_rays
from vrx_gz.roots import find_root
from vrx_gz.sonar_model import SonarModel

PACKAGE = Path(__file__).resolve().parents[1]
GROUND_TRUTH = PACKAGE / 'worlds/coastal/ground_truth'          # not in the repository
needs_terrain = pytest.mark.skipif(
    not (GROUND_TRUTH / 'nbs_surf_epoch0_materials.npz').exists(),
    reason='ground truth not generated')


class Plane:
    """Ground z = height + slope * x, used like a WorldSurface."""

    def __init__(self, height, slope=0.0):
        self.level, self.slope = height, slope

    def height(self, x, y):
        return self.level + self.slope * x

    def cast(self, origins, directions, threads=0):
        above = origins[..., 2] - self.height(origins[..., 0], origins[..., 1])
        sinking = self.slope * directions[..., 0] - directions[..., 2]
        with np.errstate(divide='ignore', invalid='ignore'):
            distance = above / sinking
        return np.where((sinking > 1e-9) & (above > 0.0), distance, np.inf)


def test_shape():
    forms = Bedforms(height=0.2, wavelength=1.6, lee=0.3, irregular=0.0)
    x = np.arange(0.0, 16.0, 0.001)
    z = forms.relief(x, 0.0, 0.0)
    assert (z.max(), z.min(), z.mean()) == pytest.approx((0.1, -0.1, 0.0), abs=1e-5)
    crests = x[1:-1][(z[1:-1] > z[:-2]) & (z[1:-1] >= z[2:])]
    assert np.diff(crests) == pytest.approx(1.6, abs=0.002)
    # The steep side is in front of a crest, seen in the direction of the motion.
    slope = np.gradient(z, x)
    assert np.mean(slope < 0.0) == pytest.approx(0.3, abs=0.01)
    assert slope.min() == pytest.approx(-0.5 * math.pi * 0.2 / 0.48, rel=0.01)
    assert slope.max() == pytest.approx(0.5 * math.pi * 0.2 / 1.12, rel=0.01)


def test_pattern_moves_and_keeps_its_shape():
    rng = np.random.default_rng(1)
    x, y = rng.uniform(-50.0, 50.0, (2, 2000))
    forms = Bedforms(speed=1e-3, direction_deg=30.0, irregular=0.1)
    way = 1e-3 * 700.0 * np.array([math.cos(math.radians(30.0)), math.sin(math.radians(30.0))])
    start = forms.relief(x, y, 100.0)
    assert forms.relief(x + way[0], y + way[1], 800.0) == pytest.approx(start, abs=1e-9)
    assert np.abs(forms.relief(x, y, 800.0) - start).max() > 0.1
    # A later survey: the way between the surveys instead of a time
    later = Bedforms(speed=1e-3, direction_deg=30.0, irregular=0.1, shift=0.7)
    assert later.relief(x, y, 100.0) == pytest.approx(forms.relief(x, y, 800.0), abs=1e-9)


def test_crests_are_irregular():
    # Along a line with straight crests the phase is that of a cosine. The standard deviation
    # of the place of the crests is a tenth of the wavelength.
    straight, wavy = Bedforms(irregular=0.0), Bedforms(irregular=0.1)
    y = np.linspace(0.0, 2000.0, 20001)
    assert np.ptp(straight.relief(0.4, y, 0.0)) < 1e-9
    assert np.ptp(wavy.relief(0.4, y, 0.0)) > 0.1
    place = wavy.wander * sum(np.cos(kx * 0.4 + ky * y + start) for kx, ky, start in
                              zip(*wavy.vectors, wavy.phases))
    assert place.std() == pytest.approx(0.1, rel=0.1)


def test_too_steep():
    Bedforms(height=0.2, wavelength=1.6, lee=0.3)
    for changes in ({'height': 0.25}, {'lee': 0.2}, {'lee': 0.6}, {'irregular': 0.5}):
        with pytest.raises(ValueError):
            Bedforms(**{'height': 0.2, 'wavelength': 1.6, 'lee': 0.3, **changes})


def test_find_root():
    # A linear function, a curved one, one that jumps from -0.2 to 1, and one with its zero at
    # the start
    low, high = np.zeros(4), np.ones(4)

    def function(x):
        return np.array([x[0] - 0.3, x[1] ** 3 - 0.2, -0.2 if x[2] < 0.5 else 1.0, x[3]])
    root = find_root(function, low, high, function(low), function(high), 12)
    assert root[[0, 1, 3]] == pytest.approx([0.3, 0.2 ** (1 / 3), 0.0], abs=1e-6)
    assert 0.45 < root[2] < 0.5


@pytest.mark.parametrize('height, wavelength, lee, slope', [
    (0.2, 1.6, 0.3, 0.05), (0.2, 1.6, 0.3, -0.05), (0.03, 0.2, 0.45, 0.0)])
def test_beams_meet_the_first_crest(height, wavelength, lee, slope):
    # Compared with small steps along the rays of a sonar 2.2 m above the ground, down to
    # rays that see only the crests. Ground that falls away from the sonar is the hardest case.
    forms = Bedforms(height, wavelength, lee=lee, direction_deg=20.0, speed=1e-3)
    seabed = SeabedWithBedforms(Plane(-2.7, slope), forms, 500.0)
    angle = np.radians(np.linspace(0.0, 80.0, 400))         # from the nadir
    directions = np.stack([np.sin(angle), 0.1 * np.cos(angle), -np.cos(angle)], axis=1)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    origin = np.array([0.3, 0.2, -0.5])
    distance = seabed.cast(origin, directions)
    assert np.isfinite(distance).all()
    missed = 0
    for ray, found in zip(directions, distance):
        way = np.arange(1.0, found + 0.5, 0.0005)
        x, y, z = origin[:, None] + ray[:, None] * way
        first = way[np.argmax(z < seabed.height(x, y))]
        missed += abs(first - found) > 0.002
    # Rays that touch a crest less than about 2 mm below its top may go on to the next one.
    assert missed <= 2
    x, y, z = (origin + distance[:, None] * directions).T
    assert np.abs(z - seabed.height(x, y)).max() < 1e-3


def test_rays_without_a_hit():
    seabed = SeabedWithBedforms(Plane(-2.0), Bedforms(), 0.0)
    directions = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    distance = seabed.cast(np.zeros(3), directions)
    assert distance[0] == pytest.approx(-seabed.height(np.zeros(1), np.zeros(1))[0], abs=1e-6)
    assert np.isinf(distance[1:]).all()


@needs_terrain
def test_only_sand_has_bedforms():
    materials = MaterialMap('nbs_surf_epoch0', share_dir=str(PACKAGE))
    raster = materials.surface
    row, column = np.mgrid[0:raster.z.shape[0], 0:raster.z.shape[1]]
    x, y = raster.x_west + raster.dx * column, raster.y_north - raster.dx * row
    cover = sand_cover(materials, edge=2.0)(x, y)
    sand = raster.cls == materials.table.id('sand_seabed')
    assert cover.min() == 0.0 and cover.max() == 1.0
    assert np.all(cover[~sand] == 0.0) and np.mean(cover[sand] == 1.0) > 0.8
    # The sand stays where it is, also when the crests have moved by 6 m
    forms = Bedforms(cover=sand_cover(materials), shift=5.0, speed=1e-3)
    relief = forms.relief(x, y, 1000.0)
    assert np.all(relief[~sand] == 0.0) and np.abs(relief[sand]).max() > 0.09


@needs_terrain
def test_crests_stay_sand():
    # The material map takes points above its ground for objects, but not those on bedforms.
    materials = MaterialMap('nbs_surf_epoch0', share_dir=str(PACKAGE))
    raster = materials.surface
    materials = materials.with_heights(np.full(raster.z.shape, -3.0))
    sand = materials.table.id('sand_seabed')
    row, column = np.argwhere(raster.cls == sand)[np.sum(raster.cls == sand) // 2]
    position = np.array([raster.x_west + raster.dx * column, raster.y_north - raster.dx * row,
                         -0.5])
    rotation = np.array([[0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0]])     # looks down
    seabed = SeabedWithBedforms(Plane(-3.0), Bedforms(0.4, 3.2, direction_deg=90.0), 0.0)
    rays = fan_rays()[:, 400:1101]                          # 35 deg to both sides
    points = rays * seabed.cast(position, rays @ rotation.T)[..., None]
    places = points @ rotation.T + position
    relief = seabed.bedforms.relief(places[..., 0], places[..., 1], 0.0)
    pose = rotation, position
    with_relief, without = (SonarModel(materials).ping(points, pose, pose, 0.0, given)[2]
                            for given in (relief, None))
    assert np.mean(with_relief == materials.object_id) == 0.0
    assert np.mean(without == materials.object_id) > 0.1
