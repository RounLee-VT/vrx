"""Ripples and megaripples that move over the seabed, during a survey and between surveys.

A pattern of crests with a steep lee side, which faces the direction of the motion, is added
to the heights of a world. It moves with a constant speed and keeps its shape:

  z(x, y, t) = z of the world + cover(x, y) * height / 2 * shape(phase)
  phase      = (u - shift - speed * t) / wavelength + waviness of the crests,

where u is the distance in the direction of the motion. The shape goes from 1 at a crest to
-1 at a trough and back, along two halves of a cosine of different length.

Sizes measured in the surf zone (megaripples): height 0.1 to 0.5 m and wavelength 1 to 5 m
(Gallagher et al. 1998, Nature 394, 165-168); height 0.05 to 0.5 m, 0.12 to 0.13 times the
wavelength, lee sides at the angle of repose, 0.1 to 0.4 m/h towards the shore (Ngusaru 2000,
thesis, Memorial University of Newfoundland). Ripples of waves: height 0.17 times the wavelength
(Wiberg and Harris 1994, J. Geophys. Res. 99, 775-789), wavelength 3/4 of the diameter of the
orbits of the water at the seabed, up to 0.8 m per day towards the shore (Traykovski et al. 1999,
J. Geophys. Res. 104, 1505-1524). The defaults are megaripples.
"""

from __future__ import annotations

from collections.abc import Callable
import math

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from vrx_gz.roots import find_root

STEEPEST = math.tan(math.radians(35.0))     # slope that sand can have (assumed)
WAVES = 8                       # number of sine waves that make the crests irregular
LEVELS = 17                     # heights at which a ray is compared with the relief
STEPS = 5                       # steps of the search for the point where a ray meets it


class Bedforms:
    """Height of the relief as a function of position and time."""

    def __init__(self, height: float = 0.2, wavelength: float = 1.6, direction_deg: float = 0.0,
                 speed: float = 0.25 / 3600.0, shift: float = 0.0, lee: float = 0.3,
                 irregular: float = 0.1, seed: int = 1, cover: Callable | None = None):
        """
        height          from trough to crest [m]
        wavelength      from crest to crest [m]
        direction_deg   to which the crests move, 0 = to the east, 90 = to the north [deg]
        speed           of the crests [m/s]
        shift           how far they have moved before the time zero of this survey [m]. For a
                        later survey: speed * time between the surveys, or a random number
        lee             share of the wavelength between a crest and the trough in front of it,
                        0.5: symmetrical
        irregular       standard deviation of the place of a crest, in wavelengths (0 to 0.2)
        seed            of the irregular crests, the same for all surveys of a site
        cover           function of x and y [m] that gives the share of the height at a place,
                        0 to 1 (see sand_cover). None: 1 everywhere
        """
        steepest = 0.5 * math.pi * height / (lee * wavelength)
        if not 0.0 < lee <= 0.5 or not 0.0 <= irregular <= 0.2 or steepest > STEEPEST:
            raise ValueError(f'lee sides with a slope of {steepest:.2f} are steeper than sand can '
                             'be, or lee or irregular is out of range')
        self.height, self.wavelength, self.lee = height, wavelength, lee
        self.speed, self.shift, self.cover = speed, shift, cover
        angle = math.radians(direction_deg)
        self.direction = np.array([math.cos(angle), math.sin(angle)])
        # Crests wander along waves that are 5 to 10 times as long as the bedforms.
        rng = np.random.default_rng([*b'bedforms', seed])
        length, angle, self.phases = rng.uniform([[5.0], [0.0], [0.0]],
                                                 [[10.0], [2.0 * math.pi], [2.0 * math.pi]],
                                                 (3, WAVES))
        self.vectors = (2.0 * math.pi / (length * wavelength)
                        * np.stack([np.cos(angle), np.sin(angle)]))         # (2, WAVES) [1/m]
        self.wander = irregular * math.sqrt(2.0 / WAVES)

    def relief(self, x: np.ndarray, y: np.ndarray, time) -> np.ndarray:
        """Height above the surface of the world [m] at positions [m] and times [s]."""
        moved = self.shift + self.speed * time
        x, y = x - self.direction[0] * moved, y - self.direction[1] * moved
        phase = (x * self.direction[0] + y * self.direction[1]) / self.wavelength
        if self.wander > 0.0:
            for kx, ky, start in zip(*self.vectors, self.phases):
                phase = phase + self.wander * np.cos(kx * x + ky * y + start)
        phase = phase - np.floor(phase)                 # 0 at a crest, `lee` at the trough
        half = np.where(phase < self.lee, phase / self.lee,
                        1.0 + (phase - self.lee) / (1.0 - self.lee))
        relief = 0.5 * self.height * np.cos(math.pi * half)
        if self.cover is None:
            return relief
        return relief * self.cover(x + self.direction[0] * moved, y + self.direction[1] * moved)


def sand_cover(materials, names: tuple = ('sand_seabed',), edge: float = 2.0) -> Callable:
    """Cover of Bedforms that is 1 on sand and falls to 0 at other materials.

    materials   MaterialMap of the type dem
    names       materials with bedforms, see config/coastal_materials.yaml
    edge        width of the strip in which the height grows from 0 to its full size [m]
    """
    raster = materials.surface
    sand = np.isin(raster.cls, [materials.table.id(name) for name in names])
    share = np.clip(distance_transform_edt(sand) * raster.dx / edge, 0.0, 1.0)
    share = share.astype(np.float32)

    def cover(x, y):
        place = [(raster.y_north - y) / raster.dx, (x - raster.x_west) / raster.dx]
        return map_coordinates(share, np.broadcast_arrays(*place), order=1)

    return cover


class SeabedWithBedforms:
    """Surface of a world with bedforms at one moment. It is used like a WorldSurface."""

    def __init__(self, surface, bedforms: Bedforms, time):
        """time [s]. For height() it can also be an array with one time per position."""
        self.surface, self.bedforms, self.time = surface, bedforms, time

    def height(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """True height at horizontal positions [m]."""
        return self.surface.height(x, y) + self.bedforms.relief(x, y, self.time)

    def cast(self, origins: np.ndarray, directions: np.ndarray, threads: int = 0) -> np.ndarray:
        """Distance to the first hit of each ray, inf without one.

        origins, directions   (..., 3); directions are unit vectors

        A ray that is lowered by h meets the surface of the world where the ray itself is h
        above it. Rays that are lowered less and less, from the height of the crests to that
        of the troughs, show where the ray gets below the relief. find_root gives the place.
        Behind an edge of the world, where the distance jumps between two levels, the result
        can be some centimetres off. A ray that is almost parallel to the ground can go through
        a crest between two levels, see worlds/coastal/README.md.
        """
        origins, directions = np.broadcast_arrays(origins, directions)
        shape = origins.shape[:-1]
        origins, directions = origins.reshape(-1, 3), directions.reshape(-1, 3)

        def compare(rays, level):
            """Distance at which rays are `level` above the world, and there above the relief."""
            lowered = origins[rays] - np.multiply.outer(level, [0.0, 0.0, 1.0])
            distance = self.surface.cast(lowered, directions[rays], threads)
            known = np.where(np.isfinite(distance), distance, 0.0)
            x, y = (origins[rays, i] + known * directions[rays, i] for i in (0, 1))
            above = level - self.bedforms.relief(x, y, self.time)
            return distance, np.where(np.isfinite(distance), above, np.inf)

        top = 0.5 * self.bedforms.height
        levels, spacing = np.linspace(top, -top, LEVELS, retstep=True)
        low, at_low, at_high = np.full((3, len(origins)), np.nan)
        rays, before = np.arange(len(origins)), np.ones(len(origins))
        for level in levels:
            distance, above = compare(rays, level)
            below = above <= 0.0
            now = rays[below]
            low[now], at_low[now], at_high[now] = level, above[below], before[below]
            further = ~below & np.isfinite(distance)            # rays above the world are done
            rays, before = rays[further], above[further]
        rays = np.flatnonzero(np.isfinite(low))
        level = find_root(lambda h: compare(rays, h)[1], low[rays], low[rays] - spacing,
                          at_low[rays], at_high[rays], STEPS)
        result = np.full(len(origins), np.inf)
        result[rays] = compare(rays, level)[0]
        return result.reshape(shape)
