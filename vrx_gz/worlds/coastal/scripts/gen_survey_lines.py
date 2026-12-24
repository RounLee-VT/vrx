#!/usr/bin/env python3
"""Generate the survey lines of the coastal worlds (config/*_survey_transects.yaml).

The lines are straight and parallel and the same in every epoch of a world. They
stay near the coast, where the LiDAR sees it, and those across the shore begin
there. Each one is shortened to the part where the water is deep enough in all
epochs for the vessel with its sonar pole, also at low tide. Worlds made with
gen_ocean_view.py --name get lines from north to south over their whole terrain.

Usage:  python3 gen_survey_lines.py     (after the terrain of the worlds)
"""

import json
import os

import numpy as np
from scipy import ndimage

import terrain_lib as tl

VRX_GZ = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
CONFIG = os.path.join(VRX_GZ, 'config')
GT = os.path.join(VRX_GZ, 'worlds', 'coastal', 'ground_truth')

MIN_DEPTH = 1.2     # below the still-water level [m]
CLEARANCE = 4.0     # with this depth on both sides of the line [m]
MARGIN = 8.0        # distance to shallower ground ahead [m]
STEP = 0.5          # [m]


def ocean_view_ends(x):
    """From the waterline to 130 m off it: this coast does not run along an axis."""
    waterline = round(-287 - 0.25 * x)
    return waterline, waterline + 130


# File prefix: worlds, axis along the lines, their ends on it (or a function of
# the position across it), first and last position and spacing across it,
# description
SURVEYS = {
    'claytor': (['claytor_lake_calm'], 'x', (-200, 200), (-120, 120, 30),
                'Survey lines across the basin'),
    'nbs': ([f'nbs_surf_epoch{e}' for e in range(3)], 'y', (12, 130), (-300, 300, 25),
            'Cross-shore survey lines, onshore -> offshore beyond the bar'),
    'cliff': ([f'cliff_coast_epoch{e}' for e in range(3)], 'x', (-200, 200), (60, 110, 25),
              'Survey lines along the cliff'),
    # Every second line begins between two breakwaters, where the LiDAR sees the beach.
    'ocean': (['ocean_view_norfolk'], 'y', ocean_view_ends, (-455, -31, 53),
              'Cross-shore survey lines, onshore -> offshore'),
}


def load_bed(world):
    """Terrain height grid with rock stacks, its x and y origin and spacing."""
    with open(os.path.join(GT, f'{world}.json')) as f:
        meta = json.load(f)
    cliff = 'ground_grid' in meta
    data = np.load(os.path.join(GT, f"{world}{'_ground' if cliff else ''}.npz"))
    z = data['z'].astype(float)
    grid = meta['ground_grid'] if cliff else meta
    x0, y0, dx = grid['x_west_m'], grid['y_north_m'], grid['dx_m']
    if cliff:
        z[~data['mask_valid']] = np.inf     # inside the cliff
        X, Y = np.meshgrid(x0 + dx * np.arange(z.shape[1]), y0 - dx * np.arange(z.shape[0]))
        for stack in meta['stacks']:
            cx, cy = stack['centre_xy']
            radius = max(stack['mean_radius_profile']['r'])
            z[np.hypot(X - cx, Y - cy) < radius + 2.0] = np.inf
    return z, x0, y0, dx


def highest_bed(beds, x, y):
    """Highest ground at the positions x, y over all epochs, inf beside the terrain."""
    out = np.full(np.shape(x), -np.inf)
    for z, x0, y0, dx in beds:
        # order 0: a cell counts in full, and inf does not spread as NaN
        out = np.maximum(out, ndimage.map_coordinates(
            z, [(y0 - y) / dx, (x - x0) / dx], order=0, mode='constant', cval=np.inf))
    return out


def deep_part(beds, axis, ends, across):
    """Longest part of a line with enough water, or None."""
    n = int(abs(ends[1] - ends[0]) / STEP) + 1
    along = np.linspace(ends[0], ends[1], n)
    side = across + np.arange(-CLEARANCE, CLEARANCE + STEP, STEP)
    A, S = np.meshgrid(along, side)
    x, y = (A, S) if axis == 'x' else (S, A)
    deep = highest_bed(beds, x, y).max(axis=0) < -MIN_DEPTH
    parts, count = ndimage.label(deep)
    if count == 0:
        return None
    part = np.flatnonzero(parts == 1 + np.argmax(np.bincount(parts)[1:]))
    first, last = part[0], part[-1]
    margin = int(MARGIN / STEP)
    if first > 0:
        first += margin
    if last < n - 1:
        last -= margin
    return (along[first], along[last]) if last > first else None


def site_survey(world):
    """Entry like those of SURVEYS for a world made with gen_ocean_view.py --name:
    lines every 50 m that stay 25 m away from the edge of the terrain."""
    z, x0, y0, dx = load_bed(world)
    x1, y1 = x0 + dx * (z.shape[1] - 1), y0 - dx * (z.shape[0] - 1)
    return [world], 'y', (y0 - 25, y1 + 25), (x0 + 25, x1 - 25, 50), \
        'Survey lines from north to south'


def main():
    known = [world for survey in SURVEYS.values() for world in survey[0]]
    sites = {w: site_survey(w) for w in tl.generated_worlds(GT) if w not in known}
    for name, survey in {**SURVEYS, **sites}.items():
        worlds, axis, ends, (low, high, spacing), title = survey
        missing = [w for w in worlds if not os.path.exists(os.path.join(GT, f'{w}.json'))]
        if missing:
            print(f'[{name}] skipped, no ground truth for {missing}')
            continue
        beds = [load_bed(w) for w in worlds]
        lines = []
        for i, across in enumerate(np.arange(low, high + 1e-6, spacing)):
            limits = ends(across) if callable(ends) else ends
            part = deep_part(beds, axis, limits, across)
            if part is None:
                print(f'[{name}] line {i} left out: too shallow')
                continue
            start, end = ([p, across] if axis == 'x' else [across, p] for p in part)
            lines.append((i, start, end))
        path = os.path.join(CONFIG, f'{name}_survey_transects.yaml')
        with open(path, 'w') as f:
            f.write(f'# {title} (world ENU, m).\n'
                    '# Generated by worlds/coastal/scripts/gen_survey_lines.py: at least\n'
                    f'# {MIN_DEPTH} m of water within {CLEARANCE:.0f} m of a line in every '
                    f'epoch.\nframe: world_enu\nspacing_m: {float(spacing)}\nlines:\n')
            for i, start, end in lines:
                f.write(f'  - {{id: {i}, start: [{start[0]:.1f}, {start[1]:.1f}], '
                        f'end: [{end[0]:.1f}, {end[1]:.1f}]}}\n')
        length = sum(np.hypot(*np.subtract(e, s)) for _, s, e in lines)
        print(f'[{name}] {len(lines)} lines, {length:.0f} m: {path}')


if __name__ == '__main__':
    main()
