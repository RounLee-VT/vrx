"""Tests of the generators of the coastal worlds."""

import os
import sys

import numpy as np
import pytest

pytest.importorskip('PIL')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', 'worlds', 'coastal', 'scripts'))
import gen_cliff_coast as cliff  # noqa: E402


def test_stacks_change_only_where_documented():
    """The ground truth of the change lists the loss of the top of one stack only."""
    beds = cliff.stack_beds()
    for k, stack in enumerate(cliff.STACKS):
        walls, tops, rims = [], [], []
        for epoch in cliff.EPOCHS.values():
            parts, info, _ = cliff.stack_geometry(k, stack, epoch, beds[k])
            walls.append(parts[0]['v'])
            tops.append(info['top_z'])
            rims.append(info['mean_radius_profile']['z'][-1])   # lowest part of the rim
        assert k == cliff.SLENDER or tops[0] == tops[1] == tops[2]
        remaining = [wall[wall[:, 2] < min(rims) - 1e-6] for wall in walls]
        assert len(remaining[0]) > 500
        assert all(np.array_equal(part, remaining[0]) for part in remaining)


def test_stacks_are_open_only_below_the_ground():
    """LiDAR rays must not pass between the wall and the top of a broken stack."""
    beds = cliff.stack_beds()
    for epoch in cliff.EPOCHS.values():
        for k, stack in enumerate(cliff.STACKS):
            parts, info, _ = cliff.stack_geometry(k, stack, epoch, beds[k])
            corners = np.round(np.concatenate([part['v'][part['f']] for part in parts]), 3)
            points, index = np.unique(corners.reshape(-1, 3), axis=0, return_inverse=True)
            faces = index.reshape(-1, 3)
            edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]))
            edges, triangles = np.unique(edges, axis=0, return_counts=True)
            single = points[edges[triangles == 1]]      # edges of one triangle only
            np.testing.assert_allclose(single[..., 2], info['base_z'], atol=1e-3)
            assert info['top_z'] == pytest.approx(points[:, 2].max(), abs=1e-3)


def test_volume_between_two_positions_of_a_curved_face():
    """A headland with a radius of 12 m loses a layer of 2 m, two steps of 0.5 m high."""
    angle = np.linspace(np.pi, 0.0, 361)                # from west to east
    walls = [np.array([[[r * np.cos(a), r * np.sin(a), z] for a in angle] for z in (0.0, 0.5)])
             for r in (12.0, 10.0)]
    lost = np.ones((2, 360), bool)
    assert cliff.lost_volume(*walls, lost) == pytest.approx(
        2 * 0.5 * np.pi / 2 * (12**2 - 10**2), rel=1e-3)


def test_ground_inside_the_rock_is_hidden():
    """A straight wall at y = 0 with a notch 2 m deep up to a height of 1 m."""
    columns = np.array([cliff.X0, cliff.X1])
    wall = np.array([[[x, y, z] for x in columns]
                     for z, y in [(-3, 0), (-1, 0), (-0.9, -2), (1, -2), (1.1, 0), (9, 0)]], float)
    y = np.array([1.0, -1.0, -3.0, 1.0, -1.0])
    z = np.array([0.0, 0.0, 0.0, 3.0, 3.0])             # platform, then talus 3 m high
    inside = cliff.inside_rock(np.zeros(5), y, z, wall, [])
    assert inside.tolist() == [False, False, True, False, True]
