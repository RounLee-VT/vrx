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
        walls, tops = [], []
        for epoch in cliff.EPOCHS.values():
            parts, info = cliff.stack_geometry(k, stack, epoch, beds[k])
            walls.append(parts[0]['v'])
            tops.append(info['top_z'])
        assert k == cliff.SLENDER or tops[0] == tops[1] == tops[2]
        remaining = [wall[wall[:, 2] < min(tops) - 1e-6] for wall in walls]
        assert len(remaining[0]) > 500
        assert all(np.array_equal(part, remaining[0]) for part in remaining)
