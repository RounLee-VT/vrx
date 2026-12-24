"""Unit tests for the surface materials of the coastal worlds."""

from pathlib import Path

import numpy as np

from vrx_gz.coastal_materials import MaterialMap

VRX_GZ = Path(__file__).resolve().parents[1]


def test_objects_begin_just_above_the_ground(tmp_path):
    """Boxes of 1 m are the targets of the calibration world."""
    depth = np.tile(5.0 + 0.1 * np.arange(21), (21, 1))         # falls to the east
    np.savez(tmp_path / 'map.npz', kind='dem', outside_class=0, dx=1.0, x_west=0.0,
             y_north=20.0, z=-depth, cls=np.full(depth.shape, 4))
    materials = MaterialMap('', map_path=tmp_path / 'map.npz', share_dir=VRX_GZ)
    heights = np.array([-1.0, 0.0, 0.1, 0.2, 1.0])
    points = np.stack([np.full(5, 7.5), np.full(5, 9.5), -5.75 + heights], axis=1)
    ids, _ = materials.classify(points)
    names = [materials.table.names[i] for i in ids]
    assert names == ['mud', 'mud', 'mud', 'object', 'object']
    # a distant LiDAR point is less accurate
    ids, _ = materials.classify(points, error=np.full(5, 0.3))
    assert [materials.table.names[i] for i in ids][2:] == ['mud', 'mud', 'object']
