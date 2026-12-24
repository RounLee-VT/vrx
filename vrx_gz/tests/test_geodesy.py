"""GNSS positions in the world frame."""

import numpy as np

from vrx_gz.geodesy import to_ecef, to_world
from vrx_gz.gnss_errors import shift_position

ORIGIN = (36.932, -76.19, 10.0)


def test_axes_and_origin():
    assert np.allclose(to_world(*ORIGIN, ORIGIN), 0.0, atol=1e-9)
    for i in range(3):
        step = np.eye(3)[i]
        moved = shift_position(*ORIGIN, step)
        assert np.allclose(to_world(*moved, ORIGIN), step, atol=1e-6)


def test_radii_of_the_ellipsoid():
    assert np.allclose(to_ecef(0.0, 0.0, 0.0), [6378137.0, 0.0, 0.0])
    assert np.allclose(to_ecef(90.0, 0.0, 0.0), [0.0, 0.0, 6356752.3142], atol=1e-3)
