import unittest
from types import SimpleNamespace

import numpy as np

from vrx_gz.lidar_returns import grid_normals, surface_returns


def scan_plane(normal, distance, rows=16, cols=41):
    """Rays of a small organised scan intersected with the plane n . p = d."""
    az = np.radians(np.linspace(-4, 4, cols))[None, :]
    el = np.radians(np.linspace(-15, 15, rows))[:, None]
    rays = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az),
                     np.sin(el) * np.ones_like(az)], -1)
    normal = np.asarray(normal, float) / np.linalg.norm(normal)
    return rays * (distance / (rays @ normal))[..., None], rays, normal


def materials(reflectivity, normal=np.nan):
    """Stand-in for MaterialMap: one material, optional DEM normal."""
    return SimpleNamespace(
        table=SimpleNamespace(reflectivity=np.array([reflectivity])),
        classify=lambda p, error: (np.zeros(len(p), np.uint8), np.full((len(p), 3), normal)))


def returns(points, reflectivity, normals=None, **kwargs):
    has = np.full(len(points), normals is not None)
    normals = np.zeros_like(points) if normals is None else normals
    dem = kwargs.pop('dem_normal', np.nan)
    rot = kwargs.pop('rot', np.eye(3))
    return surface_returns(points, normals, has, rot, np.zeros(3),
                           materials(reflectivity, dem), np.random.default_rng(1),
                           **{'noise': 0.0, **kwargs})


class LidarReturnTests(unittest.TestCase):
    def test_normals_of_a_tilted_plane(self):
        P, _, normal = scan_plane([1.0, 0.4, -0.3], 20.0)
        everywhere = np.ones(P.shape[:2], bool)
        n, ok = grid_normals(P, everywhere, everywhere)
        self.assertEqual(len(n), everywhere.sum())
        self.assertTrue(ok.all())
        self.assertTrue(np.allclose(np.abs(n @ normal), 1.0, atol=1e-6))

    def test_normals_of_a_part_of_the_points(self):
        P, _, _ = scan_plane([1.0, 0.4, -0.3], 20.0)
        everywhere = np.ones(P.shape[:2], bool)
        wanted = np.random.default_rng(1).random(P.shape[:2]) < 0.2
        n, ok = grid_normals(P, everywhere, everywhere)
        part, ok_part = grid_normals(P, everywhere, wanted)
        self.assertTrue(np.array_equal(part, n[wanted.ravel()]))
        self.assertTrue(np.array_equal(ok_part, ok[wanted.ravel()]))

    def test_normals_do_not_bridge_a_depth_step(self):
        P, _, _ = scan_plane([1.0, 0.0, 0.0], 20.0)
        P[:, 20:] *= 2.0                                # second wall 20 m behind
        everywhere = np.ones(P.shape[:2], bool)
        n, ok = grid_normals(P, everywhere, everywhere)
        self.assertTrue(ok.all())
        self.assertTrue(np.allclose(np.abs(n[..., 0]), 1.0, atol=1e-6))

    def test_intensity_is_reflectivity_times_incidence_cosine(self):
        P, rays, normal = scan_plane([1.0, 0.4, -0.3], 20.0)
        P, rays = P.reshape(-1, 3), rays.reshape(-1, 3)
        intensity, signal_db, _, detected = returns(P, 0.4, np.tile(normal, (len(P), 1)))
        cos_i = rays @ normal
        self.assertTrue(detected.all())
        self.assertTrue(np.allclose(intensity, 100 * 0.4 * cos_i))
        r = np.linalg.norm(P, axis=1)
        self.assertTrue(np.allclose(signal_db, 10 * np.log10(0.4 * cos_i / r**2)))

    def test_detection_limit(self):
        """OS1 with 2048 columns: 0.84 x 90 m for a 10 % and 0.84 x 170 m for an 80 % target."""
        points = np.array([[75.0, 0, 0], [77.0, 0, 0], [142.0, 0, 0], [145.0, 0, 0]])
        facing = np.tile([1.0, 0, 0], (4, 1))
        self.assertEqual(returns(points, 0.10, facing)[3].tolist(), [True, False, False, False])
        self.assertEqual(returns(points, 0.80, facing)[3].tolist(), [True, True, True, False])
        self.assertTrue(returns(points, 0.10, facing, min_reflectivity=0.0)[3].all())

    def test_fallback_to_dem_normal_in_world_frame_then_default(self):
        point = np.array([[10.0, 0, 0]])
        rot = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])   # sensor x = world y
        intensity = returns(point, 0.5, dem_normal=[0.0, 1.0, 0.0], rot=rot)[0]
        self.assertAlmostEqual(intensity[0], 50.0)
        self.assertAlmostEqual(returns(point, 0.5, default_cos=0.7)[0][0], 35.0)


if __name__ == '__main__':
    unittest.main()
