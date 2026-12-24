"""Which returns a near-IR LiDAR reports, and how strong (no ROS dependency).

Gazebo GPU LiDARs report geometry only: their `intensity` channel is a single
per-visual laser_retro value (0 here). The return strength is synthesised from
the surface material and the incidence angle theta_i:

  intensity = 100 * rho(material) * cos(theta_i) * (1 + noise)
      Calibrated reflectivity as of Ouster and Velodyne, 0-100 for diffuse targets.
  detected  = rho * cos(theta_i) * (ref_range / r)^falloff >= min_reflectivity
      The defaults are those of an Ouster OS1 with 2048 columns at 10 Hz in full
      sunlight: a 10 % target is detected out to 76 m, an 80 % target out to 143 m.
  signal_db = 10 log10(rho * cos(theta_i) / r^2)

rho comes from the world's material map (vrx_gz/coastal_materials.py,
config/coastal_materials.yaml).
"""

import numpy as np


def grid_normals(P, valid, rel_tol=0.1, abs_tol=0.5):
    """Surface normals (sensor frame) on an organised (rows, cols, 3) grid.

    Uses central differences, falling back to one-sided ones; a neighbour is
    rejected when its range differs by more than max(abs_tol, rel_tol * r)
    (depth discontinuity). To give every column of interest both neighbours,
    pass one extra column on each side. Returns (normals, ok)."""
    R = np.linalg.norm(P, axis=-1)
    tol = np.maximum(abs_tol, rel_tol * R)

    def tangent(axis):
        def shift(a, k):
            out = np.roll(a, -k, axis=axis)
            idx = [slice(None)] * a.ndim
            idx[axis] = slice(-k, None) if k > 0 else slice(None, -k)
            out[tuple(idx)] = np.nan if a.dtype.kind == 'f' else False
            return out
        Pf, Pb = shift(P, 1), shift(P, -1)
        okf = valid & shift(valid, 1) & (np.abs(shift(R, 1) - R) <= tol)
        okb = valid & shift(valid, -1) & (np.abs(shift(R, -1) - R) <= tol)
        t = np.where((okf & okb)[..., None], Pf - Pb,
                     np.where(okf[..., None], Pf - P, np.where(okb[..., None], P - Pb, 0.0)))
        return np.nan_to_num(t), okf | okb

    th, okh = tangent(1)
    tv, okv = tangent(0)
    n = np.cross(th, tv)
    nn = np.linalg.norm(n, axis=-1)
    ok = okh & okv & (nn > 1e-9)
    return n / np.maximum(nn, 1e-12)[..., None], ok


def surface_returns(points, normals, has_normal, rot, trans, materials, rng,
                    noise=0.05, ref_range=76.0, falloff=3.27, min_reflectivity=0.10,
                    default_cos=0.7):
    """Return strength of (N, 3) sensor-frame points.

    normals / has_normal: scan-grid normals (grid_normals). Points without one
    use the ground-truth DEM normal, else default_cos. rot, trans: sensor ->
    world. Returns (intensity, signal_db, material ids, detected mask)."""
    r = np.linalg.norm(points, axis=1)
    u = points / r[:, None]
    # The renderer places a point up to 0.11 deg (0.002 rad) off, with the OS1 half of it.
    ids, n_dem = materials.classify(points @ rot.T + trans, 0.1 + 0.002 * r)
    cos_i = np.full(len(points), default_cos)
    has_dem = np.isfinite(n_dem).all(axis=1)
    cos_i[has_dem] = np.abs(np.einsum('ij,ij->i', n_dem[has_dem] @ rot, u[has_dem]))
    cos_i[has_normal] = np.abs(np.einsum('ij,ij->i', normals[has_normal], u[has_normal]))
    strength = materials.table.reflectivity[ids] * np.clip(cos_i, 0.05, 1.0)

    detected = strength * (ref_range / r) ** falloff >= min_reflectivity
    intensity = np.clip(100.0 * strength * (1.0 + rng.normal(0.0, noise, len(r))), 0.0, 255.0)
    return intensity, 10.0 * np.log10(strength / r ** 2), ids, detected
