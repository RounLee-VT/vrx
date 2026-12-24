"""GNSS positions in the world frame of the simulation.

Gazebo's world is the plane that touches the WGS84 ellipsoid at the origin of
the world file. The usual shortcut, metres per degree at the origin, is off by
about 3 cm at 500 m; these functions are exact.
"""

import numpy as np

A, E2 = 6378137.0, 6.69437999014e-3     # WGS84: semi-major axis [m], eccentricity squared


def to_ecef(lat_deg, lon_deg, alt):
    """Earth-centred, earth-fixed position [m]."""
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    normal = A / np.sqrt(1.0 - E2 * np.sin(lat) ** 2)
    return np.array([(normal + alt) * np.cos(lat) * np.cos(lon),
                     (normal + alt) * np.cos(lat) * np.sin(lon),
                     (normal * (1.0 - E2) + alt) * np.sin(lat)])


def to_world(lat_deg, lon_deg, alt, origin):
    """East, north and up [m] from the origin (latitude, longitude, altitude)."""
    lat, lon = np.radians(origin[0]), np.radians(origin[1])
    axes = np.array([[-np.sin(lon), np.cos(lon), 0.0],
                     [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)],
                     [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]])
    return axes @ (to_ecef(lat_deg, lon_deg, alt) - to_ecef(*origin))
