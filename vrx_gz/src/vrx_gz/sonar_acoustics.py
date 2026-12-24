"""Signal-level sonar simulation, Python side of src/SonarAcoustics.cc.

The C++ library does the heavy work and is called with ctypes: the classes
Settings and Scene below have the memory layout of the C structs with the same
members.
"""

import ctypes

import numpy as np

DETECTION = np.dtype([
    ('angle', 'f4'),    # from the boresight [rad]
    ('time', 'f4'),     # two-way travel time [s]
    ('power', 'f4'),    # of the beam [dB over noise]
    ('ray', 'i4'),      # index of the ray next to the strongest scatterer, -1: none
    ('path', 'i4')])    # one of the values below
DIRECT, OVER_SURFACE, OVER_SEAFLOOR, OVER_BOTH = 0, 1, 2, 3
NO_ECHO = -1            # noise or a side lobe of the array


class Settings(ctypes.Structure):
    """Sonar and water, see SonarSettings in src/SonarAcoustics.hh."""

    _fields_ = [(name, ctypes.c_double) for name in (
        'frequency', 'sound_speed', 'assumed_sound_speed', 'absorption', 'noise',
        'element_spacing', 'range_min', 'range_max', 'pulse_steps',
        'tx_edge_loss', 'tx_half_angle', 'along_track_beam',
        'surface_reflection', 'bottom_reflection', 'surface_slope', 'bottom_slope',
        'density', 'threshold', 'max_angle')] + [
        (name, ctypes.c_int64) for name in ('channels', 'range_steps', 'threads')]


class Scene(ctypes.Structure):
    """Position in the water, see SonarScene in src/SonarAcoustics.hh."""

    _fields_ = [
        ('up', ctypes.c_double * 3), ('surface', ctypes.c_double),
        ('bottom_normal', ctypes.c_double * 3), ('bottom_offset', ctypes.c_double),
        ('rotation', ctypes.c_double * 9), ('translation', ctypes.c_double * 3),
        ('waves', ctypes.c_void_p), ('wave_count', ctypes.c_int64),
        ('wave_start', ctypes.c_double), ('wave_step', ctypes.c_double)]


def fan_directions(up):
    """Horizontal unit vectors in the sensor frame: across the track, in the fan, and
    along the track."""
    across = np.cross(up, [0.0, 0.0, 1.0])
    across /= np.linalg.norm(across)
    return across, np.cross(up, across)


def fit_seafloor(points, valid, up):
    """Mean seafloor under the sonar as (unit normal, distance to the sonar).

    points: hits of the rays in the sensor frame, shape (rows, columns, 3).
    A straight line is fitted to the profile of the middle row within two water
    depths of the nadir. Without hits there, the distance is 0: no seafloor.
    """
    row = points[len(points) // 2][valid[len(points) // 2]]
    height = row @ up
    row, height = row[height < 0.0], height[height < 0.0]
    if len(row) < 10:
        return up, 0.0
    across, _ = fan_directions(up)
    y = row @ across
    # Depth at the nadir, or as close to it as the fan sees
    nearest = np.abs(y) <= np.abs(y).min() + 0.5
    depth = -np.median(height[nearest])
    near = np.abs(y) < np.abs(y).min() + 2.0 * depth
    slope, offset = 0.0, -depth
    for _ in range(3):      # least squares, then without objects on the seafloor
        if np.ptp(y[near]) < 0.5 * depth:
            break
        slope, offset = np.polyfit(y[near], height[near], 1)
        residual = np.abs(height - slope * y - offset)
        near &= residual < max(3.0 * np.median(residual[near]), 0.05)
    normal = up - slope * across
    length = np.linalg.norm(normal)
    return normal / length, max(-offset / length, 0.0)


class SonarAcoustics:
    """One sonar. Keyword arguments are the members of Settings."""

    def __init__(self, library='libSonarAcoustics.so', **settings):
        self.settings = Settings(**settings)
        if set(settings) != {name for name, _ in Settings._fields_}:
            raise ValueError('settings needed: '
                             + ', '.join(name for name, _ in Settings._fields_))
        if not 2 <= self.settings.channels <= 64:
            raise ValueError('the number of channels must be 2 to 64')
        self.library = ctypes.CDLL(library)
        pointer = ctypes.c_void_p
        self.library.SonarStructSizes.restype = ctypes.c_int64
        self.library.SonarPing.restype = ctypes.c_int64
        self.library.SonarPing.argtypes = [
            pointer, pointer, pointer, pointer, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_uint64, pointer, pointer, ctypes.c_int64]
        sizes = (ctypes.sizeof(Settings) * 1000000 + ctypes.sizeof(Scene) * 1000
                 + DETECTION.itemsize)
        if self.library.SonarStructSizes() != sizes:
            raise RuntimeError('sonar_acoustics.py does not match libSonarAcoustics.so')

    def ping(self, points, strength, up, surface, bottom, seed,
             rotation=np.eye(3), translation=np.zeros(3), waves=None):
        """Simulate one ping.

        points       hits of the rays in the sensor frame, (rows, columns, 3) [m]
        strength     backscattered pressure per root of the area, (rows, columns),
                     0 where a ray has no hit
        up, surface  unit vector to the zenith, height of the mean water surface
                     over the sonar [m]
        bottom       (normal, distance) from fit_seafloor
        rotation, translation
                     change of the sonar frame during the receive window: a point
                     p at transmission is at rotation @ p + translation at its end
        waves        None: flat water. Else the waves on the line that the fan cuts
                     out of the surface: (values, start, step). values has a row for
                     every distance start + i * step [m] in the first direction of
                     fan_directions(): elevation [m], slopes in both directions

        Returns the complex signal (channels, range steps) and an array of
        DETECTION, at most one per range step.
        """
        points = np.ascontiguousarray(points, np.float32)
        strength = np.ascontiguousarray(strength, np.float32)
        rows, columns = strength.shape
        if points.shape != (rows, columns, 3):
            raise ValueError('points and strength do not match')
        scene = Scene()
        scene.up[:] = up
        scene.surface = surface
        scene.bottom_normal[:], scene.bottom_offset = bottom
        scene.rotation[:] = (np.asarray(rotation) - np.eye(3)).ravel()
        scene.translation[:] = translation
        if waves is not None:
            values, scene.wave_start, scene.wave_step = waves
            values = np.ascontiguousarray(values, np.float32)
            scene.waves, scene.wave_count = values.ctypes.data, len(values)
        signal = np.zeros((self.settings.channels, self.settings.range_steps), np.complex64)
        found = np.zeros(self.settings.range_steps, DETECTION)
        count = self.library.SonarPing(
            ctypes.byref(self.settings), ctypes.byref(scene), points.ctypes.data,
            strength.ctypes.data, rows, columns, seed, signal.ctypes.data,
            found.ctypes.data, len(found))
        return signal, found[:count]
