"""The Omniscan 3D 450 SS without ROS: from the hits of a fan of rays to one ping.

omniscan3d_sim uses it for the rays of Gazebo, offline_sensors.py for rays that are
cast after the survey. The echoes are computed in src/SonarAcoustics.cc.
"""

import math

import numpy as np
import yaml

from vrx_gz import sonar_acoustics as acoustics
from vrx_gz import water
from vrx_gz.bubbles import BubbleClouds
from vrx_gz.coastal_materials import MaterialMap
from vrx_gz.refraction import SoundSpeedProfile, visible
from vrx_gz.wave_field import WaveField

WAVE_STEP = 0.25                # distance of the points where waves are computed [m]

# Settings with their defaults. omniscan3d_sim has a parameter for each of them.
SETTINGS = {
    # Water
    'world': '',
    'water_level': 0.0,
    'temperature': 15.0,            # [deg C]
    'salinity': 20.0,               # [psu]
    'wind_speed': 0.0,              # roughness of the water surface [m/s]
    'waves': '',                    # arguments of wave_field.WaveField as YAML, '': flat water
    'sound_speed_profile': '',      # pairs (depth [m], speed [m/s]) as YAML, '': constant speed
    'bubbles': '',                  # arguments of bubbles.BubbleClouds as YAML, '': none
    # Settings of the device
    'assumed_sound_speed': 0.0,     # [m/s], 0: the true one (of a profile: at the depth 0)
    'range_min': 0.0,               # [m], at least 5 % of range_max
    'range_max': 35.0,              # [m]
    'range_steps': 1000,
    'pulse_steps': 1.5,             # length of the pulse in range steps
    # Device
    'frequency': 451127.0,          # [Hz]
    'channels': 16,
    'element_spacing': 0.00166,     # [m]
    'tx_edge_loss_db': 10.0,        # at +/- 45 deg
    'along_track_beam_deg': 0.8,    # -3 dB, transmitter
    'max_angle_deg': 59.0,          # from the boresight
    'noise_db': -165.0,             # in 1 Hz, re source level at 1 m
    'pwr_high': 16.0,               # [dB over noise]
    'pwr_med': 13.0,
    'pwr_low': 10.0,
    # Simulation
    'surface_reflection': 0.4,      # reflected part of the pressure
    'bottom_reflection': 0.2,
    'bottom_slope': 0.1,            # roughness of the seafloor
    'density': 20.0,                # scatterers per range step
    'backscatter_mu_db': -27.0,     # where no material map exists
    'seed': 1,
    'threads': 4}


class SonarModel:
    """One sonar. Keyword arguments replace the defaults in SETTINGS.

    materials   MaterialMap of the world, None: the one of the setting `world`
    """

    def __init__(self, materials=None, **changes):
        unknown = set(changes) - set(SETTINGS)
        if unknown:
            raise ValueError(f'unknown settings: {sorted(unknown)}')
        self.settings = s = {**SETTINGS, **changes}
        self.true_speed = water.sound_speed(s['temperature'], s['salinity'])
        self.profile = self.bubbles = None
        if s['sound_speed_profile']:
            self.profile = SoundSpeedProfile(yaml.safe_load(s['sound_speed_profile']))
            self.true_speed = float(self.profile.speed(0.0))
        if s['bubbles']:
            self.bubbles = BubbleClouds(s['seed'], **yaml.safe_load(s['bubbles']))
        self.sound_speed = s['assumed_sound_speed'] or self.true_speed
        self.range_min = max(s['range_min'], 0.05 * s['range_max'])
        self.window = 2.0 * s['range_max'] / self.sound_speed
        self.step = (s['range_max'] - self.range_min) / s['range_steps']
        self.absorption = water.absorption(s['frequency'], s['temperature'], s['salinity'])
        slope = water.surface_slope(s['wind_speed'])
        self.waves = None
        if s['waves']:
            self.waves = WaveField(**yaml.safe_load(s['waves']))
            # Only waves that are too short for the wave field remain random
            slope = math.sqrt(max(slope ** 2 - 0.5 * self.waves.mean_square_slope(),
                                  water.surface_slope(0.0) ** 2))
        self.sonar = acoustics.SonarAcoustics(
            frequency=s['frequency'], sound_speed=self.true_speed,
            assumed_sound_speed=self.sound_speed, absorption=self.absorption,
            noise=s['noise_db'], element_spacing=s['element_spacing'], range_min=self.range_min,
            range_max=s['range_max'], pulse_steps=s['pulse_steps'],
            tx_edge_loss=s['tx_edge_loss_db'], tx_half_angle=math.radians(45.0),
            along_track_beam=math.radians(s['along_track_beam_deg']),
            surface_reflection=s['surface_reflection'],
            bottom_reflection=s['bottom_reflection'],
            surface_slope=slope, bottom_slope=s['bottom_slope'], density=s['density'],
            threshold=s['pwr_low'], max_angle=math.radians(s['max_angle_deg']),
            channels=s['channels'], range_steps=s['range_steps'], threads=s['threads'])
        self.materials = MaterialMap(s['world']) if materials is None else materials

    def ping(self, points, start, end, stamp, relief=None):
        """Simulate one ping.

        points      hits of the rays in the sensor frame, (rows, columns, 3) [m],
                    zeros for rays without a hit
        start, end  (R, t) world <- sensor at transmission and at the end of the
                    window (self.window)
        stamp       time of transmission [s]. Seed and stamp fix all random numbers
        relief      (rows, columns), height of the points above the ground that the
                    material map knows [m], None: 0

        Returns the signal of the channels, the detections (sonar_acoustics.DETECTION)
        and the material of every ray.
        """
        s = self.settings
        rows, columns = points.shape[:2]
        rays = points.reshape(-1, 3).astype(np.float64)
        (rotation, position), (rotation_end, position_end) = start, end
        up = rotation[2]                        # world z axis in the sensor frame
        surface = s['water_level'] - position[2]
        hit = rays.any(axis=-1) & (rays @ up < surface)
        material = np.full(len(rays), self.materials.unknown_id, np.uint8)
        backscatter = np.full(len(rays), s['backscatter_mu_db'])
        if self.materials.available:
            places = rays[hit] @ rotation.T + position
            if relief is not None:
                places[:, 2] -= relief.ravel()[hit]
            material[hit] = self.materials.classify(places)[0]
            backscatter = self.materials.table.mu_db[material]
        strength = np.where(hit, 10.0 ** (backscatter / 20.0), 0.0)
        if surface <= 0.0:                      # the sonar is out of the water
            strength[:] = 0.0
        if self.bubbles is not None:
            strength *= 10.0 ** (-self.bubbles.loss(stamp) / 20.0)
        if self.profile is not None and surface > 0.0:
            # From here on the points are where they seem to be, for the speed at the sonar
            self.sonar.settings.sound_speed = self.profile.speed(surface)
            rays[hit] = self.profile.apparent_points(rays[hit], up, surface)
            hit = visible(rays.reshape(rows, columns, 3), hit.reshape(rows, columns), up).ravel()
            rays[~hit] = strength[~hit] = 0.0

        rays = rays.reshape(rows, columns, 3)
        signal, found = self.sonar.ping(
            rays, strength.reshape(rows, columns), up, max(surface, 0.0),
            acoustics.fit_seafloor(rays, hit.reshape(rows, columns), up),
            (s['seed'] << 32) + round(1000 * stamp),
            rotation_end.T @ rotation, rotation_end.T @ (position - position_end),
            self._waves(rotation, position, stamp))
        return signal, found, material

    def _waves(self, rotation, position, time):
        """Waves on the line that the fan cuts out of the surface, for the library."""
        if self.waves is None:
            return None
        directions = np.stack(acoustics.fan_directions(rotation[2])) @ rotation.T
        distance = np.arange(-self.settings['range_max'], self.settings['range_max'], WAVE_STEP)
        elevation, slope = self.waves.surface(
            position[:2] + distance[:, None] * directions[0, :2], time)
        return (np.column_stack([elevation, slope @ directions[:, :2].T]), distance[0], WAVE_STEP)

    def labels(self, found, material):
        """Material under every detection, unknown_id where it is no echo."""
        return np.where(found['ray'] >= 0, material[found['ray']], self.materials.unknown_id)
