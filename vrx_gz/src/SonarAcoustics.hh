/*
 * Copyright (C) 2026 Virginia Tech
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
*/
#ifndef VRX_SONARACOUSTICS_HH_
#define VRX_SONARACOUSTICS_HH_

#include <cstdint>

/// \file
/// Signal-level simulation of a sonar that transmits one fan-shaped pulse and
/// finds the direction of the echoes with a line array of receivers.
///
/// The surfaces hit by a fan of rays are covered with point scatterers of
/// random strength and phase. Their echoes, which arrive directly and over the
/// water surface and the seafloor, are added up as complex pressure on every
/// channel. Interference between the scatterers of one range step (speckle),
/// the limited resolution of the array, noise and multipath then act on the
/// detected points as they do in a real sonar, without a separate error model.
/// Like the device, the detector gives one angle per range step, that of the
/// strongest echo: echoes from other directions at the same range are lost.
///
/// Sensor frame: x boresight, y along the array (positive angles), z along
/// track. Pressure is relative to the source level at 1 m.
///
/// Plain C interface, used from Python (vrx_gz/sonar_acoustics.py).
extern "C"
{
  /// \brief Properties of the sonar and the water.
  struct SonarSettings
  {
    /// \brief Carrier frequency [Hz].
    double frequency;

    /// \brief Sound speed of the water [m/s].
    double soundSpeed;

    /// \brief Sound speed set in the sonar for ranges and angles [m/s].
    double assumedSoundSpeed;

    /// \brief Absorption [dB/m].
    double absorption;

    /// \brief Noise in a band of 1 Hz [dB re source level at 1 m].
    double noise;

    /// \brief Distance between the receivers [m].
    double elementSpacing;

    /// \brief Start and end of the receive window [m].
    double rangeMin;
    double rangeMax;

    /// \brief Length of the pulse [range steps].
    double pulseSteps;

    /// \brief Loss of the transmit beam at the angle txHalfAngle [dB, rad].
    double txEdgeLoss;
    double txHalfAngle;

    /// \brief Along-track width of the transmit beam at -3 dB [rad].
    double alongTrackBeam;

    /// \brief Reflected part of the pressure at the water surface and the
    /// seafloor. 0 switches the paths off.
    double surfaceReflection;
    double bottomReflection;

    /// \brief Standard deviation of the slope of both in one direction.
    double surfaceSlope;
    double bottomSlope;

    /// \brief Point scatterers per range step.
    double density;

    /// \brief Lowest beam power of a detection [dB over noise].
    double threshold;

    /// \brief Echoes are searched up to this angle from the boresight [rad].
    double maxAngle;

    /// \brief Number of receivers, range steps and threads.
    int64_t channels;
    int64_t rangeSteps;
    int64_t threads;
  };

  /// \brief Position of the sonar in the water.
  struct SonarScene
  {
    /// \brief Unit vector to the zenith and height of the mean water surface
    /// above the sonar [m].
    double up[3];
    double surface;

    /// \brief Mean seafloor, all points with normal * p + offset = 0. The
    /// offset is the distance of the sonar to it [m].
    double bottomNormal[3];
    double bottomOffset;

    /// \brief Motion of the sonar during the receive window. A point p moves
    /// by (rotation * p + translation) in the sensor frame, rows first.
    double rotation[9];
    double translation[3];

    /// \brief Waves on the line that the fan cuts out of the surface, in the
    /// direction across = up x z from waveStart on in steps of waveStep [m].
    /// Every point has three values: elevation over the mean surface [m], slope
    /// in the direction across and slope in the direction up x across. No points:
    /// flat water.
    const float *waves;
    int64_t waveCount;
    double waveStart;
    double waveStep;
  };

  /// \brief The strongest echo of a range step.
  struct SonarPoint
  {
    /// \brief Angle from the boresight [rad].
    float angle;

    /// \brief Two-way travel time [s].
    float time;

    /// \brief Beam power [dB over noise].
    float power;

    /// \brief Index of the ray next to the strongest scatterer in the
    /// direction, -1 if there is none (noise or side lobe).
    int32_t ray;

    /// \brief Its path: 0 direct, 1 over the water surface, 2 over the
    /// seafloor, 3 over both, -1 if there is none.
    int32_t path;
  };

  /// \brief Size of the structs above, to check the caller's copy of them.
  int64_t SonarStructSizes();

  /// \brief Simulate the echoes of one ping.
  /// \param[in] _settings Sonar and water.
  /// \param[in] _scene Position in the water.
  /// \param[in] _points Hits of the rays, _rows (along track) x _cols (along
  /// the fan) x 3, in the sensor frame at the time of transmission [m].
  /// \param[in] _strength Backscattered pressure per square root of the area
  /// at normal incidence, _rows x _cols. 0 for rays without a hit.
  /// \param[in] _seed Seed of the random numbers.
  /// \param[out] _signal Complex pressure, channels x rangeSteps x 2.
  /// \param[out] _points Detections.
  /// \param[in] _maxPoints Size of _detections.
  /// \return Number of detections.
  int64_t SonarPing(const SonarSettings *_settings, const SonarScene *_scene,
                    const float *_points, const float *_strength,
                    int64_t _rows, int64_t _cols, uint64_t _seed,
                    float *_signal, SonarPoint *_detections,
                    int64_t _maxPoints);
}

#endif
