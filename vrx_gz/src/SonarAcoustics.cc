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

#include "SonarAcoustics.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <vector>

#include <Eigen/Dense>

namespace
{
using Eigen::Vector3d;

/// \brief Fine range cells per range step.
constexpr int kOversampling = 4;

/// \brief Cells between the sines -1 and 1 in which the strongest echo is
/// remembered, and beams of the beamformer.
constexpr int kSectors = 64;
constexpr int kBeams = 128;

/// \brief The work is split in this many parts, each with its own random
/// numbers, so that the result does not depend on the number of threads.
constexpr int kParts = 8;

/// \brief Rays that hit a surface at a flatter angle are ignored. This also
/// skips the gap between an object and the ground behind it.
constexpr double kMinCosine = 0.03;

/// \brief Paths over the seafloor need a scatterer this high above it [m].
constexpr double kMinHeight = 0.5;

/// \brief Weaker combinations of paths are left out (pressure re direct).
constexpr double kMinReflection = 0.01;

double FromDb(const double _db)
{
  return std::pow(10.0, _db / 20.0);
}

/// \brief Origin of the echoes in a cell of range and angle: the sum of their
/// powers on one channel and the strongest scatterer.
struct Origin
{
  float total = 0.0f;
  float strongest = 0.0f;
  int32_t ray = -1;
  int32_t path = -1;

  void Add(const Origin &_other)
  {
    total += _other.total;
    if (_other.strongest > strongest)
    {
      strongest = _other.strongest;
      ray = _other.ray;
      path = _other.path;
    }
  }
};

/// \brief Random numbers.
class Random
{
  public: explicit Random(const std::mt19937_64::result_type _seed)
    : engine(_seed)
  {
  }

  /// \brief Uniform between 0 and 1.
  public: double Uniform()
  {
    return uniform(engine);
  }

  /// \brief Normal with standard deviation 1.
  public: double Normal()
  {
    return normal(engine);
  }

  private: std::mt19937_64 engine;
  private: std::uniform_real_distribution<double> uniform;
  private: std::normal_distribution<double> normal;
};

/// \brief One way between the sonar and a scatterer. Reflections are unfolded:
/// the position is that of the mirror image of the scatterer.
struct Way
{
  /// \brief Position in the sensor frame at transmission.
  Vector3d position;

  /// \brief Pressure factor without the transmit beam. 0: no such path.
  double pressure = 0.0;

  /// \brief Longer path over a rough surface [m].
  double detour = 0.0;

  /// \brief Change of the angle in the fan over a rough surface [rad].
  double turn = 0.0;

  /// \brief Along-track angle for the transmit beam [rad].
  double track = 0.0;
};

/// \brief A plane: all points p with normal * p = offset.
struct Plane
{
  Vector3d normal;
  double offset;
};

/// \brief Sum of the echoes from a part of the rays.
struct Part
{
  std::vector<float> real;
  std::vector<float> imag;
  std::vector<Origin> origins;
};

/// \brief The simulation of one ping.
class Ping
{
  public: Ping(const SonarSettings &_settings, const SonarScene &_scene,
               const float *_points, const float *_strength,
               const int64_t _rows, const int64_t _cols, const uint64_t _seed)
    : s(_settings), points(_points), strength(_strength), rows(_rows),
      cols(_cols), seed(_seed), up(_scene.up), surface(_scene.surface),
      across(up.cross(Vector3d::UnitZ()).normalized()),
      waves(_scene.waves), waveCount(_scene.waveCount),
      waveStart(_scene.waveStart), waveStep(_scene.waveStep),
      bottomNormal(_scene.bottomNormal), bottomOffset(_scene.bottomOffset),
      rotation(Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
          _scene.rotation)), translation(_scene.translation),
      channels(static_cast<int>(_settings.channels)),
      cells(static_cast<int>(_settings.rangeSteps) * kOversampling),
      step((_settings.rangeMax - _settings.rangeMin) / _settings.rangeSteps),
      window(2.0 * _settings.rangeMax / _settings.assumedSoundSpeed)
  {
  }

  /// \brief Echoes on all channels: channels x rangeSteps x 2.
  public: void Simulate(float *_signal)
  {
    std::vector<Part> parts(kParts);
    #pragma omp parallel for num_threads(s.threads) schedule(dynamic)
    for (int i = 0; i < kParts; ++i)
      this->AddEchoes(i, parts[i]);

    // Sum of the parts
    Part &sum = parts[0];
    const int steps = static_cast<int>(s.rangeSteps);
    #pragma omp parallel for num_threads(s.threads)
    for (int step = 0; step < steps; ++step)
    {
      const int first = step * kOversampling * channels;
      const int last = first + kOversampling * channels;
      for (int i = 1; i < kParts; ++i)
      {
        for (int k = first; k < last; ++k)
        {
          sum.real[k] += parts[i].real[k];
          sum.imag[k] += parts[i].imag[k];
        }
        for (int k = step * kSectors; k < (step + 1) * kSectors; ++k)
          sum.origins[k].Add(parts[i].origins[k]);
      }
    }
    this->origins = std::move(sum.origins);

    // An echo lasts as long as the pulse. Then the receiver averages over a
    // range step.
    const int pulse = std::max(1, static_cast<int>(
        std::lround(s.pulseSteps * kOversampling)));
    const double deviation = this->Noise() / std::sqrt(2.0);
    #pragma omp parallel for num_threads(s.threads)
    for (int channel = 0; channel < channels; ++channel)
    {
      Random random(this->Stream(kParts + channel));
      std::vector<double> total(cells + 1);
      for (int component = 0; component < 2; ++component)
      {
        const std::vector<float> &echoes = component == 0 ? sum.real : sum.imag;
        for (int cell = 0; cell < cells; ++cell)
          total[cell + 1] = total[cell] + echoes[cell * channels + channel];
        for (int i = 0; i < steps; ++i)
        {
          double value = 0.0;
          for (int k = 0; k < kOversampling; ++k)
          {
            const int first = i * kOversampling + k - pulse / 2;
            value += total[std::clamp(first + pulse, 0, cells)] -
                     total[std::clamp(first, 0, cells)];
          }
          _signal[2 * (channel * steps + i) + component] = static_cast<float>(
              value / kOversampling + deviation * random.Normal());
        }
      }
    }
  }

  /// \brief Beamform the signal and find the echoes.
  public: int64_t Detect(const float *_signal, SonarPoint *_detections,
                         const int64_t _maxPoints) const
  {
    const int steps = static_cast<int>(s.rangeSteps);
    const double phase = 2.0 * M_PI * s.frequency / s.assumedSoundSpeed *
                         s.elementSpacing;
    // Steering vectors for sines in the middle of kBeams equal cells
    std::vector<float> steerReal(kBeams * channels), steerImag(kBeams * channels);
    for (int beam = 0; beam < kBeams; ++beam)
    {
      const double sine = (2.0 * beam + 1.0) / kBeams - 1.0;
      for (int m = 0; m < channels; ++m)
      {
        steerReal[beam * channels + m] = std::cos(phase * m * sine);
        steerImag[beam * channels + m] = -std::sin(phase * m * sine);
      }
    }

    const double noisePower = this->Noise() * this->Noise();
    const double minimum = noisePower * std::pow(10.0, s.threshold / 10.0);
    const double limit = std::sin(s.maxAngle);
    std::vector<SonarPoint> found(steps, SonarPoint{0.0f, 0.0f, 0.0f, -1, -1});
    #pragma omp parallel for num_threads(s.threads)
    for (int i = 0; i < steps; ++i)
    {
      std::array<double, kBeams> power;
      std::vector<float> real(channels), imag(channels);
      for (int m = 0; m < channels; ++m)
      {
        real[m] = _signal[2 * (m * steps + i)];
        imag[m] = _signal[2 * (m * steps + i) + 1];
      }
      for (int beam = 0; beam < kBeams; ++beam)
      {
        const float *cosine = &steerReal[beam * channels];
        const float *sine = &steerImag[beam * channels];
        float sumReal = 0.0f, sumImag = 0.0f;
        #pragma omp simd reduction(+:sumReal, sumImag)
        for (int m = 0; m < channels; ++m)
        {
          sumReal += real[m] * cosine[m] - imag[m] * sine[m];
          sumImag += real[m] * sine[m] + imag[m] * cosine[m];
        }
        power[beam] = (static_cast<double>(sumReal) * sumReal +
                       static_cast<double>(sumImag) * sumImag) / channels;
      }

      // Strongest peak in the sector
      SonarPoint &point = found[i];
      double strongest = 0.0, sine = 0.0;
      for (int beam = 1; beam < kBeams - 1; ++beam)
      {
        if (power[beam] < std::max(minimum, strongest) ||
            power[beam] <= power[beam - 1] || power[beam] < power[beam + 1])
        {
          continue;
        }
        // Vertex of the parabola through the logarithm of three beams
        const double left = std::log(power[beam - 1] / power[beam]);
        const double right = std::log(power[beam + 1] / power[beam]);
        const double shift = 0.5 * (left - right) / (left + right);
        const double vertex = (2.0 * (beam + shift) + 1.0) / kBeams - 1.0;
        if (std::abs(vertex) > limit)
          continue;
        strongest = power[beam];
        sine = vertex;
        point.power = static_cast<float>(10.0 * std::log10(
            strongest / noisePower) - 2.5 / std::log(10.0) *
            (left - right) * shift);
      }
      if (strongest == 0.0)
        continue;

      point.angle = static_cast<float>(std::asin(sine));
      point.time = static_cast<float>(
          2.0 * (s.rangeMin + (i + 0.5) * step) / s.assumedSoundSpeed);
      const Origin origin = this->FindOrigin(i, sine, strongest);
      point.ray = origin.ray;
      point.path = origin.path;
    }

    int64_t count = 0;
    for (const SonarPoint &point : found)
    {
      if (point.time > 0.0f && count < _maxPoints)
        _detections[count++] = point;
    }
    return count;
  }

  /// \brief Seed of an independent stream of random numbers.
  private: std::mt19937_64::result_type Stream(const uint64_t _index) const
  {
    std::seed_seq sequence{static_cast<uint32_t>(seed),
                           static_cast<uint32_t>(seed >> 32),
                           static_cast<uint32_t>(_index)};
    std::array<uint32_t, 2> words;
    sequence.generate(words.begin(), words.end());
    return (static_cast<uint64_t>(words[0]) << 32) | words[1];
  }

  /// \brief Noise of one channel in the bandwidth of a range step.
  private: double Noise() const
  {
    return FromDb(s.noise) * std::sqrt(s.assumedSoundSpeed / (2.0 * step));
  }

  private: Vector3d Hit(const int64_t _row, const int64_t _col) const
  {
    const float *p = points + 3 * (_row * cols + _col);
    return Vector3d(p[0], p[1], p[2]);
  }

  /// \brief The water surface at a horizontal distance from the sonar.
  private: Plane Water(const double _distance) const
  {
    if (waveCount < 2)
      return {up, surface};
    const double place = std::clamp((_distance - waveStart) / waveStep, 0.0,
                                    static_cast<double>(waveCount - 1));
    const int64_t i = std::min(static_cast<int64_t>(place), waveCount - 2);
    const auto value = [&](const int _k)
    {
      const double left = waves[3 * i + _k], right = waves[3 * i + 3 + _k];
      return left + (place - i) * (right - left);
    };
    const double slope = value(1);
    const Vector3d normal = up - slope * across - value(2) * up.cross(across);
    const double length = normal.norm();
    return {normal / length,
            (surface + value(0) - slope * _distance) / length};
  }

  /// \brief Mirror a point at the seafloor.
  private: Vector3d MirrorAtBottom(const Vector3d &_p) const
  {
    return _p - 2.0 * (bottomNormal.dot(_p) + bottomOffset) * bottomNormal;
  }

  /// \brief Add the echoes of every kParts-th column of rays.
  private: void AddEchoes(const int _index, Part &_part) const
  {
    _part.real.assign(cells * channels, 0.0f);
    _part.imag.assign(cells * channels, 0.0f);
    _part.origins.assign(s.rangeSteps * kSectors, Origin());
    Random random(this->Stream(_index));

    const double farthest = s.rangeMax * s.soundSpeed / s.assumedSoundSpeed;
    for (int64_t col = _index; col + 1 < cols; col += kParts)
    {
      for (int64_t row = 0; row + 1 < rows; ++row)
      {
        const int64_t ray = row * cols + col;
        if (strength[ray] <= 0.0f || strength[ray + 1] <= 0.0f ||
            strength[ray + cols] <= 0.0f || strength[ray + cols + 1] <= 0.0f)
        {
          continue;
        }
        const Vector3d corner = this->Hit(row, col);
        const Vector3d alongFan = this->Hit(row, col + 1) - corner;
        const Vector3d alongTrack = this->Hit(row + 1, col) - corner;
        const Vector3d twist =
            this->Hit(row + 1, col + 1) - corner - alongFan - alongTrack;
        Vector3d normal = alongFan.cross(alongTrack);
        const double area = normal.norm();
        if (area <= 0.0)
          continue;
        normal /= area;
        const Vector3d centre = corner + 0.5 * (alongFan + alongTrack);
        const double distance = corner.norm();
        const double extent = std::abs((corner + alongFan).norm() - distance);
        if (std::abs(normal.dot(centre)) < kMinCosine * centre.norm() ||
            distance - extent > farthest)
        {
          continue;
        }

        // Enough scatterers for every range step between the rays
        const int count = static_cast<int>(std::ceil(std::clamp(
            s.density * extent / step / (rows - 1), 1.0, 1000.0)));
        const double pressure = strength[ray] * std::sqrt(area / count);
        for (int i = 0; i < count; ++i)
        {
          const double a = random.Uniform(), b = random.Uniform();
          const Vector3d position =
              corner + a * alongFan + b * alongTrack + a * b * twist;
          if (up.dot(position) < surface)
          {
            this->AddScatterer(position, normal, pressure,
                               static_cast<int32_t>(ray), random, _part);
          }
        }
      }
    }
  }

  /// \brief A reflection at a facet of a rough surface.
  ///
  /// The slope of the facet turns the direction at the sonar and makes the path
  /// longer. A slope across the plane of the path acts with the sine of the
  /// grazing angle.
  /// \param[in] _slope Standard deviation of the slope of the surface.
  /// \param[in] _near Share of the path between the sonar and the facet.
  /// \param[in] _grazing Sine of the grazing angle.
  private: static void Bounce(Way &_way, const double _slope, const double _near,
                              const double _grazing, Random &_random)
  {
    const double turn = 2.0 * _slope * _random.Normal() * (1.0 - _near);
    const double side =
        2.0 * _slope * _random.Normal() * _grazing * (1.0 - _near);
    _way.turn += turn;
    _way.detour += 0.5 * (turn * turn + side * side) * _way.position.norm() *
                   _near / (1.0 - _near);
  }

  /// \brief The ways between the sonar and a scatterer, with new facets at
  /// every call: the surface has moved before the echo comes back.
  private: std::array<Way, 4> Ways(const Vector3d &_position,
                                   const Vector3d &_normal,
                                   Random &_random) const
  {
    std::array<Way, 4> ways;
    std::array<Vector3d, 4> water;
    const double height = bottomNormal.dot(_position) + bottomOffset;

    // Direct
    ways[0].position = _position;
    ways[0].pressure = 1.0;

    // Over the seafloor, only for scatterers above it
    if (s.bottomReflection > 0.0 && bottomOffset > 0.0 && height > kMinHeight)
    {
      ways[2].position = this->MirrorAtBottom(_position);
      ways[2].pressure = s.bottomReflection;
      const double vertical = bottomOffset + height;
      Bounce(ways[2], s.bottomSlope, bottomOffset / vertical,
             vertical / ways[2].position.norm(), _random);
    }

    // Over the water surface, and from the sonar over the seafloor and then the
    // water surface. The height and the slope of the waves count where the sound
    // is reflected.
    for (int i = 1; i < 4 && s.surfaceReflection > 0.0 && surface > 0.0; i += 2)
    {
      const double below = i == 1 ? 0.0 : 2.0 * bottomOffset;
      if (i == 3 && (s.bottomReflection <= 0.0 || bottomOffset <= 0.0))
        break;
      const double level = surface - up.dot(_position);
      const double share = (below + surface) / (below + surface + level);
      const Plane plane = this->Water(share * across.dot(_position));
      const double depth = plane.offset - plane.normal.dot(_position);
      if (plane.offset <= 0.0 || depth <= 0.0)
        continue;
      water[i] = plane.normal;
      ways[i].position = _position + 2.0 * depth * plane.normal;
      ways[i].pressure = s.surfaceReflection;
      const double vertical = below + plane.offset + depth;
      if (i == 3)
      {
        ways[i].position = this->MirrorAtBottom(ways[i].position);
        ways[i].pressure *= s.bottomReflection;
        Bounce(ways[i], s.bottomSlope, bottomOffset / vertical,
               vertical / ways[i].position.norm(), _random);
      }
      Bounce(ways[i], s.surfaceSlope, 1.0 - depth / vertical,
             vertical / ways[i].position.norm(), _random);
    }

    // Spreading, absorption and the angle at the scatterer (Lambert)
    for (int i = 0; i < 4; ++i)
    {
      Way &way = ways[i];
      if (way.pressure <= 0.0)
        continue;
      const double length = way.position.norm();
      Vector3d direction = way.position / length;
      if (i >= 2)
        direction -= 2.0 * bottomNormal.dot(direction) * bottomNormal;
      if (i % 2 == 1)
        direction -= 2.0 * water[i].dot(direction) * water[i];
      way.pressure *= std::sqrt(std::max(std::abs(_normal.dot(direction)),
                                         kMinCosine)) *
                      FromDb(-s.absorption * length) / length;
      // The transmit beam is much narrower along track than the spread of the
      // directions after a rough reflection. The reflected beam therefore
      // reaches seafloor beside the fan of rays, further away the more the fan
      // leans. The receivers hear it from there as well, so its energy is given
      // to the scatterers inside the fan.
      way.track = std::asin(_position.z() / length);
    }
    return ways;
  }

  /// \brief Add the echoes of one scatterer over all combinations of ways.
  private: void AddScatterer(const Vector3d &_position, const Vector3d &_normal,
                             const double _pressure, const int32_t _ray,
                             Random &_random, Part &_part) const
  {
    const std::array<Way, 4> outward = this->Ways(_position, _normal, _random);
    const std::array<Way, 4> homeward = this->Ways(_position, _normal, _random);
    const std::array<double, 4> reflection{
        1.0, s.surfaceReflection, s.bottomReflection,
        s.surfaceReflection * s.bottomReflection};

    struct End
    {
      double length = 0.0;
      double sine = 0.0;
      double real = 0.0;
      double imag = 0.0;
      double transmit = 0.0;
    };
    std::array<End, 4> out, back;
    for (int i = 0; i < 4; ++i)
    {
      const Way &there = outward[i];
      if (there.pressure <= 0.0)
        continue;
      // Rough reflections have a random phase.
      double phase = i == 0 ? 0.0 : 2.0 * M_PI * _random.Uniform();
      const Vector3d &p = there.position;
      out[i].length = p.norm() + there.detour;
      out[i].real = there.pressure * std::cos(phase);
      out[i].imag = there.pressure * std::sin(phase);
      const double fan = std::atan2(p.y(), p.x()) + there.turn;
      const double loss =
          s.txEdgeLoss * std::pow(fan / s.txHalfAngle, 2) +
          3.0 * std::pow(there.track / (0.5 * s.alongTrackBeam), 2);
      out[i].transmit = FromDb(-loss);

      // The sonar has moved on when the echo arrives.
      const Way &home = homeward[i];
      const double share = 2.0 * out[i].length / s.soundSpeed / window;
      const Vector3d q = p + share * (rotation * p + translation);
      back[i].length = q.norm() + home.detour;
      const double arrival = std::atan2(q.y(), q.x()) + home.turn;
      back[i].sine = std::hypot(q.x(), q.y()) / q.norm() * std::sin(arrival);
      // Directivity of receivers that fill the array. Nothing is received
      // from behind.
      const double lag = M_PI * s.frequency / s.soundSpeed *
                         s.elementSpacing * back[i].sine;
      const double receive = std::cos(arrival) <= 0.0 ? 0.0 :
          std::abs(lag) < 1e-6 ? 1.0 : std::sin(lag) / lag;
      phase = i == 0 ? 0.0 : 2.0 * M_PI * _random.Uniform();
      back[i].real = receive * home.pressure * std::cos(phase);
      back[i].imag = receive * home.pressure * std::sin(phase);
    }

    const double real = _pressure * _random.Normal() / std::sqrt(2.0);
    const double imag = _pressure * _random.Normal() / std::sqrt(2.0);
    const double phase =
        2.0 * M_PI * s.frequency / s.soundSpeed * s.elementSpacing;
    for (int j = 0; j < 4; ++j)
    {
      if (back[j].real == 0.0 && back[j].imag == 0.0)
        continue;
      // Phase of the arriving wave on every channel
      std::array<float, 64> waveReal, waveImag;
      const double turnReal = std::cos(phase * back[j].sine);
      const double turnImag = std::sin(phase * back[j].sine);
      double unitReal = 1.0, unitImag = 0.0;
      for (int m = 0; m < channels; ++m)
      {
        waveReal[m] = static_cast<float>(unitReal);
        waveImag[m] = static_cast<float>(unitImag);
        const double next = unitReal * turnReal - unitImag * turnImag;
        unitImag = unitReal * turnImag + unitImag * turnReal;
        unitReal = next;
      }

      for (int i = 0; i < 4; ++i)
      {
        if (outward[i].pressure <= 0.0 ||
            reflection[i] * reflection[j] < kMinReflection)
        {
          continue;
        }
        const double time = (out[i].length + back[j].length) / s.soundSpeed;
        const double position =
            (0.5 * s.assumedSoundSpeed * time - s.rangeMin) / step;
        if (position < 0.0 || position >= s.rangeSteps)
          continue;

        // scatterer * way out * way back
        const double outReal =
            out[i].transmit * (real * out[i].real - imag * out[i].imag);
        const double outImag =
            out[i].transmit * (real * out[i].imag + imag * out[i].real);
        const float sumReal = static_cast<float>(
            outReal * back[j].real - outImag * back[j].imag);
        const float sumImag = static_cast<float>(
            outReal * back[j].imag + outImag * back[j].real);
        const int cell = static_cast<int>(position * kOversampling);
        float *cellReal = &_part.real[cell * channels];
        float *cellImag = &_part.imag[cell * channels];
        #pragma omp simd
        for (int m = 0; m < channels; ++m)
        {
          cellReal[m] += sumReal * waveReal[m] - sumImag * waveImag[m];
          cellImag[m] += sumReal * waveImag[m] + sumImag * waveReal[m];
        }

        const float power = sumReal * sumReal + sumImag * sumImag;
        const int sector = std::clamp(static_cast<int>(
            0.5 * (back[j].sine * s.assumedSoundSpeed / s.soundSpeed + 1.0) *
            kSectors), 0, kSectors - 1);
        _part.origins[static_cast<int>(position) * kSectors + sector].Add(
            Origin{power, power, _ray, i | j});
      }
    }
  }

  /// \brief Origin of a detection with a beam power _power.
  private: Origin FindOrigin(const int _step, const double _sine,
                             const double _power) const
  {
    // Half the width of a beam between its first zeros is 2 / channels.
    const int sector = static_cast<int>(0.5 * (_sine + 1.0) * kSectors);
    const int width = std::max(1, kSectors / channels / 2);
    Origin sum;
    for (int i = std::max(0, _step - 1);
         i <= std::min<int>(_step + 1, s.rangeSteps - 1); ++i)
    {
      for (int j = std::max(0, sector - width);
           j <= std::min(sector + width, kSectors - 1); ++j)
      {
        sum.Add(origins[i * kSectors + j]);
      }
    }
    // Echoes much weaker than the beam: it consists of noise.
    if (sum.total * channels < 0.1 * _power)
      return Origin();
    return sum;
  }

  private: const SonarSettings &s;
  private: const float *points;
  private: const float *strength;
  private: const int64_t rows;
  private: const int64_t cols;
  private: const uint64_t seed;
  private: const Vector3d up;
  private: const double surface;
  private: const Vector3d across;
  private: const float *waves;
  private: const int64_t waveCount;
  private: const double waveStart;
  private: const double waveStep;
  private: const Vector3d bottomNormal;
  private: const double bottomOffset;
  private: const Eigen::Matrix3d rotation;
  private: const Vector3d translation;
  private: const int channels;

  /// \brief Fine range cells.
  private: const int cells;

  /// \brief Length of a range step [m].
  private: const double step;

  /// \brief Time between transmission and the end of the window [s].
  private: const double window;

  /// \brief Origin of the echoes, rangeSteps x kSectors.
  private: std::vector<Origin> origins;
};
}

/////////////////////////////////////////////////
int64_t SonarStructSizes()
{
  return sizeof(SonarSettings) * 1000000 + sizeof(SonarScene) * 1000 +
         sizeof(SonarPoint);
}

/////////////////////////////////////////////////
int64_t SonarPing(const SonarSettings *_settings, const SonarScene *_scene,
                  const float *_points, const float *_strength,
                  const int64_t _rows, const int64_t _cols,
                  const uint64_t _seed, float *_signal,
                  SonarPoint *_detections, const int64_t _maxPoints)
{
  Ping ping(*_settings, *_scene, _points, _strength, _rows, _cols, _seed);
  ping.Simulate(_signal);
  return ping.Detect(_signal, _detections, _maxPoints);
}
