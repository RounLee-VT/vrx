// Tests of the irregular sea (JONSWAP model) of vrx::Wavefield.

#include <gtest/gtest.h>
#include <gz/msgs/param.pb.h>

#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "../src/Wavefield.hh"

namespace
{
const double kG = 9.8;

// Parameters of a wavefield message, as sent by the PublisherPlugin.
void Set(gz::msgs::Param &_msg, const std::string &_name, double _value)
{
  gz::msgs::Any value;
  value.set_type(gz::msgs::Any_ValueType_DOUBLE);
  value.set_double_value(_value);
  (*_msg.mutable_params())[_name] = value;
}

std::unique_ptr<vrx::Wavefield> Sea(double _hs, double _tp, double _depth,
  int _seed, int _number = 100, double _direction = -M_PI / 2,
  double _spreading = 4.0)
{
  gz::msgs::Param msg;
  gz::msgs::Any model;
  model.set_type(gz::msgs::Any_ValueType_STRING);
  model.set_string_value("JONSWAP");
  (*msg.mutable_params())["model"] = model;
  gz::msgs::Any number;
  number.set_type(gz::msgs::Any_ValueType_INT32);
  number.set_int_value(_number);
  (*msg.mutable_params())["number"] = number;
  gz::msgs::Any seed;
  seed.set_type(gz::msgs::Any_ValueType_INT32);
  seed.set_int_value(_seed);
  (*msg.mutable_params())["seed"] = seed;
  Set(msg, "significant_height", _hs);
  Set(msg, "period", _tp);
  Set(msg, "depth", _depth);
  Set(msg, "direction", _direction);
  Set(msg, "spreading", _spreading);
  Set(msg, "tau", 2.0);

  auto sea = std::make_unique<vrx::Wavefield>();
  sea->Load(msg);
  return sea;
}

struct Statistics
{
  double std = 0.0;
  double skewness = 0.0;
  double kurtosis = 0.0;
};

Statistics Moments(const std::vector<double> &_x)
{
  double mean = 0.0;
  for (double x : _x)
    mean += x / _x.size();
  double m2 = 0.0, m3 = 0.0, m4 = 0.0;
  for (double x : _x)
  {
    const double d = x - mean;
    m2 += d * d / _x.size();
    m3 += d * d * d / _x.size();
    m4 += d * d * d * d / _x.size();
  }
  return {std::sqrt(m2), m3 / std::pow(m2, 1.5), m4 / (m2 * m2)};
}
}  // namespace

// 4 std(elevation) = Hs, close to a Gaussian surface, over 1 h.
TEST(Wavefield, SignificantHeight)
{
  for (int seed = 1; seed <= 3; ++seed)
  {
    const auto sea = Sea(0.5, 3.5, 2.1, seed);
    std::vector<double> elevation;
    for (double t = 60.0; t < 3660.0; t += 0.2)
      elevation.push_back(sea->ComputeSurface({12.0, 80.0, 0.0}, t).elevation);
    const auto moments = Moments(elevation);
    EXPECT_NEAR(4.0 * moments.std, 0.5, 0.02) << "seed " << seed;
    EXPECT_NEAR(moments.skewness, 0.0, 0.1) << "seed " << seed;
    EXPECT_NEAR(moments.kurtosis, 3.0, 0.3) << "seed " << seed;
  }
}

// Every component satisfies omega^2 = g k tanh(k d).
TEST(Wavefield, Dispersion)
{
  for (double depth : {0.0, 1.0, 2.1, 6.0, 50.0})
  {
    const auto sea = Sea(0.5, 3.5, depth, 1);
    for (size_t i = 0; i < sea->Number(); ++i)
    {
      const double k = sea->Wavenumber_V()[i];
      const double omega = sea->AngularFrequency_V()[i];
      const double shallow = depth > 0.0 ? std::tanh(k * depth) : 1.0;
      EXPECT_NEAR(omega * omega / (kG * k * shallow), 1.0, 1e-9);
    }
  }
}

// Half of the energy of a JONSWAP spectrum with gamma 3.3 lies below
// 1.056 omega_p (numerical integration), and the median component follows it.
TEST(Wavefield, PeakPeriod)
{
  const double omegaP = 2.0 * M_PI / 3.5;
  double median = 0.0;
  for (int seed = 1; seed <= 20; ++seed)
    median += Sea(0.5, 3.5, 0.0, seed)->AngularFrequency_V()[50] / 20.0;
  EXPECT_NEAR(median / omegaP, 1.056, 0.01);
}

// Slope and vertical velocity are the derivatives of the elevation, and the
// velocity field is free of divergence and rotation in the horizontal plane.
TEST(Wavefield, Kinematics)
{
  const auto sea = Sea(0.8, 4.0, 3.0, 5);
  const double h = 1e-4;
  for (double t : {30.0, 31.3, 64.2, 100.7})
  {
    const gz::math::Vector3d p(7.0 * t, -3.0 * t, 0.0);
    const auto at = [&](double _dx, double _dy, double _dt) {
      return sea->ComputeSurface(p + gz::math::Vector3d(_dx, _dy, 0), t + _dt);
    };
    const auto s = at(0, 0, 0);
    EXPECT_NEAR(s.slope.X(),
      (at(h, 0, 0).elevation - at(-h, 0, 0).elevation) / (2 * h), 1e-6);
    EXPECT_NEAR(s.slope.Y(),
      (at(0, h, 0).elevation - at(0, -h, 0).elevation) / (2 * h), 1e-6);
    // The start-up ramp is constant to 1e-6 after 30 s.
    EXPECT_NEAR(s.velocity.Z(),
      (at(0, 0, h).elevation - at(0, 0, -h).elevation) / (2 * h), 1e-6);
    // Linearized momentum equation at the surface: du/dt = -g d(eta)/dx.
    EXPECT_NEAR(
      (at(0, 0, h).velocity.X() - at(0, 0, -h).velocity.X()) / (2 * h),
      -kG * s.slope.X(), 1e-5);
    EXPECT_NEAR(
      (at(0, 0, h).velocity.Y() - at(0, 0, -h).velocity.Y()) / (2 * h),
      -kG * s.slope.Y(), 1e-5);
    EXPECT_NEAR(
      (at(h, 0, 0).velocity.Y() - at(-h, 0, 0).velocity.Y()) / (2 * h),
      (at(0, h, 0).velocity.X() - at(0, -h, 0).velocity.X()) / (2 * h), 1e-6);
  }
}

// The same seed gives the same sea, another seed a different one.
TEST(Wavefield, Seed)
{
  const auto a = Sea(0.5, 3.5, 2.1, 7);
  const auto b = Sea(0.5, 3.5, 2.1, 7);
  const auto c = Sea(0.5, 3.5, 2.1, 8);
  double ab = 0.0, ac = 0.0, aa = 0.0;
  for (double t = 60.0; t < 660.0; t += 0.2)
  {
    const double x = a->ComputeSurface({0, 0, 0}, t).elevation;
    EXPECT_EQ(x, b->ComputeSurface({0, 0, 0}, t).elevation);
    ac += x * c->ComputeSurface({0, 0, 0}, t).elevation;
    aa += x * x;
  }
  EXPECT_LT(std::abs(ac / aa), 0.3);
}

// cos^4 spreading: mean direction as given, rms angle 0.45 rad.
TEST(Wavefield, Spreading)
{
  const auto sea = Sea(0.5, 3.5, 0.0, 3, 20000, 0.5);
  double sum = 0.0, square = 0.0;
  for (const auto &d : sea->Direction_V())
  {
    const double angle = std::atan2(d.Y(), d.X()) - 0.5;
    sum += angle / sea->Number();
    square += angle * angle / sea->Number();
  }
  EXPECT_NEAR(sum, 0.0, 0.01);
  // Variance of cos^4 on +-pi/2: pi^2/12 - 5/8.
  EXPECT_NEAR(square, M_PI * M_PI / 12.0 - 5.0 / 8.0, 0.01);
}

// A wrong model removes the waves. The other settings stay for the next message.
TEST(Wavefield, UnknownModel)
{
  auto sea = Sea(0.5, 3.5, 6.0, 1);
  const gz::math::Vector3d p(3.0, -4.0, 0.0);
  const double before = sea->ComputeDepthSimply(p, 12.0);
  auto change = [&sea](const std::string &_model)
  {
    gz::msgs::Any model;
    model.set_type(gz::msgs::Any_ValueType_STRING);
    model.set_string_value(_model);
    gz::msgs::Param msg;
    (*msg.mutable_params())["model"] = model;
    sea->Load(msg);
  };
  change("JONSWOP");
  EXPECT_EQ(sea->Number(), 0u);
  EXPECT_DOUBLE_EQ(sea->ComputeDepthSimply(p, 12.0), 0.0);
  change("PMS");
  EXPECT_EQ(sea->Number(), 3u);
  change("JONSWAP");
  EXPECT_EQ(sea->Number(), 100u);
  EXPECT_DOUBLE_EQ(sea->ComputeDepthSimply(p, 12.0), before);
}

// The existing model is untouched: three components, no phase.
TEST(Wavefield, PiersonMoskowitz)
{
  vrx::Wavefield sea;
  ASSERT_EQ(sea.Number(), 3u);
  double expected = 0.0;
  const gz::math::Vector3d p(3.0, -4.0, 0.0);
  const double t = 12.0;
  for (size_t i = 0; i < 3; ++i)
  {
    expected += sea.Amplitude_V()[i] * std::cos(sea.Wavenumber_V()[i] *
      (p.X() * sea.Direction_V()[i].X() + p.Y() * sea.Direction_V()[i].Y()) -
      sea.AngularFrequency_V()[i] * t);
  }
  expected *= 1.0 - std::exp(-t / 2.0);
  EXPECT_DOUBLE_EQ(sea.ComputeDepthSimply(p, t), expected);
  EXPECT_DOUBLE_EQ(sea.ComputeSurface(p, t).elevation, expected);
}

int main(int argc, char **argv)
{
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
