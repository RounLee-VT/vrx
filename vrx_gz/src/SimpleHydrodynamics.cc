/*
 * Copyright (C) 2022 Open Source Robotics Foundation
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

#include <gz/msgs/odometry.pb.h>
#include <gz/msgs/pose.pb.h>
#include <gz/msgs/pose_v.pb.h>
#include <gz/msgs/twist.pb.h>

#include <chrono>
#include <cmath>
#include <mutex>
#include <random>
#include <string>
#include <vector>
#include <Eigen/Eigen>
#include <gz/common/Profiler.hh>
#include <gz/math/Vector3.hh>
#include <gz/msgs/Utility.hh>
#include <gz/plugin/Register.hh>
#include <gz/transport/Node.hh>
#include <sdf/sdf.hh>

#include "gz/sim/Link.hh"
#include "gz/sim/Model.hh"

#include "SimpleHydrodynamics.hh"
#include "Wavefield.hh"

using namespace gz;
using namespace sim;
using namespace vrx;

/// \brief Motion of the water at the hull, fitted as that of a rigid body.
struct WaterMotion
{
  /// \brief Elevation of the surface at the link origin [m].
  double elevation = 0.0;

  /// \brief Slope of the surface along the world x and y axes.
  math::Vector2d slope;

  /// \brief Velocity at the link origin [m/s].
  math::Vector3d linear;

  /// \brief Angular velocity [rad/s].
  math::Vector3d angular;
};

class vrx::SimpleHydrodynamicsPrivate
{
  /// \brief Parse the parameters of the moving water.
  /// \param[in] _sdf Pointer to the SDF.
  public: void ConfigureWater(const std::shared_ptr<const sdf::Element> &_sdf);

  /// \brief Set up the ground truth topics.
  /// \param[in] _sdf Pointer to the SDF.
  public: void ConfigureTruth(const std::shared_ptr<const sdf::Element> &_sdf);

  /// \brief Callback for receiving wave field updates.
  /// \param[in] _msg The message containing all the wave field parameters.
  public: void OnWavefield(const msgs::Param &_msg);

  /// \brief Fit a rigid-body motion to the wave motion at the hull points.
  /// \param[in] _pose World pose of the link.
  /// \param[in] _time Simulation time [s].
  public: WaterMotion WavesAtHull(const math::Pose3d &_pose, double _time);

  /// \brief Velocity of the current, which depends on the seed and the time
  /// but not on the time when the vessel was spawned.
  /// \param[in] _info Simulation time and time step.
  /// \return Velocity in the world frame [m/s].
  public: math::Vector3d UpdateCurrent(const sim::UpdateInfo &_info);

  /// \brief Publish the motion of the vessel and of the water.
  /// \param[in] _time Simulation time of this state.
  /// \param[in] _pose World pose of the link.
  /// \param[in] _linear World velocity of the link origin [m/s].
  /// \param[in] _angular World angular velocity of the link [rad/s].
  /// \param[in] _waves Motion of the water by the waves.
  /// \param[in] _current Velocity of the current [m/s].
  public: void PublishTruth(
    const std::chrono::steady_clock::duration &_time,
    const math::Pose3d &_pose, const math::Vector3d &_linear,
    const math::Vector3d &_angular, const WaterMotion &_waves,
    const math::Vector3d &_current);

  /// \brief The link entity.
  public: sim::Link link;

  /// \brief Model interface.
  public: Model model{kNullEntity};

  /// \brief Added mass in surge, X_\dot{u}.
  public: double paramXdotU{0.0};

  /// \brief Added mass in sway, Y_\dot{v}.
  public: double paramYdotV{0.0};

  /// \brief Added mass in heave, Z_\dot{w}.
  public: double paramZdotW{0.0};

  /// \brief Added mass in roll, K_\dot{p}.
  public: double paramKdotP{0.0};

  /// \brief Added mass in pitch, M_\dot{q}.
  public: double paramMdotQ{0.0};

  /// \brief Added mass in yaw, N_\dot{r}.
  public: double paramNdotR{0.0};

  /// \brief Linear drag in surge.
  public: double paramXu{0.0};

  /// \brief Quadratic drag in surge.
  public: double paramXuu{0.0};

  /// \brief Linear drag in sway.
  public: double paramYv{0.0};

  /// \brief Quadratic drag in sway.
  public: double paramYvv{0.0};

  /// \brief Linear drag in heave.
  public: double paramZw{0.0};

  /// \brief Quadratic drag in heave.
  public: double paramZww{0.0};

  /// \brief Linear drag in roll.
  public: double paramKp{0.0};

  /// \brief Quadratic drag in roll.
  public: double paramKpp{0.0};

  /// \brief Linear drag in pitch.
  public: double paramMq{0.0};

  /// \brief Quadratic drag in pitch.
  public: double paramMqq{0.0};

  /// \brief Linear drag in yaw.
  public: double paramNr{0.0};

  /// \brief Quadratic drag in yaw.
  public: double paramNrr{0.0};

  /// \brief Added mass of vehicle.
  /// See: https://en.wikipedia.org/wiki/Added_mass
  public: Eigen::MatrixXd Ma;

  /// \brief The wavefield.
  public: Wavefield wavefield;

  /// \brief Mutex to protect the wavefield.
  public: std::mutex mutex;

  /// \brief Points of the hull where the wave motion is evaluated, relative
  /// to the link.
  public: std::vector<math::Vector3d> points;

  /// \brief Height of the still water [m].
  public: double fluidLevel{0.0};

  /// \brief Mean velocity of the current [m/s].
  public: math::Vector3d currentMean;

  /// \brief Variation of the current around its mean [m/s].
  public: math::Vector3d currentVariation;

  /// \brief Standard deviation of the variation [m/s].
  public: double currentStd{0.0};

  /// \brief Correlation time of the variation [s].
  public: double currentTimeConstant{60.0};

  /// \brief Random generator of the variation.
  public: std::mt19937 generator;

  /// \brief Simulation time of the variation.
  public: std::chrono::steady_clock::duration currentTime{0};

  /// \brief Publishing period of the ground truth.
  public: std::chrono::steady_clock::duration truthPeriod{0};

  /// \brief Transport node.
  public: transport::Node node;

  /// \brief Publisher of the water surface.
  public: transport::Node::Publisher surfacePub;

  /// \brief Publisher of the water velocity.
  public: transport::Node::Publisher velocityPub;

  /// \brief Publisher of the current.
  public: transport::Node::Publisher currentPub;

  /// \brief Publisher of pose and velocity of the link.
  public: transport::Node::Publisher odometryPub;

  /// \brief Publisher of the pose of the link as a transform.
  public: transport::Node::Publisher tfPub;

  /// \brief Name of the link, its frame in these messages.
  public: std::string linkName;
};

//////////////////////////////////////////////////
void SimpleHydrodynamicsPrivate::ConfigureWater(
  const std::shared_ptr<const sdf::Element> &_sdf)
{
  if (_sdf->HasElement("points"))
  {
    for (auto elem = _sdf->FindElement("points")->FindElement("point"); elem;
         elem = elem->GetNextElement("point"))
    {
      this->points.push_back(elem->Get<math::Vector3d>());
    }
  }
  if (this->points.empty())
    this->points.push_back(math::Vector3d::Zero);

  this->fluidLevel = _sdf->Get<double>("fluid_level", this->fluidLevel).first;

  const auto current =
    _sdf->Get<math::Vector2d>("current", math::Vector2d::Zero).first;
  this->currentMean.Set(current.X(), current.Y(), 0.0);
  this->currentStd = _sdf->Get<double>("current_std", this->currentStd).first;
  this->currentTimeConstant = _sdf->Get<double>(
    "current_time_constant", this->currentTimeConstant).first;
  this->generator.seed(_sdf->Get<unsigned int>("current_seed", 1u).first);
  if (this->currentStd > 0.0)
  {
    std::normal_distribution<double> noise(0.0, this->currentStd);
    this->currentVariation.X() = noise(this->generator);
    this->currentVariation.Y() = noise(this->generator);
  }

  if (_sdf->HasElement("wavefield"))
  {
    this->wavefield.Load(_sdf);
    this->node.Subscribe(this->wavefield.Topic(),
      &SimpleHydrodynamicsPrivate::OnWavefield, this);
  }
}

//////////////////////////////////////////////////
void SimpleHydrodynamicsPrivate::ConfigureTruth(
  const std::shared_ptr<const sdf::Element> &_sdf)
{
  if (_sdf->HasElement("water_topic"))
  {
    const auto topic = _sdf->Get<std::string>("water_topic");
    this->surfacePub = this->node.Advertise<msgs::Pose>(topic + "/surface");
    this->velocityPub = this->node.Advertise<msgs::Twist>(topic + "/velocity");
    this->currentPub = this->node.Advertise<msgs::Twist>(topic + "/current");
  }
  if (_sdf->HasElement("odometry_topic"))
  {
    this->odometryPub = this->node.Advertise<msgs::Odometry>(
      _sdf->Get<std::string>("odometry_topic"));
  }
  if (_sdf->HasElement("tf_topic"))
  {
    this->tfPub = this->node.Advertise<msgs::Pose_V>(
      _sdf->Get<std::string>("tf_topic"));
  }
  this->linkName = _sdf->Get<std::string>("link_name");
  if (this->surfacePub || this->odometryPub || this->tfPub)
  {
    const std::chrono::duration<double> period(
      1.0 / _sdf->Get<double>("truth_rate", 50.0).first);
    this->truthPeriod = std::chrono::round<std::chrono::nanoseconds>(period);
  }
}

//////////////////////////////////////////////////
void SimpleHydrodynamicsPrivate::OnWavefield(const msgs::Param &_msg)
{
  std::lock_guard<std::mutex> lock(this->mutex);
  this->wavefield.Load(_msg);
}

//////////////////////////////////////////////////
WaterMotion SimpleHydrodynamicsPrivate::WavesAtHull(const math::Pose3d &_pose,
  double _time)
{
  std::lock_guard<std::mutex> lock(this->mutex);
  if (!this->wavefield.Active())
    return {};

  // Least-squares fit of value + gradient * offset, for the elevation and the
  // three velocity components.
  const Eigen::Index n = this->points.size();
  Eigen::MatrixX2d offsets(n, 2);
  Eigen::MatrixX4d water(n, 4);
  for (Eigen::Index i = 0; i < n; ++i)
  {
    const math::Vector3d offset = _pose.Rot().RotateVector(this->points[i]);
    const WaterSurface surface =
      this->wavefield.ComputeSurface(_pose.Pos() + offset, _time);
    offsets.row(i) << offset.X(), offset.Y();
    water.row(i) << surface.elevation, surface.velocity.X(),
      surface.velocity.Y(), surface.velocity.Z();
  }
  const Eigen::RowVector2d center = offsets.colwise().mean();
  offsets.rowwise() -= center;
  const Eigen::RowVector4d mean = water.colwise().mean();
  // The solution of minimum norm: no gradient across points on one line
  Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixX2d> solver;
  solver.setThreshold(1e-6);
  solver.compute(offsets);
  const Eigen::Matrix<double, 2, 4> gradient =
    solver.solve(water.rowwise() - mean);
  const Eigen::RowVector4d value = mean - center * gradient;

  // Yaw rate of the rigid body that moves with the horizontal velocities.
  const Eigen::ArrayXd x = offsets.col(0);
  const Eigen::ArrayXd y = offsets.col(1);
  const double inertia = (x * x + y * y).sum();
  const double yawRate = inertia < 1e-6 ? 0.0 :
    (x * water.col(2).array() - y * water.col(1).array()).sum() / inertia;

  WaterMotion motion;
  motion.elevation = value(0);
  motion.slope.Set(gradient(0, 0), gradient(1, 0));
  motion.linear.Set(value(1), value(2), value(3));
  motion.angular.Set(gradient(1, 3), -gradient(0, 3), yawRate);
  return motion;
}

//////////////////////////////////////////////////
math::Vector3d SimpleHydrodynamicsPrivate::UpdateCurrent(
  const sim::UpdateInfo &_info)
{
  if (this->currentStd > 0.0 && _info.dt.count() > 0)
  {
    const double dt = std::chrono::duration<double>(_info.dt).count();
    const double decay = std::exp(-dt / this->currentTimeConstant);
    std::normal_distribution<double> noise(
      0.0, this->currentStd * std::sqrt(1.0 - decay * decay));
    for (; this->currentTime < _info.simTime; this->currentTime += _info.dt)
    {
      this->currentVariation.X() =
        decay * this->currentVariation.X() + noise(this->generator);
      this->currentVariation.Y() =
        decay * this->currentVariation.Y() + noise(this->generator);
    }
  }
  return this->currentMean + this->currentVariation;
}

//////////////////////////////////////////////////
void SimpleHydrodynamicsPrivate::PublishTruth(
  const std::chrono::steady_clock::duration &_time, const math::Pose3d &_pose,
  const math::Vector3d &_linear, const math::Vector3d &_angular,
  const WaterMotion &_waves, const math::Vector3d &_current)
{
  msgs::Header header;
  *header.mutable_stamp() = msgs::Convert(_time);
  auto *frame = header.add_data();
  frame->set_key("frame_id");
  frame->add_value("world");

  msgs::Header linkHeader(header);
  auto *child = linkHeader.add_data();
  child->set_key("child_frame_id");
  child->add_value(this->linkName);
  if (this->tfPub)
  {
    msgs::Pose_V transforms;
    msgs::Set(transforms.add_pose(), _pose);
    *transforms.mutable_pose(0)->mutable_header() = linkHeader;
    this->tfPub.Publish(transforms);
  }
  if (this->odometryPub)
  {
    msgs::Odometry odometry;
    *odometry.mutable_header() = linkHeader;
    msgs::Set(odometry.mutable_pose(), _pose);
    msgs::Set(odometry.mutable_twist()->mutable_linear(),
      _pose.Rot().RotateVectorReverse(_linear));
    msgs::Set(odometry.mutable_twist()->mutable_angular(),
      _pose.Rot().RotateVectorReverse(_angular));
    this->odometryPub.Publish(odometry);
  }
  if (!this->surfacePub)
    return;

  // Rotation from the vertical to the surface normal.
  math::Quaterniond tilt;
  tilt.SetFrom2Axes(math::Vector3d::UnitZ,
    math::Vector3d(-_waves.slope.X(), -_waves.slope.Y(), 1.0));
  msgs::Pose surface = msgs::Convert(math::Pose3d(
    math::Vector3d(_pose.X(), _pose.Y(), this->fluidLevel + _waves.elevation),
    tilt));
  *surface.mutable_header() = header;
  this->surfacePub.Publish(surface);

  msgs::Twist velocity;
  *velocity.mutable_header() = header;
  msgs::Set(velocity.mutable_linear(), _waves.linear + _current);
  msgs::Set(velocity.mutable_angular(), _waves.angular);
  this->velocityPub.Publish(velocity);

  msgs::Twist current;
  *current.mutable_header() = header;
  msgs::Set(current.mutable_linear(), _current);
  this->currentPub.Publish(current);
}

//////////////////////////////////////////////////
SimpleHydrodynamics::SimpleHydrodynamics()
  : dataPtr(std::make_unique<SimpleHydrodynamicsPrivate>())
{
}

//////////////////////////////////////////////////
void SimpleHydrodynamics::Configure(const Entity &_entity,
    const std::shared_ptr<const sdf::Element> &_sdf,
    EntityComponentManager &_ecm,
    EventManager &/*_eventMgr*/)
{
  this->dataPtr->model = Model(_entity);

  // Parse required elements.
  if (!_sdf->HasElement("link_name"))
  {
    gzerr << "No <link_name> specified" << std::endl;
    return;
  }

  std::string linkName = _sdf->Get<std::string>("link_name");
  this->dataPtr->link = Link(this->dataPtr->model.LinkByName(_ecm, linkName));
  if (!this->dataPtr->link.Valid(_ecm))
  {
    gzerr << "Could not find link named [" << linkName
           << "] in model" << std::endl;
    return;
  }

  this->dataPtr->link.EnableVelocityChecks(_ecm);
  this->dataPtr->link.EnableAccelerationChecks(_ecm);

  this->dataPtr->paramXdotU       = _sdf->Get<double>("xDotU", 5  ).first;
  this->dataPtr->paramYdotV       = _sdf->Get<double>("yDotV", 5  ).first;
  this->dataPtr->paramZdotW       = _sdf->Get<double>("zDotW", 0.1).first;
  this->dataPtr->paramKdotP       = _sdf->Get<double>("kDotP", 0.1).first;
  this->dataPtr->paramMdotQ       = _sdf->Get<double>("mDotQ", 0.1).first;
  this->dataPtr->paramNdotR       = _sdf->Get<double>("nDotR", 1  ).first;
  this->dataPtr->paramXu          = _sdf->Get<double>("xU",   20  ).first;
  this->dataPtr->paramXuu         = _sdf->Get<double>("xUU",   0  ).first;
  this->dataPtr->paramYv          = _sdf->Get<double>("yV",   20  ).first;
  this->dataPtr->paramYvv         = _sdf->Get<double>("yVV",   0  ).first;
  this->dataPtr->paramZw          = _sdf->Get<double>("zW",   20  ).first;
  this->dataPtr->paramZww         = _sdf->Get<double>("zWW",   0  ).first;
  this->dataPtr->paramKp          = _sdf->Get<double>("kP",   20  ).first;
  this->dataPtr->paramKpp         = _sdf->Get<double>("kPP",   0  ).first;
  this->dataPtr->paramMq          = _sdf->Get<double>("mQ",   20  ).first;
  this->dataPtr->paramMqq         = _sdf->Get<double>("mQQ",   0  ).first;
  this->dataPtr->paramNr          = _sdf->Get<double>("nR",   20  ).first;
  this->dataPtr->paramNrr         = _sdf->Get<double>("nRR",   0  ).first;

  // Added mass according to Fossen's equations (p 37).
  this->dataPtr->Ma = Eigen::MatrixXd::Zero(6, 6);

  this->dataPtr->Ma(0, 0) = this->dataPtr->paramXdotU;
  this->dataPtr->Ma(1, 1) = this->dataPtr->paramYdotV;
  this->dataPtr->Ma(2, 2) = this->dataPtr->paramZdotW;
  this->dataPtr->Ma(3, 3) = this->dataPtr->paramKdotP;
  this->dataPtr->Ma(4, 4) = this->dataPtr->paramMdotQ;
  this->dataPtr->Ma(5, 5) = this->dataPtr->paramNdotR;

  this->dataPtr->ConfigureWater(_sdf);
  this->dataPtr->ConfigureTruth(_sdf);

  gzdbg << "SimpleHydrodynamics plugin successfully configured with the "
        << "following parameters:"                        << std::endl;
  gzdbg << "  <link_name>: " << linkName                  << std::endl;
  gzdbg << "  <xDotU>: "     << this->dataPtr->paramXdotU << std::endl;
  gzdbg << "  <yDotV>: "     << this->dataPtr->paramYdotV << std::endl;
  gzdbg << "  <zDotW>: "     << this->dataPtr->paramZdotW << std::endl;
  gzdbg << "  <kDotP>: "     << this->dataPtr->paramKdotP << std::endl;
  gzdbg << "  <mDotQ>: "     << this->dataPtr->paramMdotQ << std::endl;
  gzdbg << "  <nDotR>: "     << this->dataPtr->paramNdotR << std::endl;
  gzdbg << "  <xU>: "        << this->dataPtr->paramXu    << std::endl;
  gzdbg << "  <xUU>: "       << this->dataPtr->paramXuu   << std::endl;
  gzdbg << "  <yV>: "        << this->dataPtr->paramYv    << std::endl;
  gzdbg << "  <yVV>: "       << this->dataPtr->paramYvv   << std::endl;
  gzdbg << "  <zW>: "        << this->dataPtr->paramZw    << std::endl;
  gzdbg << "  <zWW>: "       << this->dataPtr->paramZww   << std::endl;
  gzdbg << "  <kP>: "        << this->dataPtr->paramKp    << std::endl;
  gzdbg << "  <kPP>: "       << this->dataPtr->paramKpp   << std::endl;
  gzdbg << "  <mQ>: "        << this->dataPtr->paramMq    << std::endl;
  gzdbg << "  <mQQ>: "       << this->dataPtr->paramMqq   << std::endl;
  gzdbg << "  <nR>: "        << this->dataPtr->paramNr    << std::endl;
  gzdbg << "  <nRR>: "       << this->dataPtr->paramNrr   << std::endl;
}

//////////////////////////////////////////////////
void SimpleHydrodynamics::PreUpdate(
    const sim::UpdateInfo &_info,
    sim::EntityComponentManager &_ecm)
{
  GZ_PROFILE("SimpleHydrodynamics::PreUpdate");

  if (_info.paused)
    return;

  if (!this->dataPtr->link.Valid(_ecm))
    return;

  Eigen::VectorXd stateDot = Eigen::VectorXd(6);
  Eigen::VectorXd state    = Eigen::VectorXd(6);
  Eigen::MatrixXd Cmat     = Eigen::MatrixXd::Zero(6, 6);
  Eigen::MatrixXd Dmat     = Eigen::MatrixXd::Zero(6, 6);

  // Get vehicle state.
  auto worldAngularVel = this->dataPtr->link.WorldAngularVelocity(_ecm);
  auto worldLinearVel = this->dataPtr->link.WorldLinearVelocity(_ecm);
  auto worldAngularAccel = this->dataPtr->link.WorldAngularAcceleration(_ecm);
  auto worldLinearAccel = this->dataPtr->link.WorldLinearAcceleration(_ecm);

  // Sanity check: Make sure that we can read the full state.
  if (!worldAngularVel)
  {
    gzerr << "No angular velocity" <<"\n";
    return;
  }

  if (!worldLinearVel)
  {
    gzerr << "No linear velocity" <<"\n";
    return;
  }

  if (!worldAngularAccel)
  {
    gzerr << "No angular acceleration" <<"\n";
    return;
  }

  if (!worldLinearAccel)
  {
    gzerr << "No linear acceleration" <<"\n";
    return;
  }

  // Motion of the water at the hull.
  auto comPose = this->dataPtr->link.WorldInertialPose(_ecm);
  const auto linkPose = this->dataPtr->link.WorldPose(_ecm);
  if (!comPose || !linkPose)
    return;
  // The state is still that at the end of the previous step.
  const auto time = _info.simTime - _info.dt;
  const WaterMotion waves = this->dataPtr->WavesAtHull(*linkPose,
    std::chrono::duration<double>(time).count());
  const math::Vector3d current = this->dataPtr->UpdateCurrent(_info);
  // The first step at or after each multiple of the period
  if (this->dataPtr->truthPeriod.count() > 0 &&
      time % this->dataPtr->truthPeriod < _info.dt)
  {
    this->dataPtr->PublishTruth(time, *linkPose, *worldLinearVel,
      *worldAngularVel, waves, current);
  }

  // Velocity relative to the water, from world to local frame.
  auto localAngularVel   = comPose->Rot().Inverse() *
    (*worldAngularVel - waves.angular);
  auto localLinearVel    = comPose->Rot().Inverse() *
    (*worldLinearVel - waves.linear - current);
  auto localAngularAccel = comPose->Rot().Inverse() * (*worldAngularAccel);
  auto localLinearAccel  = comPose->Rot().Inverse() * (*worldLinearAccel);

  stateDot << localLinearAccel.X(), localLinearAccel.Y(), localLinearAccel.Z(),
   localAngularAccel.X(), localAngularAccel.Y(), localAngularAccel.Z();

  state << localLinearVel.X(), localLinearVel.Y(), localLinearVel.Z(),
    localAngularVel.X(), localAngularVel.Y(), localAngularVel.Z();

  // Added Mass.
  const Eigen::VectorXd kAmassVec = -1.0 * this->dataPtr->Ma * stateDot;

  // Coriolis - added mass components. These forces do no work, so the matrix
  // is skew-symmetric.
  Cmat(0, 5) = this->dataPtr->paramYdotV * localLinearVel.Y();
  Cmat(1, 5) = -this->dataPtr->paramXdotU * localLinearVel.X();
  Cmat(5, 0) = -this->dataPtr->paramYdotV * localLinearVel.Y();
  Cmat(5, 1) = this->dataPtr->paramXdotU * localLinearVel.X();
  const Eigen::VectorXd kCmat = Cmat * state;

  // Drag.
  Dmat(0, 0) = this->dataPtr->paramXu +
    this->dataPtr->paramXuu * std::abs(localLinearVel.X());
  Dmat(1, 1) = this->dataPtr->paramYv +
    this->dataPtr->paramYvv * std::abs(localLinearVel.Y());
  Dmat(2, 2) = this->dataPtr->paramZw +
    this->dataPtr->paramZww * std::abs(localLinearVel.Z());
  Dmat(3, 3) = this->dataPtr->paramKp +
    this->dataPtr->paramKpp * std::abs(localAngularVel.X());
  Dmat(4, 4) = this->dataPtr->paramMq +
    this->dataPtr->paramMqq * std::abs(localAngularVel.Y());
  Dmat(5, 5) = this->dataPtr->paramNr +
    this->dataPtr->paramNrr * std::abs(localAngularVel.Z());

  const Eigen::VectorXd kDvec = -1.0 * Dmat * state;

  // Sum all forces - in body frame.
  const Eigen::VectorXd kForceSum = kAmassVec + kCmat + kDvec;

  // Transform the force and torque to the world frame.
  math::Vector3d forceWorld = (*comPose).Rot().RotateVector(
    math::Vector3d(kForceSum(0), kForceSum(1), kForceSum(2)));
  math::Vector3d torqueWorld = (*comPose).Rot().RotateVector(
    math::Vector3d(kForceSum(3), kForceSum(4), kForceSum(5)));

  // Apply the force and torque at COM.
  this->dataPtr->link.AddWorldWrench(_ecm, forceWorld, torqueWorld);
}

GZ_ADD_PLUGIN(vrx::SimpleHydrodynamics,
              sim::System,
              SimpleHydrodynamics::ISystemConfigure,
              SimpleHydrodynamics::ISystemPreUpdate)

GZ_ADD_PLUGIN_ALIAS(vrx::SimpleHydrodynamics,
                    "vrx::SimpleHydrodynamics")
