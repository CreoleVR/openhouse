// How far an IMU alone carries a device, and how far off that may be: an error-state Kalman filter with no light. World:
// +Y up.
#pragma once

#include "math.hpp"

#include <Eigen/Core>

namespace lh::body {

struct InertialSample {
  double t = 0;                                       // s
  Vec3 accel = Vec3::Zero(), gyro = Vec3::Zero();     // IMU frame: specific force (m/s^2), rad/s
  double dt = 0, accelChange = 0, gyroChange = 0;     // since the sample before
  bool saturated = false;                             // an axis hit its range
};

class Inertial {
 public:
  // Error state: position, velocity, rotation (local), gyro bias, accelerometer bias, how the IMU sits turned in the
  // device, accelerometer scale.
  static constexpr int kN = 21;
  using MatN = Eigen::Matrix<double, kN, kN>;
  using VecN = Eigen::Matrix<double, kN, 1>;

  // velocitySigma: m/s.
  Inertial(double t, const Pose& worldFromImu, const Vec3& velocity, double velocitySigma);

  // On to the sample's time, with its rates.
  void Propagate(const InertialSample& s);
  // The device is at rest: its velocity is zero, and the gyro reads its bias.
  void Rest(const Vec3& gyro);

  const Vec3& Position() const { return p_; }
  const Vec3& Velocity() const { return v_; }
  const Vec3& GyroBias() const { return gyroBias_; }
  const MatN& Covariance() const { return P_; }

 private:
  // The error's block at `at` is seen to be `off`, give or take sigma.
  void Correct(int at, const Vec3& off, double sigma);

  double t_;
  Vec3 p_, v_;
  Quat q_;
  Vec3 gyroBias_ = Vec3::Zero(), accelBias_ = Vec3::Zero(), turned_ = Vec3::Zero(), accelScale_ = Vec3::Zero();
  MatN P_ = MatN::Zero();
};

}  // namespace lh::body
