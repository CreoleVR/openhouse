// Where a device's IMU alone has it since its light went, and how far off that may be. The tracker's own coast and hold
// are clamped and faded to look steady, so they can't tell how far off they are.
#pragma once

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <deque>
#include <optional>

#include "body/inertial.hpp"
#include "lh/types.hpp"

namespace lh::runtime {

using Matrix6d = Eigen::Matrix<double, 6, 6>;

// The optical filter's IMU calibration (x[16..30]) and gravity in the world.
struct ImuCalibration {
  Eigen::Matrix3d bodyFromImu = Eigen::Matrix3d::Identity();
  Eigen::Vector3d gyroBias = Eigen::Vector3d::Zero(), accelBias = Eigen::Vector3d::Zero(), accelScale = Eigen::Vector3d::Ones();
  Eigen::Vector3d gravity = Eigen::Vector3d(0, body::kGravity, 0);

  static ImuCalibration From(const double* x, const Eigen::Matrix3d& worldFromBase) {
    ImuCalibration c;
    const auto turn = [](double a, double b, double d) { return body::ExpQ({a, b, d}).toRotationMatrix(); };
    c.gravity = worldFromBase * turn(x[16], 0, x[17]) * Eigen::Vector3d(0, x[18], 0);
    c.gyroBias = {x[19], x[20], x[21]};
    c.accelBias = {x[22], x[23], x[24]};
    c.accelScale = {x[25], x[26], x[27]};
    c.bodyFromImu = turn(x[28], x[29], x[30]).transpose();
    return c;
  }
  Eigen::Vector3d Rate(const ImuSample& s) const { return bodyFromImu * (Eigen::Vector3d(s.gyro[0], s.gyro[1], s.gyro[2]) - gyroBias); }
  // The specific force, scaled to standard gravity (m/s^2).
  Eigen::Vector3d Force(const ImuSample& s) const {
    return bodyFromImu * (Eigen::Vector3d(s.accel[0], s.accel[1], s.accel[2]) - accelBias).cwiseProduct(accelScale) *
           (body::kGravity / gravity.norm());
  }
};

class DarkTrack {
 public:
  // No velocity: the light's last one can't be trusted (a pose that flew off).
  DarkTrack(double time, const Eigen::Isometry3d& pose, const std::optional<Eigen::Vector3d>& velocity, const ImuCalibration& calibration)
      : shown_{time, pose.translation(), velocity.value_or(Eigen::Vector3d::Zero()), Eigen::Vector3d::Zero()},
        calibration_(calibration),
        level_(Eigen::Quaterniond::FromTwoVectors(calibration.gravity, Eigen::Vector3d::UnitY())),
        inertial_(time, {level_ * Eigen::Quaterniond(pose.rotation()), level_ * pose.translation()}, level_ * shown_.velocity,
                  velocity ? 0.03 : 0.5) {}

  void Step(const ImuSample& sample) {
    body::InertialSample s;
    s.t = sample.time;
    s.accel = calibration_.Force(sample);
    s.gyro = calibration_.Rate(sample);
    s.saturated = sample.saturated != 0;
    if (!window_.empty()) {
      s.dt = s.t - window_.back().t;
      s.accelChange = (s.accel - window_.back().accel).norm();
      s.gyroChange = (s.gyro - window_.back().gyro).norm();
    }
    const bool still = Still(s);
    inertial_.Propagate(s);
    if (still) inertial_.Rest(s.gyro);
  }

  Eigen::Vector3d Position() const { return level_.conjugate() * inertial_.Position(); }
  Eigen::Vector3d Velocity() const { return level_.conjugate() * inertial_.Velocity(); }
  // Of position and velocity.
  Matrix6d Covariance() const {
    Matrix6d turn = Matrix6d::Zero();
    turn.topLeftCorner<3, 3>() = turn.bottomRightCorner<3, 3>() = level_.conjugate().toRotationMatrix();
    return turn * inertial_.Covariance().topLeftCorner<6, 6>() * turn.transpose();
  }

  // Where to show the body solver's answer. A step in it that its velocity doesn't explain eases out over tau (s), 2.5
  // times as long from 10 cm up, as the light's corrections do.
  Eigen::Vector3d Show(double time, const Eigen::Vector3d& answer, const Eigen::Vector3d& velocity, double tau) {
    const double dt = std::max(0.0, time - shown_.time);
    const Eigen::Vector3d step = answer - shown_.answer - 0.5 * dt * (shown_.velocity + velocity);
    if (step.norm() > 0.002) shown_.offset -= step;
    if (shown_.offset.norm() > 0.1) tau *= 2.5;
    shown_.offset *= tau > 0 ? std::exp(-dt / tau) : 0.0;
    shown_.time = time, shown_.answer = answer, shown_.velocity = velocity;
    return answer + shown_.offset;
  }

 private:
  // Gyro and accelerometer barely moved for 0.2 s. One sample well off ends it.
  bool Still(const body::InertialSample& s) {
    constexpr double kWindow = 0.2, kGyroMean = 0.008, kGyroStd = 0.03, kAccelStd = 0.35, kGyroBreak = 0.04, kAccelBreak = 0.6;
    window_.push_back(s);
    while (window_.front().t < s.t - kWindow) window_.pop_front();
    if (window_.size() < 20 || s.t - window_.front().t <= 0.8 * kWindow) return false;
    Eigen::Vector3d gyro = Eigen::Vector3d::Zero(), accel = gyro, gyroSq = gyro, accelSq = gyro;
    for (const auto& w : window_) gyro += w.gyro, accel += w.accel, gyroSq += w.gyro.cwiseAbs2(), accelSq += w.accel.cwiseAbs2();
    const double n = double(window_.size());
    gyro /= n, accel /= n;
    const Eigen::Vector3d gyroStd = (gyroSq / n - gyro.cwiseAbs2()).cwiseMax(0).cwiseSqrt();
    const Eigen::Vector3d accelStd = (accelSq / n - accel.cwiseAbs2()).cwiseMax(0).cwiseSqrt();
    const bool broke = (s.gyro - gyro).norm() >= kGyroBreak;
    const bool still = !broke && (gyro - inertial_.GyroBias()).norm() < kGyroMean && gyroStd.maxCoeff() < kGyroStd &&
                       accelStd.maxCoeff() < kAccelStd && std::abs(accel.norm() - body::kGravity) < 0.5 &&
                       (s.accel - accel).norm() < kAccelBreak;
    if (broke) window_.assign(1, s);  // the next rest needs a quiet window of its own
    return still;
  }

  struct Shown {
    double time;
    Eigen::Vector3d answer, velocity, offset;
  } shown_;
  ImuCalibration calibration_;
  Eigen::Quaterniond level_;  // from the session's world to one whose up is gravity's
  body::Inertial inertial_;
  std::deque<body::InertialSample> window_;
};

}  // namespace lh::runtime
