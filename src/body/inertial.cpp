#include "inertial.hpp"

#include <Eigen/LU>
#include <algorithm>

namespace lh::body {
namespace {

const Vec3 kDown(0, -kGravity, 0);

// What the light leaves unknown when it goes, one sigma: m, rad, rad/s, m/s^2, rad, fraction.
constexpr double kPosition = 0.003, kRotation = 0.003, kGyroBias = 0.001, kAccelBias = 0.03, kTurned = 0.01, kAccelScale = 0.003;
// White noise of the IMU at rest, per sqrt(Hz).
constexpr double kGyroNoise = 2e-4, kAccelNoise = 2.5e-3;
// Scale, alignment and timing errors grow with the motion: extra noise per rad/s, per m/s^2, and per their product.
constexpr double kGyroMotion = 5e-4, kAccelMotion = 3e-3, kAccelTiming = 2e-4;
// The rates are held over a sample's interval: this fraction of their change is the error.
constexpr double kRateChange = 0.2;
// A gap in the samples (s), and the motion that may hide in it (m/s^2, rad/s). In full from this much motion up: a device
// at rest barely moves in a lost packet.
constexpr double kGap = 0.0065, kGapAccel = 5, kGapGyro = 2, kGapFullAccel = 15, kGapFullGyro = 6;
constexpr double kSaturatedAccel = 60, kSaturatedGyro = 15;
// How fast the slow states wander, per sqrt(s).
constexpr double kGyroBiasWalk = 2e-5, kAccelBiasWalk = 2e-4, kTurnedWalk = 1e-5, kAccelScaleWalk = 1e-5;
// At rest, per sample (m/s, rad/s).
constexpr double kRestVelocity = 0.0025, kRestGyro = 0.04;

double Sq(double v) { return v * v; }

Mat3 Skew(const Vec3& v) {
  Mat3 m;
  m << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
  return m;
}

}  // namespace

Inertial::Inertial(double t, const Pose& worldFromImu, const Vec3& velocity, double velocitySigma)
    : t_(t), p_(worldFromImu.t), v_(velocity), q_(worldFromImu.q.normalized()) {
  const double sigma[] = {kPosition, velocitySigma, kRotation, kGyroBias, kAccelBias, kTurned, kAccelScale};
  for (int i = 0; i < kN; ++i) P_(i, i) = Sq(sigma[i / 3]);
}

void Inertial::Propagate(const InertialSample& s) {
  const double dt = s.t - t_;
  if (dt <= 0) return;
  const Mat3 R = q_.toRotationMatrix(), M = ExpQ(turned_).toRotationMatrix();
  const Vec3 unbiased = s.accel - accelBias_, scale = Vec3::Ones() + accelScale_;
  const Vec3 force = ExpQ(turned_) * scale.cwiseProduct(unbiased);
  const Vec3 rate = M * (s.gyro - gyroBias_);
  const double linear = (R * force + kDown).norm(), turning = rate.norm();

  const Vec3 accel = q_ * force + kDown;
  p_ += v_ * dt + 0.5 * accel * dt * dt;
  v_ += accel * dt;
  q_ = (q_ * ExpQ(ExpQ(turned_) * (s.gyro - gyroBias_) * dt)).normalized();
  t_ = s.t;

  MatN F = MatN::Identity();
  F.block<3, 3>(0, 3) = Mat3::Identity() * dt;
  F.block<3, 3>(3, 6) = -R * Skew(force) * dt;
  F.block<3, 3>(3, 12) = -R * M * scale.asDiagonal() * dt;
  F.block<3, 3>(3, 15) = -R * Skew(force) * dt;
  F.block<3, 3>(3, 18) = R * M * unbiased.asDiagonal() * dt;
  F.block<3, 3>(6, 6) = ExpQ(-rate * dt).toRotationMatrix();
  F.block<3, 3>(6, 9) = -M * dt;
  F.block<3, 3>(6, 15) = -Skew(rate) * dt;
  P_ = F * P_ * F.transpose();

  const double interval = s.dt > 0 ? s.dt : dt;
  double accelVar = Sq(kAccelNoise) + Sq(kAccelMotion * linear) + Sq(kAccelTiming * turning * force.norm()) +
                    Sq(kRateChange * s.accelChange) * interval;
  double gyroVar = Sq(kGyroNoise) + Sq(kGyroMotion * turning) + Sq(kRateChange * s.gyroChange) * interval;
  if (interval > kGap) {
    accelVar += Sq(kGapAccel * std::min(1.0, linear / kGapFullAccel)) * interval;
    gyroVar += Sq(kGapGyro * std::min(1.0, turning / kGapFullGyro)) * interval;
  }
  if (s.saturated) {
    accelVar += Sq(kSaturatedAccel) * interval;
    gyroVar += Sq(kSaturatedGyro) * interval;
  }
  const double noise[] = {0, accelVar, gyroVar, Sq(kGyroBiasWalk), Sq(kAccelBiasWalk), Sq(kTurnedWalk), Sq(kAccelScaleWalk)};
  for (int i = 0; i < kN; ++i) P_(i, i) += noise[i / 3] * dt;
  P_ = 0.5 * (P_ + P_.transpose());
}

void Inertial::Rest(const Vec3& gyro) {
  Correct(3, -v_, kRestVelocity);
  Correct(9, gyro - gyroBias_, kRestGyro);
}

void Inertial::Correct(int at, const Vec3& off, double sigma) {
  const Mat3 S = P_.block<3, 3>(at, at) + Mat3::Identity() * sigma * sigma;
  const Eigen::Matrix<double, kN, 3> K = P_.block<kN, 3>(0, at) * S.inverse();
  MatN keep = MatN::Identity();
  keep.block<kN, 3>(0, at) -= K;
  P_ = keep * P_ * keep.transpose() + K * (sigma * sigma) * K.transpose();
  const VecN dx = K * off;
  p_ += dx.segment<3>(0);
  v_ += dx.segment<3>(3);
  q_ = (q_ * ExpQ(dx.segment<3>(6))).normalized();
  gyroBias_ += dx.segment<3>(9);
  accelBias_ += dx.segment<3>(12);
  turned_ += dx.segment<3>(15);
  accelScale_ += dx.segment<3>(18);
}

}  // namespace lh::body
