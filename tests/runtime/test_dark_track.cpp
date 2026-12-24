// A covered device's inertial track (runtime/dark_track.hpp).
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numbers>

#include "runtime/dark_track.hpp"

namespace {

using namespace lh;
using Eigen::Vector3d;

// An IMU with a wrong bias (m/s^2), pushed by `accel(t)` in the world while it turns about the vertical (rad/s).
template <class Accel>
runtime::DarkTrack Carry(double seconds, double bias, double turning, Accel accel) {
  runtime::DarkTrack track(0, Eigen::Isometry3d::Identity(), Vector3d::Zero(), {});
  for (int i = 1; i <= int(seconds * 500); ++i) {
    const double t = i / 500.0;
    const Vector3d a = Eigen::AngleAxisd(-turning * (t - 0.002), Vector3d::UnitY()) * (accel(t - 0.001) + Vector3d(0, body::kGravity, 0)) + Vector3d(bias, 0, 0);
    ImuSample s{};
    s.time = t;
    const double noise = 0.01 * std::sin(1000.0 * i);
    for (int k = 0; k < 3; ++k) s.accel[size_t(k)] = a[k] + noise, s.gyro[size_t(k)] = 0.001 * std::cos(900.0 * i + k) + (k == 1 ? turning : 0);
    track.Step(s);
  }
  return track;
}

TEST(DarkTrack, AtRestItStaysThoughTheAccelerometerIsOff) {
  const auto track = Carry(20, 0.03, 0, [](double) { return Vector3d::Zero(); });
  EXPECT_LT(track.Position().norm(), 0.02) << "integrated freely it would be 6 m off";
  EXPECT_LT(track.Velocity().norm(), 0.005);
  EXPECT_LT(std::sqrt(track.Covariance()(0, 0)), 0.05) << "and it knows";
}

TEST(DarkTrack, AMoveIsFollowedAndItsDoubtCoversTheError) {
  // Half a metre and to a stop, in a second, turning a little as anything on a body does.
  const double peak = 0.5 * std::numbers::pi * 2;
  const auto track = Carry(1, 0.05, 0.5, [&](double t) { return Vector3d(0, 0, peak * std::sin(2 * std::numbers::pi * t)); });
  const Vector3d error = track.Position() - Vector3d(0, 0, 0.5);
  EXPECT_LT(error.norm(), 0.04);
  const double sigma = std::sqrt(track.Covariance().topLeftCorner<3, 3>().trace());
  EXPECT_LT(error.norm(), 3 * sigma);
  EXPECT_LT(sigma, 0.1);
}

TEST(DarkTrack, AStepInTheAnswerEasesOutAndMotionPassesThrough) {
  runtime::DarkTrack track(0, Eigen::Isometry3d::Identity(), Vector3d(1, 0, 0), {});
  Vector3d last = Vector3d::Zero();
  double largest = 0, t = 0;
  for (int i = 1; i <= 100; ++i) {
    t = i / 100.0;
    const Vector3d answer(t, i >= 50 ? 0.4 : 0, 0);  // walking at 1 m/s; halfway the answer jumps
    const Vector3d shown = track.Show(t, answer, Vector3d(1, 0, 0), 0.06);
    if (i < 50) { EXPECT_LT((shown - answer).norm(), 1e-6) << "nothing lags"; }
    largest = std::max(largest, std::abs(shown.y() - last.y()));
    last = shown;
  }
  EXPECT_LT(largest, 0.06);
  EXPECT_NEAR(last.y(), 0.4, 0.01);
}

}  // namespace
