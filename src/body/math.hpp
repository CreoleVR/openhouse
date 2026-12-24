// Vector, rotation and pose types of src/body.
#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>

namespace lh::body {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Quat = Eigen::Quaterniond;

constexpr double kGravity = 9.80665;

// Rigid transform: x' = q * x + t.
struct Pose {
  Quat q = Quat::Identity();
  Vec3 t = Vec3::Zero();
};

// Rotation vector -> unit quaternion.
inline Quat ExpQ(const Vec3& w) {
  const double angle = w.norm();
  if (angle < 1e-12) return Quat(1, 0.5 * w.x(), 0.5 * w.y(), 0.5 * w.z()).normalized();
  const Vec3 v = w / angle * std::sin(0.5 * angle);
  return Quat(std::cos(0.5 * angle), v.x(), v.y(), v.z());
}

// Unit quaternion -> rotation vector (the shorter way round).
inline Vec3 LogQ(const Quat& q) {
  const double sign = q.w() < 0 ? -1 : 1;
  const Vec3 v = sign * q.vec();
  const double s = v.norm();
  if (s < 1e-12) return 2.0 * v;
  return v * (2.0 * std::atan2(s, sign * q.w()) / s);
}

}  // namespace lh::body
