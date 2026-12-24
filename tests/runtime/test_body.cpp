// The body solver (body/body.hpp) on a made-up wearer.
#include <gtest/gtest.h>

#include <cmath>

#include "body/body.hpp"

namespace {

using namespace lh;
using body::Vec3;

// A wearer who sways and turns, with a waist tracker 0.7 m under the headset.
struct Wearer {
  body::BodySolver solver;
  double t = 0;
  Vec3 truth = Vec3::Zero();

  // One 10 ms step; in the dark the tracker's own estimate is `off` from the truth, and says so.
  body::BodyOut Step(bool lit, const Vec3& off = Vec3::Zero()) {
    t += 0.01;
    const Vec3 before = truth;
    const body::Quat turned(Eigen::AngleAxisd(0.6 * std::sin(0.5 * t), Vec3::UnitY()));
    const Vec3 head(0.5 * std::sin(0.7 * t), 1.6 + 0.05 * std::sin(1.1 * t), 0.4 * std::cos(0.4 * t));
    truth = head + turned * Vec3(0.02, -0.7, 0.1);
    solver.Head(t, {turned, head});
    body::BodyIn in;
    in.role = BodyRole::Waist;
    in.worldFromImu = {turned, truth + off};
    in.velocity = t > 0.015 ? Vec3((truth - before) / 0.01) : Vec3::Zero();
    in.rate = Vec3(0, 0.3 * std::cos(0.5 * t), 0);
    in.force = Vec3(0, body::kGravity, 0);
    const double position = lit ? 0.002 : 0.002 + off.norm();
    in.covariance.setZero();
    in.covariance.diagonal() << Vec3::Constant(position * position), Vec3::Constant(0.03 * 0.03);
    in.lightAge = lit ? 0 : 1;
    return solver.Step("waist", t, in);
  }
};

TEST(BodySolver, ACoveredPartIsPlacedByWhatWasLearnedInTheLight) {
  Wearer w;
  for (int i = 0; i < 3000; ++i) w.Step(true);
  double worst = 0;
  for (int i = 1; i <= 500; ++i) {
    const auto out = w.Step(false, Vec3(1, 0.5, 0) * (i / 500.0));  // its IMU drifts 1.1 m in 5 s
    EXPECT_TRUE(out.placed);
    worst = std::max(worst, (out.position - w.truth).norm());
  }
  EXPECT_LT(worst, 0.05);
}

TEST(BodySolver, WithLightTheBodyHasNoSay) {
  Wearer w;
  for (int i = 0; i < 3000; ++i) {
    const auto out = w.Step(true);
    ASSERT_LT((out.position - w.truth).norm(), 0.002) << i;
  }
}

TEST(BodySolver, NothingLearnedNothingPlaced) {
  Wearer w;
  for (int i = 0; i < 100; ++i) w.Step(true);
  EXPECT_FALSE(w.Step(false).placed);
}

}  // namespace
