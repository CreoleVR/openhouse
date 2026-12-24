// Places covered devices from the rest of the body. Each device comes in with its own estimate and covariance; added to it
// is what the body knows:
//  - where a part sits from the headset and from its parent part (feet and knees: the waist; arms: the chest, else the
//    waist), learned while both have light;
//  - a foot at rest stays put, and no foot goes below where it stood;
//  - the heights the waist, chest and knees came to rest at, per spot of floor (a seat, a bed);
//  - a part gets no further from the part placing it than it was ever seen.
// The covariance decides: with light the body has no say, in the dark it takes over as the device's own estimate gets
// worse. Nothing here goes back into a device's tracking.
#pragma once

#include "lh/session.hpp"
#include "math.hpp"

#include <Eigen/Core>
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace lh::body {

using Mat6 = Eigen::Matrix<double, 6, 6>;

// A device's own estimate.
struct BodyIn {
  BodyRole role = BodyRole::None;
  Pose worldFromImu;
  Vec3 velocity = Vec3::Zero();                       // world
  Vec3 rate = Vec3::Zero(), force = Vec3::Zero();     // IMU frame: gyro, specific force
  Mat6 covariance = Mat6::Identity();                 // position, velocity (world)
  double lightAge = 0;                                // s
  uint64_t found = 0;                                 // counts the times its pose was found afresh
};

struct BodyOut {
  Vec3 position = Vec3::Zero(), velocity = Vec3::Zero();  // world
  bool placed = false;  // the body has a say in it; else it is the device's own estimate
};

class BodySolver {
 public:
  // The headset's pose, on the clock of Step.
  void Head(double t, const Pose& worldFromHead);
  BodyOut Step(const std::string& id, double t, const BodyIn& in);
  // The device went away. What was learned of it stays.
  void Forget(const std::string& id);

 private:
  // Error state: the device's position and velocity error, the model's offset of the moment, and the position error when
  // a foot came to rest.
  static constexpr int kN = 12;
  using VecN = Eigen::Matrix<double, kN, 1>;
  using MatN = Eigen::Matrix<double, kN, kN>;
  using Vec15 = Eigen::Matrix<double, 15, 1>;
  using Mat15 = Eigen::Matrix<double, 15, 15>;
  using Mat3x15 = Eigen::Matrix<double, 3, 15>;

  // part - base = R_base a + R_part b + R_part J w, w = Log(ref^T R_part^T R_base): an offset in each frame, and how the
  // part's bends with the turn between them (a spine, an arm). theta = [a, b, vec(J)].
  struct Model {
    // The turn at the first sample. Measured from no turn, w would wrap around where the mounts often put it.
    Quat ref = Quat::Identity();
    Vec15 theta = Vec15::Zero();
    Mat15 P;
    Mat3 residual = Mat3::Identity() * 0.01;  // covariance of what it leaves unexplained
    // Mean square change from one sample to the next: of that, of where the part is, and of where the model puts it.
    double residualStep = 0, partStep = 0, modelStep = 0;
    double reach = 0;     // the furthest from the base the part was seen (m), slowly forgotten
    double samples = 0;
    double outliers = 0;  // samples in a row it couldn't explain
    Vec3 lastResidual = Vec3::Zero(), lastPart = Vec3::Zero(), lastModel = Vec3::Zero();
    double lastTime = -1;

    Model();
    bool Ready() const;
    // `off`: a sample from where the model puts it, known within R. True too while the model can't tell yet.
    bool Explains(const Vec3& off, const Mat3& R) const;
    // How much what it leaves unexplained changes per metre moved, squared.
    double Drift() const;
    // How far off it is after a few seconds of dark (m^2).
    double AfterDark() const;
    Mat3x15 Regressor(const Pose& base, const Quat& part) const;
    void Learn(double t, const Pose& base, const Pose& part);
  };

  // A part another one is placed from.
  struct Base {
    bool seen = false, locked = false;
    bool steady = false;  // locked, or a foot resting where the light saw it
    Pose pose;
    Vec3 velocity = Vec3::Zero();
    Mat3 covariance = Mat3::Zero();
  };

  struct Dev {
    BodyRole role = BodyRole::None, parent = BodyRole::None;
    Model model[2];  // from the headset, from the parent part
    Model feet[2];   // the waist's, from the left and the right foot
    double nextLearn = 0;

    bool started = false;
    double t = 0;
    VecN x = VecN::Zero();
    MatN P = MatN::Identity();
    Mat6 covariance = Mat6::Identity();  // the device's own, at the last step
    uint64_t found = 0;
    // What placed it at the last step: the model, the feet that joined in (bits), and where from its base.
    int model0 = -1, feet0 = 0;
    Vec3 offset0 = Vec3::Zero();

    double quietSince = -1;
    bool contact = false;  // a foot at rest
    Vec3 anchor = Vec3::Zero();
    bool anchorLit = false;
    bool settled = false, onSurface = false;  // waist, chest, knees
    double nextSurface = 0;
    double floor = 0, floorSamples = 0;  // the height a foot rests at

    // Far beyond reach since; its pose is found afresh; the next locked sample tells; the light was right.
    double beyondSince = -1;
    bool doubted = false, recheck = false, offBody = false;

    double outTime = -1;
    Pose out;
    Vec3 outVelocity = Vec3::Zero();
    Mat3 outCovariance = Mat3::Identity();
    bool outLocked = false;
  };

  // One step: what is known of the moment, and where the models put the part.
  struct Moment {
    double t;
    const BodyIn& in;
    Mat3 covariance = Mat3::Zero();  // of its position
    bool lit = false, locked = false;
    Base base[2] = {}, foot[2] = {};
    bool says[2] = {false, false};
    Vec3 said[2] = {Vec3::Zero(), Vec3::Zero()};
    int model = -1, feet = 0;  // which model places it, and the feet that join in
    Vec3 at = Vec3::Zero(), offset = Vec3::Zero();
    Mat3 atCovariance = Mat3::Zero(), residual = Mat3::Identity() * 0.01;
    double drift = 0;
  };

  struct Surface {
    double y = 0, variance = 0, samples = 0;
  };
  using Cell = std::tuple<BodyRole, int, int>;  // of floor

  Base HeadAt(double t) const;
  Vec3 HeadVelocity() const;
  Base PartAt(BodyRole role, double t) const;
  BodyRole ParentOf(BodyRole role) const;

  Moment Look(const Dev& d, double t, const BodyIn& in) const;
  // Where the headset's model and those of these feet put the waist together.
  std::pair<Vec3, Mat3> WithFeet(const Dev& d, const Moment& m, int feet) const;
  // Whether the light has the part where the body can't be.
  bool Beyond(Dev& d, const Moment& m) const;
  void Learn(Dev& d, const Moment& m);
  // On to this step. False: it started over, or came too soon after the last one.
  bool Advance(Dev& d, const Moment& m) const;
  void Correct(Dev& d, const Moment& m, double dt);
  void RestFoot(Dev& d, const Moment& m, double dt) const;
  void Settle(Dev& d, const Moment& m) const;

  static void Propagate(Dev& d, double dt, const Mat6& covariance, const Mat3& residual, double wander);
  static void Unanchor(Dev& d);
  static void Restart(Dev& d, const Moment& m);
  template <int M>
  static bool Update(Dev& d, const Eigen::Matrix<double, M, 1>& z, const Eigen::Matrix<double, M, kN>& H,
                     const Eigen::Matrix<double, M, M>& R, bool gate, bool offsetOnly = false);

  void LearnSurface(BodyRole role, const Vec3& p);
  const Surface* FindSurface(BodyRole role, const Vec3& p, double variance) const;

  std::map<std::string, Dev> devices_;
  std::map<Cell, std::vector<Surface>> surfaces_;
  double headTime_[2] = {-1, -1};  // the last two
  Pose head_[2];
};

}  // namespace lh::body
