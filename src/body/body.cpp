#include "body.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <limits>

namespace lh::body {
namespace {

// Lit: light this recently (s). Locked: lit, and the position known this well (m, per axis).
constexpr double kLitAge = 0.1, kLockedSigma = 0.005;

// Models. A sample every kLearnEvery (s); used from kReady samples on, trusted to judge the light from kEstablished on.
constexpr double kLearnEvery = 0.05, kReady = 100, kEstablished = 600;
constexpr double kResidualWindow = 600, kReachForget = 1e-4;  // samples; per sample
// One sigma: offsets (m) and bend (m/rad) before the first sample, how far they wander per sample, a sample's noise (m).
constexpr double kPriorOffset = 0.5, kPriorBend = 0.1, kWanderOffset = 1e-5, kWanderBend = 2e-6, kSampleNoise = 0.02;
// A sample this many sigmas and metres off isn't learned from (a tracker taken off). After a run of them the model
// starts over: the body changed.
constexpr double kOutlier = 6, kOutlierMin = 0.3, kOutlierRun = 600;
// The offset of the moment grows with motion (Model::Drift) and fades in kOffsetTau (s). kModelNoise: m per 10 ms.
constexpr double kOffsetTau = 5, kDriftMin = 0.05 * 0.05, kDriftMax = 4, kModelNoise = 0.002;
constexpr double kDark = 2;  // s of dark that models are weighed for

constexpr double kMinStep = 0.0035, kMaxStep = 0.5;  // s
// Sigmas between the light and what the body thought from which on the body was wrong.
constexpr double kInconsistent = 4;

// A foot at rest: gyro (rad/s) and accelerometer (m/s^2) quiet for so long (s). It is held where it came to rest within
// kContactSigma (m per 10 ms), looser as it turns (it pivots, m/rad).
constexpr double kContactFor = 0.05, kContactGyro = 0.6, kContactAccel = 1.5;
constexpr double kContactSigma = 0.003, kContactPivot = 0.08, kContactVelocity = 0.02;
// The floor under a foot: samples it is averaged over, more of them for it to rise (a foot up on a bed).
constexpr double kFloorWindow = 200, kFloorRise = 12000, kFloorReady = 20, kFloorSigma = 0.003, kFloorBelow = 0.005;
// Waist, chest and knees sway while standing: settled only when quieter, and for longer.
constexpr double kSettledFor = 0.5, kSettledGyro = 0.2, kSettledAccel = 0.4, kSettledVelocity = 0.05;
// Hands and elbows: still while the part carrying them and the headset are slower than kStillBase (m/s) too.
constexpr double kStillFor = 0.3, kStillGyro = 0.2, kStillAccel = 0.4, kStillBase = 0.1, kStillVelocity = 0.03;
// Heights parts settled at, per cell of floor (m), sampled every kSurfaceEvery (s). Closer than kSurfaceJoin (m) they are
// one surface.
constexpr double kCell = 0.3, kSurfaceEvery = 0.25, kSurfaceJoin = 0.1, kSurfaceWindow = 400, kSurfaceReady = 8,
                 kSurfaceGate = 3, kSurfaceSigma = 0.01;
constexpr size_t kSurfacesPerCell = 4;

constexpr double kReachScale = 1.05, kReachMargin = 0.03, kReachSigma = 0.01;     // m
constexpr double kBeyondScale = 1.3, kBeyondMargin = 0.3, kBeyondFor = 0.2;       // m, s

bool IsFoot(BodyRole r) { return r == BodyRole::LeftFoot || r == BodyRole::RightFoot; }

bool Settles(BodyRole r) {
  return r == BodyRole::Waist || r == BodyRole::Chest || r == BodyRole::LeftKnee || r == BodyRole::RightKnee;
}

Mat6 PositivePart(const Mat6& m) {
  const Eigen::SelfAdjointEigenSolver<Mat6> es(0.5 * (m + m.transpose()));
  const Eigen::Matrix<double, 6, 1> l = es.eigenvalues().cwiseMax(0.0);
  return es.eigenvectors() * l.asDiagonal() * es.eigenvectors().transpose();
}

// Rows that read three (or one) of the error state's entries.
Eigen::Matrix<double, 3, 12> Read3(int at) {
  Eigen::Matrix<double, 3, 12> H = Eigen::Matrix<double, 3, 12>::Zero();
  H.block<3, 3>(0, at).setIdentity();
  return H;
}
Eigen::Matrix<double, 1, 12> ReadHeight() {
  Eigen::Matrix<double, 1, 12> H = Eigen::Matrix<double, 1, 12>::Zero();
  H(0, 1) = 1;
  return H;
}
Eigen::Matrix<double, 1, 1> Scalar(double v) { return Eigen::Matrix<double, 1, 1>(v); }
Mat3 Noise(double sigma) { return Mat3::Identity() * (sigma * sigma); }

}  // namespace

// ---- Models ----

BodySolver::Model::Model() : P(Mat15::Zero()) {
  for (int i = 0; i < 15; ++i) P(i, i) = i < 6 ? kPriorOffset * kPriorOffset : kPriorBend * kPriorBend;
}

bool BodySolver::Model::Ready() const { return samples >= kReady; }

bool BodySolver::Model::Explains(const Vec3& off, const Mat3& R) const {
  if (samples < kEstablished || off.norm() <= kOutlierMin) return true;
  const Mat3 S = residual + R;
  return off.dot(S.ldlt().solve(off)) <= kOutlier * kOutlier;
}

double BodySolver::Model::Drift() const {
  return std::clamp(residualStep / std::max(1e-9, partStep + modelStep), kDriftMin, kDriftMax);
}

double BodySolver::Model::AfterDark() const { return std::min(residual.trace(), kDark / kLearnEvery * residualStep); }

BodySolver::Mat3x15 BodySolver::Model::Regressor(const Pose& base, const Quat& part) const {
  const Mat3 R = part.toRotationMatrix();
  const Vec3 w = LogQ(ref.conjugate() * part.conjugate() * base.q);
  Mat3x15 H;
  H.block<3, 3>(0, 0) = base.q.toRotationMatrix();
  H.block<3, 3>(0, 3) = R;
  for (int k = 0; k < 3; ++k) H.block<3, 3>(0, 6 + 3 * k) = w[k] * R;
  return H;
}

void BodySolver::Model::Learn(double t, const Pose& base, const Pose& part) {
  if (samples == 0) ref = (part.q.conjugate() * base.q).normalized();
  const Mat3x15 H = Regressor(base, part.q);
  const Vec3 y = part.t - base.t, said = H * theta, r = y - said;
  if (!Explains(r, H * P * H.transpose())) {
    lastTime = -1;
    if (++outliers >= kOutlierRun) *this = Model();
    return;
  }
  outliers = 0;

  // Graded on what it said before learning from this sample.
  if (samples >= kReady / 2) {
    const double a = std::max(1 / kResidualWindow, 1 / (samples - kReady / 2 + 1));
    residual = (1 - a) * residual + a * r * r.transpose();
    if (lastTime >= 0 && t - lastTime < 1.5 * kLearnEvery) {
      residualStep = (1 - a) * residualStep + a * (r - lastResidual).squaredNorm();
      partStep = (1 - a) * partStep + a * (y - lastPart).squaredNorm();
      modelStep = (1 - a) * modelStep + a * (said - lastModel).squaredNorm();
    }
  }
  lastResidual = r;
  lastPart = y;
  lastModel = said;
  lastTime = t;
  ++samples;

  reach = std::max(y.norm(), reach * (1 - kReachForget));
  for (int i = 0; i < 15; ++i) P(i, i) += i < 6 ? kWanderOffset * kWanderOffset : kWanderBend * kWanderBend;
  const Mat3 S = H * P * H.transpose() + Noise(kSampleNoise);
  const Eigen::Matrix<double, 15, 3> K = P * H.transpose() * S.inverse();
  theta += K * r;
  P = (Mat15::Identity() - K * H) * P;
  P = 0.5 * (P + P.transpose());
}

// ---- What the parts are placed from ----

void BodySolver::Head(double t, const Pose& worldFromHead) {
  if (t < headTime_[1]) return;
  if (t > headTime_[1]) {
    headTime_[0] = headTime_[1];
    head_[0] = head_[1];
  }
  headTime_[1] = t;
  head_[1] = worldFromHead;
}

BodySolver::Base BodySolver::HeadAt(double t) const {
  Base b;
  if (headTime_[1] < 0 || std::abs(t - headTime_[1]) > 0.1) return b;
  b.seen = b.locked = true;
  b.pose = head_[1];
  b.velocity = HeadVelocity();
  const double span = headTime_[1] - headTime_[0];
  if (headTime_[0] < 0 || span < 1e-4 || span > 0.1) return b;
  const double s = std::min(2.0, (t - headTime_[1]) / span);
  b.pose.t += s * (head_[1].t - head_[0].t);
  b.pose.q = (head_[1].q * ExpQ(s * LogQ(head_[0].q.conjugate() * head_[1].q))).normalized();
  return b;
}

Vec3 BodySolver::HeadVelocity() const {
  const double span = headTime_[1] - headTime_[0];
  return headTime_[0] >= 0 && span > 1e-4 ? Vec3((head_[1].t - head_[0].t) / span) : Vec3::Zero();
}

BodySolver::Base BodySolver::PartAt(BodyRole role, double t) const {
  Base b;
  for (const auto& [id, p] : devices_) {
    if (p.role != role || p.outTime < 0 || std::abs(t - p.outTime) > 0.05) continue;
    b.seen = true;
    b.locked = p.outLocked;
    b.steady = !p.offBody && (p.outLocked || (p.contact && p.anchorLit));
    b.pose = p.out;
    b.pose.t += p.outVelocity * (t - p.outTime);
    b.velocity = p.outVelocity;
    b.covariance = p.outCovariance;
    break;
  }
  return b;
}

BodyRole BodySolver::ParentOf(BodyRole role) const {
  switch (role) {
    case BodyRole::LeftFoot:
    case BodyRole::RightFoot:
    case BodyRole::LeftKnee:
    case BodyRole::RightKnee: return BodyRole::Waist;
    case BodyRole::LeftHand:
    case BodyRole::RightHand:
    case BodyRole::LeftElbow:
    case BodyRole::RightElbow:
      for (const auto& [id, p] : devices_)
        if (p.role == BodyRole::Chest) return BodyRole::Chest;
      return BodyRole::Waist;
    default: return BodyRole::None;
  }
}

void BodySolver::Forget(const std::string& id) {
  const auto it = devices_.find(id);
  if (it == devices_.end()) return;
  Dev& d = it->second;
  d.started = d.contact = false;
  d.quietSince = d.beyondSince = d.outTime = -1;
  d.doubted = d.recheck = d.offBody = false;
}

// ---- A step ----

BodyOut BodySolver::Step(const std::string& id, double t, const BodyIn& in) {
  Dev& d = devices_[id];
  d.role = in.role;
  if (const BodyRole parent = ParentOf(d.role); d.parent != parent) {
    d.model[1] = Model();
    d.parent = parent;
  }
  const Moment m = Look(d, t, in);

  // Another model takes over, or other feet join in: the offset of the moment takes up what the two are apart, so the
  // part stays where it is.
  if (d.started && m.model >= 0 && d.model0 >= 0 && (m.model != d.model0 || m.feet != d.feet0)) {
    bool known = m.says[d.model0];
    for (int k = 0; k < 2; ++k)
      if (d.feet0 >> k & 1) known &= m.foot[k].seen && d.feet[k].Ready();
    if (known) d.x.segment<3>(6) += m.at - (d.feet0 ? WithFeet(d, m, d.feet0).first : m.said[d.model0]);
  }

  const bool beyond = Beyond(d, m);
  if (m.locked && !beyond && t >= d.nextLearn) Learn(d, m);

  const double dt = t - d.t;
  const bool stepped = Advance(d, m);
  d.model0 = m.model;
  d.feet0 = m.feet;
  d.offset0 = m.offset;
  if (stepped) Correct(d, m, dt);

  BodyOut out;
  out.position = in.worldFromImu.t + d.x.head<3>();
  out.velocity = in.velocity + d.x.segment<3>(3);
  out.placed = (m.model >= 0 && !d.offBody) || (!m.lit && (d.contact || d.onSurface));
  d.outTime = t;
  d.out = {in.worldFromImu.q, out.position};
  d.outVelocity = out.velocity;
  d.outCovariance = d.P.block<3, 3>(0, 0);
  d.outLocked = m.locked;
  return out;
}

BodySolver::Moment BodySolver::Look(const Dev& d, double t, const BodyIn& in) const {
  Moment m{t, in};
  m.covariance = in.covariance.block<3, 3>(0, 0);
  m.lit = in.lightAge < kLitAge;
  m.locked = m.lit && m.covariance.trace() < 3 * kLockedSigma * kLockedSigma;
  m.drift = kDriftMax;
  m.base[0] = HeadAt(t);
  if (d.parent != BodyRole::None) m.base[1] = PartAt(d.parent, t);

  double best = std::numeric_limits<double>::infinity();
  for (int k = 0; k < 2; ++k) {
    const Model& model = d.model[k];
    if (!m.base[k].seen || !model.Ready()) continue;
    const Mat3x15 H = model.Regressor(m.base[k].pose, in.worldFromImu.q);
    const Vec3 offset = H * model.theta;
    m.said[k] = m.base[k].pose.t + offset;
    m.says[k] = true;
    // It couldn't explain where the part was last seen: put down within reach, or held as never before.
    if (model.outliers > 0) continue;
    const Mat3 R = H * model.P * H.transpose() + m.base[k].covariance;
    const double score = model.residual.trace() + R.trace();
    if (score >= best) continue;
    best = score;
    m.model = k;
    m.at = m.said[k];
    m.offset = offset;
    m.atCovariance = R;
    m.residual = model.residual;
    m.drift = model.Drift();
  }

  // The hips shift over the feet with no turn of the head or the waist to tell, so the feet join the headset's model.
  if (d.role != BodyRole::Waist) return m;
  int feet = 0;
  for (int k = 0; k < 2; ++k) {
    m.foot[k] = PartAt(k ? BodyRole::RightFoot : BodyRole::LeftFoot, t);
    if (m.foot[k].seen && m.foot[k].steady && d.feet[k].Ready() && d.feet[k].outliers == 0) feet |= 1 << k;
  }
  if (m.model == 0 && feet) {
    m.feet = feet;
    std::tie(m.at, m.atCovariance) = WithFeet(d, m, feet);
    m.offset = m.at - m.base[0].pose.t;
  }
  return m;
}

std::pair<Vec3, Mat3> BodySolver::WithFeet(const Dev& d, const Moment& m, int feet) const {
  Vec3 sum = Vec3::Zero();
  Mat3 S = Mat3::Zero();
  double weights = 0;
  const auto add = [&](const Model& model, const Base& base) {
    const Mat3x15 H = model.Regressor(base.pose, m.in.worldFromImu.q);
    const Mat3 R = H * model.P * H.transpose() + base.covariance;
    const double w = 1 / (model.AfterDark() + R.trace());
    sum += w * (base.pose.t + H * model.theta);
    S += w * w * R;
    weights += w;
  };
  add(d.model[0], m.base[0]);
  for (int k = 0; k < 2; ++k)
    if (feet >> k & 1) add(d.feet[k], m.foot[k]);
  return {sum / weights, S / (weights * weights)};
}

bool BodySolver::Beyond(Dev& d, const Moment& m) const {
  // By every model that can tell, not only the one placing it: that one may be what went wrong.
  bool judged = false, beyond = true;
  for (int k = 0; m.model >= 0 && k < 2; ++k) {
    const Model& model = d.model[k];
    if (!m.says[k] || !m.locked || !m.base[k].locked || model.samples < kEstablished) continue;
    judged = true;
    beyond &= (m.in.worldFromImu.t - m.base[k].pose.t).norm() > kBeyondScale * model.reach + kBeyondMargin;
  }
  beyond &= judged;
  // Found afresh there again, the light is right: the tracker is off the body, which has no say until it is back.
  if (judged && d.recheck) {
    d.offBody = beyond;
    d.recheck = false;
  } else if (judged && !beyond && d.model[m.model].Explains(m.in.worldFromImu.t - m.at, m.atCovariance)) {
    d.offBody = false;
  }
  if (!beyond || d.offBody) d.beyondSince = -1;
  else if (d.beyondSince < 0) d.beyondSince = m.t;
  if (d.beyondSince >= 0 && m.t - d.beyondSince >= kBeyondFor) d.doubted = true;
  return beyond;
}

void BodySolver::Learn(Dev& d, const Moment& m) {
  d.nextLearn = m.t + kLearnEvery;
  const Pose& part = m.in.worldFromImu;
  for (int k = 0; k < 2; ++k) {
    if (m.foot[k].seen && m.foot[k].locked) d.feet[k].Learn(m.t, m.foot[k].pose, part);
    if (m.base[k].seen && m.base[k].locked) d.model[k].Learn(m.t, m.base[k].pose, part);
  }
  if (IsFoot(d.role) && d.contact) {
    // The lowest it rests. Lower than thought (the tracker lay on a table before it was worn), it is there at once.
    ++d.floorSamples;
    const double y = part.t.y(), n = d.floorSamples;
    d.floor += (y - d.floor) * (n <= kFloorReady ? 1 / n : y < d.floor ? std::max(1 / kFloorWindow, 1 / n) : 1 / kFloorRise);
    if (y < d.floor - kFloorBelow) d.floor = y;
  }
  if (Settles(d.role) && d.settled && m.t >= d.nextSurface) {
    d.nextSurface = m.t + kSurfaceEvery;
    LearnSurface(d.role, part.t);
  }
}

bool BodySolver::Advance(Dev& d, const Moment& m) const {
  const double dt = m.t - d.t;
  if (!d.started || std::abs(dt) > kMaxStep) {
    d.started = true;
    d.t = m.t;
    d.x.setZero();
    d.P.setZero();
    d.P.block<6, 6>(0, 0) = d.covariance = m.in.covariance;
    d.P.block<3, 3>(6, 6) = m.residual;
    d.found = m.in.found;
    d.contact = false;
    d.quietSince = -1;
    return false;
  }
  if (m.in.found != d.found) {
    d.found = m.in.found;
    d.t = m.t;
    Restart(d, m);
    if (d.doubted) d.recheck = true;
    d.doubted = false;
    return false;
  }
  if (dt < kMinStep) return false;
  // The offset of the moment wanders with the motion of the part, and of where the model puts it.
  const Vec3 baseVelocity = m.model >= 0 ? m.base[m.model].velocity : Vec3::Zero();
  const bool same = m.model == d.model0 && m.feet == d.feet0;
  const double moved = ((m.in.velocity - baseVelocity) * dt).squaredNorm() + (same ? (m.offset - d.offset0).squaredNorm() : 0);
  Propagate(d, dt, m.in.covariance, m.residual, m.drift * moved * kLearnEvery / dt);
  d.t = m.t;
  const Vec3 error = d.x.head<3>();
  if (m.locked && error.dot(m.covariance.ldlt().solve(error)) > kInconsistent * kInconsistent) Restart(d, m);
  return true;
}

void BodySolver::Correct(Dev& d, const Moment& m, double dt) {
  const double perStep = 0.01 / dt;  // noise given for 10 ms
  const Vec3& p = m.in.worldFromImu.t;
  const bool placed = m.model >= 0 && !d.offBody;
  if (IsFoot(d.role)) RestFoot(d, m, dt);
  else if (std::exchange(d.contact, false)) Unanchor(d);
  if (Settles(d.role)) Settle(d, m);

  if (placed) {
    // Locked, the light has the position and the model learns its offset only. So too for a foot held in the dark once the
    // model has placed it: told again every step, it would creep to where the model is off (lying in bed: 0.6 m).
    const auto H = m.locked ? Read3(6) : Eigen::Matrix<double, 3, kN>(Read3(0) + Read3(6));
    Mat3 R = m.atCovariance + Mat3::Identity() * (kModelNoise * kModelNoise * perStep);
    if (m.locked) R += m.covariance;
    const bool told = !m.locked && d.contact &&
                      d.P.block<3, 3>(0, 0).trace() <= (m.atCovariance + d.P.block<3, 3>(6, 6)).trace();
    Update<3>(d, m.at - p, H, R, false, told);
  }
  if (!m.locked && d.contact) {
    // A dancing foot is quiet for a moment while it slides. One that can't be at its anchor wasn't resting: let go.
    if (Update<3>(d, d.anchor - p, Read3(0) - Read3(9), Mat3::Identity() * (kContactSigma * kContactSigma * perStep), true)) {
      Update<3>(d, -m.in.velocity, Read3(3), Mat3::Identity() * (kContactVelocity * kContactVelocity * perStep), true);
    } else {
      Unanchor(d);
      d.contact = false;
    }
  }
  if (!Settles(d.role) && !IsFoot(d.role)) {
    // A hand has nothing to rest on, but on its IMU alone a still one drifts (0.1 deg of tilt: 8 cm in 3 s). Judged by the
    // acceleration in the world: the size of the specific force hardly changes as it is pushed sideways.
    const bool carried = m.base[1].velocity.norm() >= kStillBase || (m.base[0].seen && HeadVelocity().norm() >= kStillBase);
    const bool still = m.in.rate.norm() < kStillGyro && !carried &&
                       (m.in.worldFromImu.q * m.in.force + Vec3(0, -kGravity, 0)).norm() < kStillAccel;
    if (!still) d.quietSince = -1;
    else if (d.quietSince < 0) d.quietSince = m.t;
    if (!m.locked && still && m.t - d.quietSince >= kStillFor)
      Update<3>(d, -m.in.velocity, Read3(3), Mat3::Identity() * (kStillVelocity * kStillVelocity * perStep), true);
  }
  d.onSurface = false;
  if (!m.locked && d.settled) {
    // Settled where it rested before: at that height again. Told only while its height is less sure than that; repeated
    // every step, it would pin the part there.
    if (const Surface* s = FindSurface(d.role, p + d.x.head<3>(), d.P(1, 1))) {
      const double variance = s->variance + kSurfaceSigma * kSurfaceSigma;
      d.onSurface = d.P(1, 1) <= variance || Update<1>(d, Scalar(s->y - p.y()), ReadHeight(), Scalar(variance), m.lit);
    }
  }
  if (!m.locked && IsFoot(d.role) && d.floorSamples >= kFloorReady && p.y() + d.x(1) < d.floor - kFloorBelow)
    Update<1>(d, Scalar(d.floor - p.y()), ReadHeight(), Scalar(kFloorSigma * kFloorSigma), m.lit);
  if (!m.locked && placed) {
    const Vec3& base = m.base[m.model].pose.t;
    const double reach = kReachScale * d.model[m.model].reach + kReachMargin;
    const Vec3 from = p + d.x.head<3>() - base;
    if (from.norm() > reach) {
      const Vec3 u = from.normalized();
      Eigen::Matrix<double, 1, kN> H = Eigen::Matrix<double, 1, kN>::Zero();
      H.block<1, 3>(0, 0) = u.transpose();
      Update<1>(d, Scalar(reach - u.dot(p - base)), H, Scalar(kReachSigma * kReachSigma), m.lit);
    }
  }
}

void BodySolver::RestFoot(Dev& d, const Moment& m, double dt) const {
  const bool quiet = m.in.rate.norm() < kContactGyro && std::abs(m.in.force.norm() - kGravity) < kContactAccel;
  if (!quiet) d.quietSince = -1;
  else if (d.quietSince < 0) d.quietSince = m.t;
  const bool contact = quiet && m.t - d.quietSince >= kContactFor;
  if (contact && (!d.contact || m.locked)) {
    // Its error now is the one it came to rest with, less how far its own estimate has moved since.
    d.anchor = m.in.worldFromImu.t;
    d.anchorLit = m.locked;
    d.x.segment<3>(9) = d.x.head<3>();
    d.P.block<3, kN>(9, 0) = d.P.block<3, kN>(0, 0);
    d.P.block<kN, 3>(0, 9) = d.P.block<kN, 3>(0, 0);
  }
  if (!contact && d.contact) Unanchor(d);
  d.contact = contact;
  if (contact) d.P.block<3, 3>(9, 9) += Noise(kContactPivot * m.in.rate.norm() * dt);
}

void BodySolver::Settle(Dev& d, const Moment& m) const {
  const bool quiet = m.in.rate.norm() < kSettledGyro && std::abs(m.in.force.norm() - kGravity) < kSettledAccel &&
                     m.in.velocity.squaredNorm() <
                         kSettledVelocity * kSettledVelocity + 9 * m.in.covariance.block<3, 3>(3, 3).trace();
  if (!quiet) d.quietSince = -1;
  else if (d.quietSince < 0) d.quietSince = m.t;
  d.settled = quiet && m.t - d.quietSince >= kSettledFor;
}

// ---- The error state ----

void BodySolver::Propagate(Dev& d, double dt, const Mat6& covariance, const Mat3& residual, double wander) {
  const Mat6 now = covariance.allFinite() ? Mat6(0.5 * (covariance + covariance.transpose())) : Mat6(Mat6::Identity() * 100.0);
  Mat6 F = Mat6::Identity();
  F.block<3, 3>(0, 3) = Mat3::Identity() * dt;
  // The device's error moved on, grew by what its covariance gained and shrank by its light: error1 = A error0 + noise,
  // with A and the noise such that its covariance comes out as the device's own.
  const Mat6 moved = F * d.covariance * F.transpose();
  const Mat6 grown = moved + PositivePart(now - moved) + Mat6::Identity() * 1e-12;
  const Mat6 left = grown.ldlt().solve(now).transpose();
  const Mat6 A = left * F;
  const double fade = std::exp(-dt / kOffsetTau);
  MatN Phi = MatN::Identity(), Q = MatN::Zero();
  Phi.block<6, 6>(0, 0) = A;
  Phi.block<3, 3>(6, 6) *= fade;
  Q.block<6, 6>(0, 0) = PositivePart(now - A * d.covariance * A.transpose());
  Q.block<3, 3>(6, 6) = (1 - fade * fade) * residual;
  d.x = Phi * d.x;
  d.P = Phi * d.P * Phi.transpose() + Q;
  // No more in all than the model leaves unexplained.
  const double room = residual.trace() - d.P.block<3, 3>(6, 6).trace();
  if (room > 0) d.P.block<3, 3>(6, 6) += Mat3::Identity() * (std::min(room, wander) / 3);
  d.P = 0.5 * (d.P + d.P.transpose());
  d.covariance = now;
}

// gate: a z the error can't explain is left out. What the body remembers goes stale (a tracker strapped on higher than the
// last time). offsetOnly: z teaches the model's offset alone. False: left out.
template <int M>
bool BodySolver::Update(Dev& d, const Eigen::Matrix<double, M, 1>& z, const Eigen::Matrix<double, M, kN>& H,
                        const Eigen::Matrix<double, M, M>& R, bool gate, bool offsetOnly) {
  const Eigen::Matrix<double, M, M> S = H * d.P * H.transpose() + R;
  const Eigen::Matrix<double, M, 1> y = z - H * d.x;
  if (gate && !(y.dot(S.ldlt().solve(y)) <= kInconsistent * kInconsistent)) return false;
  Eigen::Matrix<double, kN, M> K = d.P * H.transpose() * S.inverse();
  if (offsetOnly) {
    K.template topRows<6>().setZero();
    K.template bottomRows<3>().setZero();
  }
  d.x += K * y;
  const MatN keep = MatN::Identity() - K * H;
  d.P = keep * d.P * keep.transpose() + K * R * K.transpose();
  return true;
}

void BodySolver::Unanchor(Dev& d) {
  d.x.segment<3>(9).setZero();
  d.P.block<3, kN>(9, 0).setZero();
  d.P.block<kN, 3>(0, 9).setZero();
}

// The device's error starts over, from the light.
void BodySolver::Restart(Dev& d, const Moment& m) {
  Unanchor(d);
  d.contact = false;
  d.x.head<6>().setZero();
  d.P.block<6, kN>(0, 0).setZero();
  d.P.block<kN, 6>(0, 0).setZero();
  d.P.block<6, 6>(0, 0) = d.covariance = m.in.covariance;
  if (m.model < 0) return;
  // The model's offset too: known as well as the light's position is, and off the other way. The one from before holds
  // what the error had become in the dark, and would throw the part right back.
  d.x.segment<3>(6) = m.at - m.in.worldFromImu.t;
  d.P.block<3, kN>(6, 0).setZero();
  d.P.block<kN, 3>(0, 6).setZero();
  d.P.block<3, 3>(6, 6) = m.covariance;
  d.P.block<3, 3>(6, 0) = d.P.block<3, 3>(0, 6) = -m.covariance;
}

// ---- Heights parts rested at ----

void BodySolver::LearnSurface(BodyRole role, const Vec3& p) {
  auto& cell = surfaces_[Cell(role, int(std::floor(p.x() / kCell)), int(std::floor(p.z() / kCell)))];
  Surface* s = nullptr;
  for (Surface& k : cell)
    if (std::abs(k.y - p.y()) < kSurfaceJoin && (!s || std::abs(k.y - p.y()) < std::abs(s->y - p.y()))) s = &k;
  if (!s) {
    if (cell.size() < kSurfacesPerCell) s = &cell.emplace_back();
    else s = &*std::min_element(cell.begin(), cell.end(), [](const Surface& a, const Surface& b) { return a.samples < b.samples; });
    *s = {p.y(), kSurfaceSigma * kSurfaceSigma, 0};
  }
  ++s->samples;
  const double a = std::max(1 / kSurfaceWindow, 1 / s->samples), e = p.y() - s->y;
  s->y += a * e;
  s->variance = (1 - a) * (s->variance + a * e * e);
}

const BodySolver::Surface* BodySolver::FindSurface(BodyRole role, const Vec3& p, double variance) const {
  const int cx = int(std::floor(p.x() / kCell)), cz = int(std::floor(p.z() / kCell));
  const Surface* best = nullptr;
  double nearest = std::numeric_limits<double>::infinity();
  std::vector<const Surface*> possible;
  for (int i = -1; i <= 1; ++i)
    for (int j = -1; j <= 1; ++j) {
      const auto it = surfaces_.find(Cell(role, cx + i, cz + j));
      if (it == surfaces_.end()) continue;
      for (const Surface& s : it->second) {
        const double e = p.y() - s.y, d2 = e * e / (variance + s.variance + kSurfaceSigma * kSurfaceSigma);
        if (s.samples < kSurfaceReady || d2 > kSurfaceGate * kSurfaceGate) continue;
        possible.push_back(&s);
        if (d2 < nearest) nearest = d2, best = &s;
      }
    }
  // Two it could be on (a seat, and standing beside it): on neither for sure.
  for (const Surface* s : possible)
    if (std::abs(s->y - best->y) >= kSurfaceJoin) return nullptr;
  return best;
}

}  // namespace lh::body
