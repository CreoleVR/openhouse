// A covered device placed by the body solver: a recording with one device's light hidden.
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Core>
#include <nlohmann/json.hpp>

#include "common/test_paths.hpp"
#include "lh/session.hpp"

namespace {

using namespace lh;
using Eigen::Vector3d;

// Someone walks with a waist and two foot trackers (no headset), and one foot's light may be hidden for 10 s. Where that
// foot is, by time (10 ms).
std::map<long, Vector3d> Foot(bool hide, bool solver) {
  const std::string foot = "LHR-002169E6", capture = TestCapture("lh2-five-devices");
  SessionOptions options;
  options.replayPath = capture + "/input.lhraw";
  options.steamDatabasePath = capture + "/lighthousedb.json";
  options.replayRealtime = false;
  options.replayTracePath = ::testing::TempDir() + "covered_body_" + std::to_string(hide) + std::to_string(solver) + ".jsonl";
  if (hide) options.replayHideLight.push_back({foot, 14, 24});
  auto session = Session::Create(options);
  session->SetHoldCovered(true, true, 1e9, solver, solver);
  session->SetBodySolver(solver);
  session->SetBodyRoles({{"LHR-69965007", BodyRole::Waist}, {"LHR-8B8377F2", BodyRole::LeftFoot}, {foot, BodyRole::RightFoot}});
  std::string error;
  EXPECT_TRUE(session->Start(&error)) << error;
  while (!session->Finished()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
  session->Stop();
  std::map<long, Vector3d> out;
  std::ifstream in(options.replayTracePath);
  double first = -1;
  for (std::string line; std::getline(in, line);) {
    const auto j = nlohmann::json::parse(line, nullptr, false);
    if (!j.is_object() || !j.contains("pt")) continue;
    const double t = j["t"];
    if (first < 0) first = t;
    if (j["serial"] != foot || !j["valid"].get<int>() || t - first < 14.5 || t - first > 23.5) continue;
    out[std::lround(t * 100)] = Vector3d(j["position"][0].get<double>(), j["position"][1].get<double>(), j["position"][2].get<double>());
  }
  std::filesystem::remove(options.replayTracePath);
  return out;
}

TEST(CoveredBody, AWalkingFootInTheDarkIsPlacedFromTheWaistAndItsSteps) {
  if (!std::filesystem::exists(TestCapture("lh2-five-devices") + "/input.lhraw")) GTEST_SKIP();
  const auto truth = Foot(false, false);
  const auto off = [&](const std::map<long, Vector3d>& run) {
    std::vector<double> e;
    for (const auto& [t, p] : run)
      if (const auto it = truth.find(t); it != truth.end()) e.push_back((p - it->second).norm());
    EXPECT_GT(e.size(), 500u);
    std::sort(e.begin(), e.end());
    return e.empty() ? 1e9 : e[e.size() / 2];
  };
  const double held = off(Foot(true, false)), solved = off(Foot(true, true));
  std::printf("  median off: held in place %.0f cm, solved %.0f cm\n", held * 100, solved * 100);
  EXPECT_LT(solved, 0.5 * held);
}

}  // namespace
