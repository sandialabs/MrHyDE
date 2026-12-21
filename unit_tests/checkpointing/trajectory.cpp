#include "revolveTrajectory.hpp"

#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace MrHyDE;

typedef std::shared_ptr<long> State;

struct Replay {
  long forward = 0;      // steps of the recorded sweep plus recomputed steps
  long recomputed = 0;
  int open = 0;          // begin/end nesting
  long disk_writes = 0, disk_reads = 0;
  bool ok = true;
  std::string why;
  void fail(const std::string & w) {
    if (ok) why = w;
    ok = false;
  }
};

// The time of step j is j/4 and its step size j + 1/2, so a wrong index shows up in t_{k-1}.
static double timeOf(const int j) { return 0.25*j; }
static double dtOf(const int j) { return j + 0.5; }

// Records the N steps of a forward sweep, then reverses them (twice when 'sweeps' is 2), over D disk segments.
static Replay replay(const int N, const int c, const int sweeps = 1, const int D = 0) {
  Replay r;
  RevolveTrajectory<State> traj([]() { return std::make_shared<long>(-1); },
                                [](State & dst, const State & src) { *dst = *src; });
  std::vector<long> disk(D, -1);
  bool reversing = false;
  traj.setDisk([&](const int slot, const State & u) {
                 if (reversing) r.fail("disk write in a reverse sweep");
                 if (slot < 0 || slot >= D) { r.fail("disk slot out of range"); return; }
                 disk[slot] = *u;
                 ++r.disk_writes;
               },
               [&](const int slot, State & u) {
                 if (slot < 0 || slot >= D || disk[slot] < 0) { r.fail("read of an empty disk slot"); return; }
                 *u = disk[slot];
                 ++r.disk_reads;
               });
  TrajectoryStepper<State> stepper;
  stepper.begin = [&]() { if (r.open++ != 0) r.fail("nested begin"); };
  stepper.end = [&]() { if (--r.open != 0) r.fail("unbalanced end"); };
  stepper.step = [&](State & u, const int j, const double t_prev, const double dt) {
    if (r.open != 1) r.fail("step outside begin/end");
    if (*u != j - 1) r.fail("step " + std::to_string(j) + " from state " + std::to_string(*u));
    if (t_prev != timeOf(j - 1) || dt != dtOf(j)) r.fail("wrong time at step " + std::to_string(j));
    *u = j;
    ++r.forward;
    ++r.recomputed;
  };

  traj.begin(N, c, D);
  State u = std::make_shared<long>(0);
  for (int k = 0; k <= N; ++k) {
    *u = k;
    if (k > 0) ++r.forward;
    traj.record(k, u, timeOf(k), dtOf(k));
  }
  if (traj.numRecordedSteps() != N) r.fail("recorded step count");

  const long t = (N >= 2) ? TwoLevelSchedule::predict(N, D, std::min(c, N - 1)).recomputed + (N - 1) : 0;
  reversing = true;
  for (int s = 0; s < sweeps; ++s) {
    const long before = r.recomputed;
    for (int k = N; k >= 1; --k) {
      State uk, ukm1;
      double tkm1 = -1.0;
      traj.fetch(k, stepper, uk, ukm1, tkm1);
      if (traj.time(k) != timeOf(k)) r.fail("time(k) is not the recorded time of step k");
      if (!uk || !ukm1 || *uk != k || *ukm1 != k - 1) {
        r.fail("reverse step " + std::to_string(k) + " returned wrong states");
      }
      if (tkm1 != timeOf(k - 1)) r.fail("reverse step " + std::to_string(k) + " returned wrong t_{k-1}");
    }
    const long resolves = r.recomputed - before;
    if (resolves != traj.resolves() || resolves != traj.predictedResolves()) {
      r.fail("sweep " + std::to_string(s) + ": " + std::to_string(resolves) + " re-solves, store counted "
             + std::to_string(traj.resolves()) + ", predicted " + std::to_string(traj.predictedResolves()));
    }
    if (s == 0 && N >= 2 && resolves != t - (N - 1)) r.fail("re-solves differ from t(N,c) - (N-1)");
  }
  if (N >= 1 && sweeps == 1 && r.forward != t + 1) {
    r.fail("forward steps " + std::to_string(r.forward) + ", want t(N,c) + 1 = " + std::to_string(t + 1));
  }
  if (traj.maxCheckpointsHeld() > c || traj.numCheckpoints() > c) r.fail("more checkpoints held than budgeted");
  if (N >= 2 && traj.maxCheckpointsHeld() != traj.numCheckpoints()) r.fail("checkpoints held differ from those allocated");
  if (N >= 2 && D > 0 && (traj.numDiskSlots() != std::min(D, N) || r.disk_writes != std::min(D, N))) {
    r.fail("disk segments " + std::to_string(traj.numDiskSlots()) + ", writes " + std::to_string(r.disk_writes)
           + ", want min(D, N) = " + std::to_string(std::min(D, N)));
  }
  if (sweeps == 1 && N >= 2 && D > 0 && r.disk_reads != std::min(D, N) - 1) r.fail("each segment start read once");
  if (r.open != 0) r.fail("stepper left open");
  return r;
}

static bool throws(const std::function<void()> & f) {
  try {
    f();
  }
  catch (const std::exception &) {
    return true;
  }
  return false;
}

int main() {
  int failures = 0;
  auto report = [&](const std::string & name, const Replay & r) {
    if (!r.ok) {
      std::cout << "FAIL: " << name << ": " << r.why << std::endl;
      ++failures;
    }
  };

  for (int N = 1; N <= 300; ++N) {
    for (int c = 1; c <= 25; ++c) {
      report("N=" + std::to_string(N) + " c=" + std::to_string(c), replay(N, c));
    }
  }
  for (int c : {10, 50}) {
    report("N=100000 c=" + std::to_string(c), replay(100000, c));
  }
  // disk segments, D >= N included (no recomputation), and a second reverse sweep from the last segment's disk start
  for (int N = 1; N <= 80; ++N) {
    for (int D : {1, 2, 3, 5, N - 1, N, N + 1}) {
      for (int c = 1; c <= 6; ++c) {
        if (D < 1) continue;
        const std::string name = "N=" + std::to_string(N) + " D=" + std::to_string(D) + " c=" + std::to_string(c);
        report(name, replay(N, c, 1, D));
        report("two sweeps " + name, replay(N, c, 2, D));
      }
    }
  }
  report("N=20000 D=20 c=10", replay(20000, 10, 1, 20));
  // a second reverse sweep without a new forward sweep restarts from u_0 in slot 0
  for (int N : {1, 2, 3, 7, 40}) {
    for (int c : {1, 2, 5, 50}) {
      report("two sweeps N=" + std::to_string(N) + " c=" + std::to_string(c), replay(N, c, 2));
    }
  }

  // t(N,c) + 1 - N re-solves at N = 400: 837, 548, 349 for c = 10, 20, 50
  const long want[3][2] = {{10, 837}, {20, 548}, {50, 349}};
  for (const auto & w : want) {
    const long got = Revolve::minExtraForwardSteps(400, static_cast<int>(w[0])) + 1 - 400;
    if (got != w[1]) {
      std::cout << "FAIL: t(400," << w[0] << ") + 1 - 400 = " << got << ", want " << w[1] << std::endl;
      ++failures;
    }
  }

  // contract violations: out-of-order fetch, a short forward sweep, a cut step
  RevolveTrajectory<State> traj([]() { return std::make_shared<long>(-1); },
                                [](State & dst, const State & src) { *dst = *src; });
  TrajectoryStepper<State> stepper;
  stepper.begin = []() {};
  stepper.end = []() {};
  stepper.step = [](State & u, const int j, const double, const double) { *u = j; };
  State u = std::make_shared<long>(0), a, b;
  double t = 0.0;
  traj.begin(10, 3);
  for (int k = 0; k < 10; ++k) {
    *u = k;
    traj.record(k, u, timeOf(k), dtOf(k));
  }
  if (!throws([&]() { traj.fetch(10, stepper, a, b, t); })) {
    std::cout << "FAIL: fetch after a short forward sweep should throw" << std::endl;
    ++failures;
  }
  *u = 10;
  traj.record(10, u, timeOf(10), dtOf(10));
  if (!throws([&]() { traj.record(11, u, 0.0, 0.0); })) {
    std::cout << "FAIL: recording past the planned step count should throw" << std::endl;
    ++failures;
  }
  if (!throws([&]() { traj.fetch(9, stepper, a, b, t); })) {
    std::cout << "FAIL: fetching step 9 before step 10 should throw" << std::endl;
    ++failures;
  }
  traj.fetch(10, stepper, a, b, t);
  if (!throws([&]() { traj.fetch(8, stepper, a, b, t); })) {
    std::cout << "FAIL: skipping step 9 should throw" << std::endl;
    ++failures;
  }
  if (!throws([&]() { traj.begin(10, 0); })) {
    std::cout << "FAIL: zero checkpoints should throw" << std::endl;
    ++failures;
  }

  if (failures == 0) {
    std::cout << "All trajectory tests PASSED" << std::endl;
  }
  return failures == 0 ? 0 : 1;
}
