#include "twoLevelSchedule.hpp"

#include <algorithm>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

using namespace MrHyDE;

struct Replay {
  bool ok = true;
  std::string why;
  long recorded = 0;     // steps of the recorded forward sweep
  long recomputed = 0;
  int ram_peak = 0;
  int disk_peak = 0;
  void fail(const std::string & w) {
    if (ok) why = w;
    ok = false;
  }
};

static std::string label(const int N, const int D, const int c) {
  return "(N, D, c) = (" + std::to_string(N) + ", " + std::to_string(D) + ", " + std::to_string(c) + ")";
}

// The state after j steps is the integer j; -1 marks an empty slot, -2 the cur a Reverse handed to keep.
static Replay replay(const int N, const int D, const int c) {
  Replay r;
  TwoLevelSchedule schedule(N, D, c);
  const TwoLevelCost want = schedule.cost();
  std::vector<long> ram(c, -1), disk(D, -1);
  long cur = 0, keep = -1;
  int expect = N;
  bool reversing = false, terminated = false;
  const long cap = 20*(N + want.recomputed) + 100;

  for (long n = 0; !terminated && r.ok; ++n) {
    if (n > cap) {
      r.fail("no Terminate after " + std::to_string(cap) + " actions");
      break;
    }
    const TwoLevelAction a = schedule.next();
    const std::string where = " at action " + std::to_string(n);
    switch (a.type) {
      case TwoLevelActionType::DiskWrite:
        if (reversing) r.fail("DiskWrite after the first Reverse" + where);
        if (a.slot < 0 || a.slot >= D) {
          r.fail("disk slot " + std::to_string(a.slot) + " outside [0, D)" + where);
          break;
        }
        if (cur != a.step) r.fail("DiskWrite of step " + std::to_string(a.step) + " holding " + std::to_string(cur));
        disk[a.slot] = cur;
        r.disk_peak = std::max(r.disk_peak, a.slot + 1);
        break;
      case TwoLevelActionType::DiskRead:
        if (!reversing) r.fail("DiskRead before the first Reverse" + where);
        if (a.slot < 0 || a.slot >= D) {
          r.fail("disk slot " + std::to_string(a.slot) + " outside [0, D)" + where);
          break;
        }
        if (disk[a.slot] != a.step) r.fail("DiskRead of step " + std::to_string(a.step) + " found " + std::to_string(disk[a.slot]));
        cur = disk[a.slot];
        break;
      case TwoLevelActionType::Advance:
        if (cur != a.step || a.to <= a.step) {
          r.fail("Advance " + std::to_string(a.step) + " -> " + std::to_string(a.to) + " holding " + std::to_string(cur));
          break;
        }
        for (int j = a.step + 1; j <= a.to; ++j) {
          cur = cur + 1;
          if (reversing) ++r.recomputed;
          else ++r.recorded;
        }
        break;
      case TwoLevelActionType::Store:
        if (a.slot < 0 || a.slot >= c) {
          r.fail("RAM slot " + std::to_string(a.slot) + " outside [0, c)" + where);
          break;
        }
        if (cur != a.step) r.fail("Store of step " + std::to_string(a.step) + " holding " + std::to_string(cur));
        ram[a.slot] = cur;
        r.ram_peak = std::max(r.ram_peak, a.slot + 1);
        break;
      case TwoLevelActionType::Restore:
        if (a.slot < 0 || a.slot >= c) {
          r.fail("RAM slot " + std::to_string(a.slot) + " outside [0, c)" + where);
          break;
        }
        if (ram[a.slot] != a.step) r.fail("Restore of step " + std::to_string(a.step) + " found " + std::to_string(ram[a.slot]));
        cur = ram[a.slot];
        break;
      case TwoLevelActionType::Reverse:
        if (!reversing) {
          reversing = true;
          keep = cur + 1;
          ++r.recorded;
        }
        if (a.step != expect) {
          r.fail("reversed step " + std::to_string(a.step) + ", expected " + std::to_string(expect));
          break;
        }
        if (keep != a.step || cur != a.step - 1) {
          r.fail("reverse step " + std::to_string(a.step) + " got (u_k, u_{k-1}) = (" + std::to_string(keep) + ", "
                 + std::to_string(cur) + ")");
        }
        keep = cur;
        cur = -2;
        --expect;
        break;
      case TwoLevelActionType::Terminate:
        if (expect != 0) r.fail("Terminate with step " + std::to_string(expect) + " still to reverse");
        terminated = true;
        break;
    }
  }

  if (r.ok && schedule.next().type != TwoLevelActionType::Terminate) r.fail("an action after Terminate");
  if (r.ok && r.recorded != N) r.fail("recorded sweep of " + std::to_string(r.recorded) + " steps");
  if (r.ok && r.recomputed != want.recomputed) {
    r.fail("recomputed " + std::to_string(r.recomputed) + ", predicted " + std::to_string(want.recomputed));
  }
  if (r.ok && (r.ram_peak > c || r.ram_peak != want.ram_slots)) {
    r.fail("RAM peak " + std::to_string(r.ram_peak) + ", predicted " + std::to_string(want.ram_slots));
  }
  if (r.ok && (r.disk_peak > D || r.disk_peak != want.disk_slots)) {
    r.fail("disk peak " + std::to_string(r.disk_peak) + ", predicted " + std::to_string(want.disk_slots));
  }
  return r;
}

// With D = 0 the stream must be Revolve(N, c)'s own, FirstReverse read as Reverse.
static bool matchesRevolve(const int N, const int c) {
  TwoLevelSchedule schedule(N, 0, c);
  Revolve revolve(N, c);
  while (true) {
    const int from = revolve.getRangeStart();
    const RevolveAction ra = revolve.next();
    const int at = revolve.getRangeStart();
    const int slot = revolve.getNumCheckpointsStored() - 1;
    const TwoLevelAction a = schedule.next();
    bool same = false;
    switch (ra) {
      case RevolveAction::Advance:
        same = a.type == TwoLevelActionType::Advance && a.step == from && a.to == at;
        break;
      case RevolveAction::Store:
        same = a.type == TwoLevelActionType::Store && a.slot == slot && a.step == at;
        break;
      case RevolveAction::Restore:
        same = a.type == TwoLevelActionType::Restore && a.slot == slot && a.step == at;
        break;
      case RevolveAction::FirstReverse:
      case RevolveAction::Reverse:
        same = a.type == TwoLevelActionType::Reverse && a.step == at + 1;
        break;
      case RevolveAction::Terminate:
        return a.type == TwoLevelActionType::Terminate;
      default:
        return false;
    }
    if (!same) return false;
  }
}

static bool throws(const std::function<void()> & f) {
  try {
    f();
  }
  catch (const std::invalid_argument &) {
    return true;
  }
  return false;
}

int main() {
  int failures = 0;
  long schedules = 0;
  auto report = [&](const std::string & what) {
    if (failures < 20) std::cout << "FAIL: " << what << std::endl;
    ++failures;
  };
  auto check = [&](const int N, const int D, const int c) {
    const Replay r = replay(N, D, c);
    ++schedules;
    if (!r.ok) report(label(N, D, c) + ": " + r.why);
    return r;
  };

  for (int N = 1; N <= 300; ++N) {
    for (int D = 0; D <= 20; ++D) {
      for (int c = 1; c <= 10; ++c) {
        check(N, D, c);
      }
    }
  }

  for (int N = 1; N <= 300; ++N) {
    for (int c = 1; c <= 25; ++c) {
      if (!matchesRevolve(N, c)) report(label(N, 0, c) + ": stream differs from plain Revolve");
    }
    for (const int D : {N - 1, N, N + 1, N + 7}) {
      for (const int c : {1, 3, 10}) {
        if (D < 1) continue;
        const Replay r = check(N, D, c);
        if (D >= N && r.ok && (r.recomputed != 0 || r.disk_peak != N || r.ram_peak != 0)) {
          report(label(N, D, c) + ": not disk store-all (recomputed " + std::to_string(r.recomputed) + ", disk "
                 + std::to_string(r.disk_peak) + ", RAM " + std::to_string(r.ram_peak) + ")");
        }
      }
    }
  }

  const Replay big = check(100000, 20, 10);
  const TwoLevelCost big_want = TwoLevelSchedule::predict(100000, 20, 10);

  if (!throws([]() { TwoLevelSchedule s(0, 1, 1); })) report("N = 0 accepted");
  if (!throws([]() { TwoLevelSchedule s(5, -1, 1); })) report("D = -1 accepted");
  if (!throws([]() { TwoLevelSchedule s(5, 2, 0); })) report("c = 0 accepted");
  if (!throws([]() { TwoLevelSchedule::predict(5, 2, 0); })) report("predict with c = 0 accepted");

  std::cout << "two_level: " << schedules << " schedules replayed, " << failures << " failed; N = 100000, D = 20, c = 10: "
            << big.recomputed << " recomputed (predicted " << big_want.recomputed << "), RAM peak " << big.ram_peak
            << ", disk peak " << big.disk_peak << std::endl;
  return failures == 0 ? 0 : 1;
}
