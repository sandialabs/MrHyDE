#include "checkpointChooser.hpp"
#include "revolve.hpp"
#include "twoLevelSchedule.hpp"

#include <iostream>
#include <regex>
#include <string>
#include <vector>

using namespace MrHyDE;

static int failures = 0;

static void expect(const bool ok, const std::string & what) {
  if (!ok) {
    std::cout << "FAIL: " << what << std::endl;
    ++failures;
  }
}

// S = 1000 bytes per state, E = 3000 bytes of buffers, N = 400: RAM store-all needs 402000 bytes.
static CheckpointInputs base(const long long ram) {
  CheckpointInputs in;
  in.num_steps = 400;
  in.state_bytes = 1000;
  in.store_extra_bytes = 3000;
  in.ram_bytes = ram;
  return in;
}

static void expectDecision(const std::string & name, const CheckpointInputs & in, const CheckpointType mode,
                           const long long c, const long long slots, const long long recomp) {
  CheckpointDecision d;
  try {
    d = chooseCheckpointing(in);
  }
  catch (const std::exception & e) {
    expect(false, name + ": threw '" + e.what() + "'");
    return;
  }
  const std::string got = std::string(checkpointTypeName(d.mode)) + " c=" + std::to_string(d.checkpoints) + " slots="
                          + std::to_string(d.disk_slots) + " recomp=" + std::to_string(d.recomputations);
  const std::string want = std::string(checkpointTypeName(mode)) + " c=" + std::to_string(c) + " slots="
                           + std::to_string(slots) + " recomp=" + std::to_string(recomp);
  expect(got == want, name + ": got " + got + ", want " + want);
  expect(d.ram_bytes <= static_cast<std::uint64_t>(std::max(in.ram_bytes, 0LL)), name + ": RAM over budget");
  expect(in.disk_bytes == 0 || d.disk_bytes <= in.disk_bytes, name + ": disk over budget");

  static const std::regex line(R"(^\*\*\*\* Trajectory checkpointing choice: ([a-z-]+), steps (\d+), checkpoints (\d+), )"
                               R"(disk slots (\d+), predicted re-solves (\d+), RAM [0-9.]+ of [0-9.]+ MB per rank, )");
  std::smatch m;
  const bool parsed = std::regex_search(d.text, m, line);
  expect(parsed && m[1] == checkpointTypeName(mode) && std::stoll(m[2]) == in.num_steps && std::stoll(m[3]) == c
         && std::stoll(m[4]) == slots && std::stoll(m[5]) == recomp, name + ": report line '" + d.text + "'");
  if (name == "print") {
    std::cout << d.text << std::endl;
  }
}

template<class X>
static void expectThrow(const std::string & name, const CheckpointInputs & in, const std::vector<std::string> & says) {
  try {
    chooseCheckpointing(in);
  }
  catch (const X & e) {
    const std::string msg = e.what();
    for (const std::string & s : says) {
      expect(msg.find(s) != std::string::npos, name + ": message lacks '" + s + "': " + msg);
    }
    return;
  }
  catch (const std::exception & e) {
    expect(false, name + ": wrong exception type: " + e.what());
    return;
  }
  expect(false, name + ": did not throw");
}

int main() {

  // t(N,c) against F(1,s) = 0, F(l,0) = inf for l >= 2, F(l,s) = min_{1<=j<l} j + F(l-j,s-1) + F(j,s)
  const int LMAX = 200, SMAX = 15;
  const long long INF = -1;
  std::vector<std::vector<long long>> F(LMAX + 1, std::vector<long long>(SMAX + 1, INF));
  for (int s = 0; s <= SMAX; ++s) {
    F[1][s] = 0;
  }
  for (int l = 2; l <= LMAX; ++l) {
    for (int s = 1; s <= SMAX; ++s) {
      for (int j = 1; j < l; ++j) {
        if (F[l - j][s - 1] != INF && F[j][s] != INF) {
          const long long v = j + F[l - j][s - 1] + F[j][s];
          F[l][s] = (F[l][s] == INF) ? v : std::min(F[l][s], v);
        }
      }
    }
  }
  int table_bad = 0;
  for (int l = 1; l <= LMAX; ++l) {
    for (int s = 1; s <= SMAX; ++s) {
      if (revolveForwardSteps(l, s) != F[l][s]) {
        if (table_bad++ < 10) {
          std::cout << "FAIL: t(" << l << "," << s << ") = " << revolveForwardSteps(l, s) << ", DP " << F[l][s] << std::endl;
        }
      }
    }
  }
  failures += table_bad;
  expect(revolveForwardSteps(1, 0) == 0, "t(1,0) = 0");
  expect(revolveForwardSteps(400, 10) == 1236, "t(400,10) = 1236");
  expect(revolveForwardSteps(400, 20) == 947, "t(400,20) = 947");
  expect(revolveForwardSteps(400, 50) == 748, "t(400,50) = 748");
  expect(revolveRecomputations(400, 10) == 837 && revolveRecomputations(400, 20) == 548
         && revolveRecomputations(400, 50) == 349, "t(400,c) + 1 - 400 = 837, 548, 349");
  expect(revolveForwardSteps(400, 399) == 399 && revolveForwardSteps(400, 400) == 399
         && revolveForwardSteps(400, LLONG_MAX) == 399, "t(N,c) = N - 1 for c >= N - 1");

  // the largest step count: t(N,1) = N(N-1)/2 and t(N,N-1) = N-1, without overflow
  expect(revolveForwardSteps(INT_MAX, 1) == 2305843005992468481LL, "t(2^31-1, 1)");
  expect(revolveForwardSteps(INT_MAX, INT_MAX - 1) == INT_MAX - 1LL, "t(2^31-1, 2^31-2)");
  for (long long c : {2LL, 3LL, 10LL, 1000LL, 65536LL}) {
    const long long t = revolveForwardSteps(INT_MAX, c);
    expect(t >= INT_MAX - 1LL && t <= 2305843005992468481LL, "t(2^31-1, " + std::to_string(c) + ") in range");
  }

  // the same counts as the schedule the store runs
  for (int N = 1; N <= 300; ++N) {
    for (int c = 1; c <= 25; ++c) {
      if (N >= 2 && revolveForwardSteps(N, c) != Revolve::minExtraForwardSteps(N, c)) {
        expect(false, "t(" + std::to_string(N) + "," + std::to_string(c) + ") differs from Revolve::minExtraForwardSteps");
      }
    }
  }
  for (int N : {100000, 1000000}) {
    for (int c : {10, 50}) {
      expect(revolveForwardSteps(N, c) == Revolve::minExtraForwardSteps(N, c),
             "t(" + std::to_string(N) + "," + std::to_string(c) + ") against Revolve::minExtraForwardSteps");
    }
  }

  expect(TwoLevelSchedule::predict(400, 1, 20).recomputed == revolveRecomputations(400, 20), "one segment is RAM Revolve");
  expect(twoLevelLastSegment(400, 19) == 22 && twoLevelLastSegment(20, 3) == 8 && twoLevelLastSegment(7, 7) == 1,
         "the last segment takes the remainder");

  // (a) RAM store-all: exact fit and one byte short
  expectDecision("store-all exact fit", base(402000), CheckpointType::None, 0, 0, 0);
  expectDecision("store-all one byte short", base(401999), CheckpointType::Revolve, 398, 0, revolveRecomputations(400, 398));

  // (d) Revolve with the largest c that fits
  expectDecision("print", base(23000), CheckpointType::Revolve, 20, 0, 548);
  expectDecision("revolve c=20 one byte short", base(22999), CheckpointType::Revolve, 19, 0, 570);
  expectDecision("revolve c=1", base(4000), CheckpointType::Revolve, 1, 0, 79401);
  {
    CheckpointInputs in = base(1000000000);
    in.num_steps = 1;
    in.ram_bytes = 3000;
    expectDecision("N=1 store-all needs only the buffers", in, CheckpointType::None, 0, 0, 0);
    in.ram_bytes = 2999;
    expectThrow<std::runtime_error>("N=1 buffers do not fit", in, {"2999 bytes"});
    in.num_steps = 2;
    in.ram_bytes = 4000;
    expectDecision("N=2 store-all is c=1", in, CheckpointType::None, 0, 0, 0);
  }

  // (e) nothing fits
  expectThrow<std::runtime_error>("c=0 fits", base(3999), {"needs 4000 bytes", "3999 bytes (0.0 MB) are available per rank",
                                                          "RAM store-all needs 402000 bytes"});
  expectThrow<std::runtime_error>("buffers do not fit", base(2999), {"needs 4000 bytes", "2999 bytes"});
  expectThrow<std::runtime_error>("negative budget", base(-5), {"0 bytes (0.0 MB) are available"});

  // (b) disk store-all
  {
    CheckpointInputs in = base(23000);
    in.have_disk = true;
    expectDecision("disk unlimited, times unknown", in, CheckpointType::Disk, 0, 400, 0);
    in.disk_bytes = 400000;
    expectDecision("disk exact fit", in, CheckpointType::Disk, 0, 400, 0);
    in.disk_bytes = 0;
    in.ram_bytes = 3500;
    in.forward_seconds = 1.0;
    in.write_seconds = in.read_seconds = 100.0;
    expectDecision("disk, no Revolve checkpoint fits", in, CheckpointType::Disk, 0, 400, 0);
    in.ram_bytes = 2999;
    expectThrow<std::runtime_error>("disk, buffers do not fit", in, {"2999 bytes"});
  }

  // (b) the I/O rule: N (T_w + T_r) against (t(N,c) + 1 - N) T_f = 548 x 400 at c = 20
  {
    CheckpointInputs in = base(23000);
    in.have_disk = true;
    in.forward_seconds = 400.0;
    in.write_seconds = 500.0;
    in.read_seconds = 48.0;
    expectDecision("I/O equal to re-solves", in, CheckpointType::Revolve, 20, 0, 548);
    in.write_seconds = 499.5;
    expectDecision("I/O just under re-solves", in, CheckpointType::Disk, 0, 400, 0);
    in.forward_seconds = 0.0;
    in.write_seconds = in.read_seconds = 1.0e9;
    expectDecision("forward time unknown", in, CheckpointType::Disk, 0, 400, 0);
    in.forward_seconds = 1.0;
    in.write_seconds = 0.0;
    expectDecision("write time unknown", in, CheckpointType::Disk, 0, 400, 0);
    in.ram_bytes = 402000;
    in.write_seconds = in.read_seconds = 1.0e-6;
    expectDecision("RAM store-all wins before the I/O rule", in, CheckpointType::None, 0, 0, 0);
  }

  // (c) two-level with the best segment count, only when cheaper than RAM Revolve at the same RAM budget
  {
    CheckpointInputs in = base(23000);
    in.have_disk = true;
    in.disk_bytes = 399999;
    expectDecision("disk one state short", in, CheckpointType::TwoLevel, 20, 380, 0);
    in.disk_bytes = 20999;
    // 19 and 20 segments both re-solve 361; the smaller count wins
    expectDecision("two-level D=20", in, CheckpointType::TwoLevel, 20, 19, 361);
    in.disk_bytes = 2000;
    expectDecision("two-level D=2 above RAM Revolve falls to Revolve", in, CheckpointType::Revolve, 20, 0, 548);
    in.disk_bytes = 1999;
    expectDecision("one disk slot falls to Revolve", in, CheckpointType::Revolve, 20, 0, 548);
    in.disk_bytes = 999;
    expectDecision("no disk slot falls to Revolve", in, CheckpointType::Revolve, 20, 0, 548);
    in.disk_bytes = 20000;
    in.ram_bytes = 3999;
    expectThrow<std::runtime_error>("two-level without a RAM checkpoint", in, {"needs 4000 bytes"});
    in.ram_bytes = 23000;
    in.disk_bytes = 20999;
    in.forward_seconds = 1.0;
    in.write_seconds = in.read_seconds = 1.0e9;
    expectDecision("two-level with slow I/O falls to Revolve", in, CheckpointType::Revolve, 20, 0, 548);
    // 361 + 19 x (2.5 + 2.5) = 456 s against 548 s of re-solves
    in.write_seconds = in.read_seconds = 2.5;
    expectDecision("two-level with I/O below the saved re-solves", in, CheckpointType::TwoLevel, 20, 19, 361);
    // 361 + 19 x (5 + 5) = 551 s against 548 s
    in.write_seconds = in.read_seconds = 5.0;
    expectDecision("two-level with I/O above the saved re-solves", in, CheckpointType::Revolve, 20, 0, 548);
    in.ram_bytes = 8000;
    in.forward_seconds = in.write_seconds = in.read_seconds = 0.0;
    expectDecision("two-level c=5 D=20", in, CheckpointType::TwoLevel, 5, 20, 641);
  }

  // explicit types skip the rules but check feasibility
  {
    CheckpointInputs in = base(402000);
    in.type = CheckpointType::None;
    expectDecision("none fits", in, CheckpointType::None, 0, 0, 0);
    in.ram_bytes = 401999;
    expectThrow<std::runtime_error>("none one byte short", in, {"type none", "402000 bytes", "401999 bytes"});

    in = base(23000);
    in.type = CheckpointType::Revolve;
    expectDecision("revolve auto c", in, CheckpointType::Revolve, 20, 0, 548);
    in.ram_bytes = 1000000000;
    expectDecision("revolve auto c, store-all fits", in, CheckpointType::Revolve, 399, 0, 0);
    for (long long c : {399LL, 400LL, 401LL, 1000000000000LL}) {
      in.num_checkpoints = c;
      expectDecision("revolve c=" + std::to_string(c) + " >= N - 1", in, CheckpointType::Revolve, 399, 0, 0);
    }
    in.ram_bytes = 23000;
    in.num_checkpoints = 20;
    expectDecision("revolve c=20 exact fit", in, CheckpointType::Revolve, 20, 0, 548);
    in.num_checkpoints = 21;
    expectThrow<std::runtime_error>("revolve c=21 one state short", in, {"type revolve", "24000 bytes", "room for 20"});
    in.num_checkpoints = 0;
    in.ram_bytes = 3999;
    expectThrow<std::runtime_error>("revolve auto c, nothing fits", in, {"type revolve", "4000 bytes", "room for 0"});

    in = base(3000);
    in.type = CheckpointType::Disk;
    expectThrow<std::runtime_error>("disk without a directory", in, {"type disk needs a disk directory"});
    in.have_disk = true;
    expectDecision("disk unlimited", in, CheckpointType::Disk, 0, 400, 0);
    in.disk_bytes = 399999;
    expectThrow<std::runtime_error>("disk one state short", in, {"type disk", "400000 bytes", "399999 bytes"});
    in.disk_bytes = 0;
    in.ram_bytes = 2999;
    expectThrow<std::runtime_error>("disk, buffers do not fit", in, {"3000 bytes", "2999 bytes"});
    in.ram_bytes = 1000000000;
    in.forward_seconds = in.write_seconds = in.read_seconds = 1.0;
    expectDecision("disk although store-all fits", in, CheckpointType::Disk, 0, 400, 0);

    in = base(23000);
    in.type = CheckpointType::TwoLevel;
    expectThrow<std::runtime_error>("two-level without a directory", in, {"type two-level needs a disk directory"});
    in.have_disk = true;
    in.disk_bytes = 999;
    expectThrow<std::runtime_error>("two-level without a disk slot", in, {"at least one state", "999 bytes"});
    in.disk_bytes = 0;
    expectDecision("two-level, unlimited disk", in, CheckpointType::TwoLevel, 20, 380, 0);
    in.disk_bytes = 1000;
    expectDecision("two-level, one segment", in, CheckpointType::TwoLevel, 20, 1, 548);
    in.disk_bytes = 20000;
    in.num_checkpoints = 3;
    in.ram_bytes = 6000;
    expectDecision("two-level D=20 c=3", in, CheckpointType::TwoLevel, 3, 20, 881);
    in.ram_bytes = 5999;
    expectThrow<std::runtime_error>("two-level c=3 one byte short", in, {"type two-level", "6000 bytes", "5999 bytes"});

    // N = 20, D = 3, c = 2 and N = 100, D = 5, c = 5: D segments beat fewer segments and plain Revolve
    in = base(1000000);
    in.type = CheckpointType::TwoLevel;
    in.have_disk = true;
    in.num_steps = 20;
    in.disk_bytes = 3500;
    in.num_checkpoints = 2;
    expectDecision("two-level N=20 D=3 c=2", in, CheckpointType::TwoLevel, 2, 3, 23);
    in.num_steps = 100;
    in.disk_bytes = 5500;
    in.num_checkpoints = 5;
    expectDecision("two-level N=100 D=5 c=5", in, CheckpointType::TwoLevel, 5, 5, 146);
  }

  // auto with an explicit c uses it wherever a Revolve schedule is picked
  {
    CheckpointInputs in = base(23000);
    in.num_checkpoints = 5;
    expectDecision("auto, c=5", in, CheckpointType::Revolve, 5, 0, revolveRecomputations(400, 5));
    in.num_checkpoints = 30;
    expectThrow<std::runtime_error>("auto, c=30 does not fit", in, {"Revolve with 30 checkpoint(s) needs 33000 bytes"});
    in.ram_bytes = 404000;
    expectDecision("auto, c=30, store-all fits", in, CheckpointType::None, 0, 0, 0);
  }

  // invalid inputs
  {
    CheckpointInputs in = base(23000);
    in.num_steps = 0;
    expectThrow<std::invalid_argument>("N=0", in, {"step count 0"});
    in.num_steps = static_cast<long long>(INT_MAX) + 1;
    expectThrow<std::invalid_argument>("N=2^31", in, {"step count"});
    in = base(23000);
    in.state_bytes = 0;
    expectThrow<std::invalid_argument>("S=0", in, {"0 bytes"});
    in = base(23000);
    in.forward_seconds = -1.0;
    expectThrow<std::invalid_argument>("negative time", in, {">= 0"});
    in.forward_seconds = std::nan("");
    expectThrow<std::invalid_argument>("NaN time", in, {">= 0"});
    in = base(23000);
    in.num_checkpoints = -1;
    expectThrow<std::invalid_argument>("c=-1", in, {"negative"});
    in.num_checkpoints = 5;
    in.type = CheckpointType::None;
    expectThrow<std::invalid_argument>("none with c", in, {"type none"});
    in.type = CheckpointType::Disk;
    expectThrow<std::invalid_argument>("disk with c", in, {"type disk"});
    for (CheckpointType t : {CheckpointType::None, CheckpointType::Revolve, CheckpointType::Disk,
                             CheckpointType::TwoLevel, CheckpointType::Auto}) {
      expect(checkpointTypeFromName(checkpointTypeName(t)) == t, std::string("type name ") + checkpointTypeName(t));
    }
    bool threw = false;
    try {
      checkpointTypeFromName("store-all");
    }
    catch (const std::invalid_argument &) {
      threw = true;
    }
    expect(threw, "unknown type name throws");
  }

  // sizes that overflow 64 bits saturate instead of wrapping
  {
    CheckpointInputs in = base(LLONG_MAX);
    in.num_steps = INT_MAX;
    in.state_bytes = 1ULL << 40;
    const CheckpointDecision d = chooseCheckpointing(in);
    expect(d.mode == CheckpointType::Revolve && d.checkpoints == 8388607, "2^31-1 steps of 2^40 bytes: c = 8388607");
    in.num_steps = 400;
    in.state_bytes = 1ULL << 62;
    const CheckpointDecision e = chooseCheckpointing(in);
    expect(e.mode == CheckpointType::Revolve && e.checkpoints == 1, "states of 2^62 bytes: c = 1");
    in.have_disk = true;
    in.disk_bytes = UINT64_MAX;
    const CheckpointDecision f = chooseCheckpointing(in);
    expect(f.mode == CheckpointType::TwoLevel && f.disk_slots == 3, "states of 2^62 bytes: 3 disk slots");
  }

  if (failures == 0) {
    std::cout << "PASS: checkpoint chooser" << std::endl;
  }
  return failures == 0 ? 0 : 1;
}
