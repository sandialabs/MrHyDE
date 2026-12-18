/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for
 large-scale multiphysics and multiscale systems.

 Questions? Contact Tim Wildey (tmwilde@sandia.gov)
************************************************************************/

#ifndef MRHYDE_CHECKPOINT_CHOOSER_H
#define MRHYDE_CHECKPOINT_CHOOSER_H

#include "twoLevelSchedule.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

namespace MrHyDE {

  enum class CheckpointType { None, Revolve, Disk, TwoLevel, Auto };

  inline const char * checkpointTypeName(const CheckpointType type) {
    switch (type) {
      case CheckpointType::None: return "none";
      case CheckpointType::Revolve: return "revolve";
      case CheckpointType::Disk: return "disk";
      case CheckpointType::TwoLevel: return "two-level";
      case CheckpointType::Auto: return "auto";
    }
    return "unknown";
  }

  inline CheckpointType checkpointTypeFromName(const std::string & name) {
    for (CheckpointType t : {CheckpointType::None, CheckpointType::Revolve, CheckpointType::Disk,
                             CheckpointType::TwoLevel, CheckpointType::Auto}) {
      if (name == checkpointTypeName(t)) {
        return t;
      }
    }
    throw std::invalid_argument("Error: Solver: Trajectory checkpointing: type '" + name
                                + "' is not one of none, revolve, disk, two-level, auto.");
  }

  // Every rank must pass the same values (sizes and times max-reduced, budgets min-reduced) so all decide or throw alike.
  struct CheckpointInputs {
    long long num_steps = 0;
    std::uint64_t state_bytes = 0;            // one state on the largest rank
    long long ram_bytes = 0;                  // per-rank budget minus what stays allocated; may be negative
    std::uint64_t store_extra_bytes = 0;      // RAM the store holds besides its checkpoints
    bool have_disk = false;
    std::uint64_t disk_bytes = 0;             // per rank; 0 = unlimited
    double forward_seconds = 0.0;             // per step; 0 = not measured
    double write_seconds = 0.0;               // per state; 0 = not measured
    double read_seconds = 0.0;                // per state; 0 = not measured
    CheckpointType type = CheckpointType::Auto;
    long long num_checkpoints = 0;            // 0 = auto
  };

  struct CheckpointDecision {
    CheckpointType mode = CheckpointType::None;
    long long checkpoints = 0;                // passed to the store, which holds min(c, segment length - 1)
    long long disk_slots = 0;
    long long recomputations = 0;             // forward re-solves per reverse sweep after a recorded forward sweep
    std::uint64_t ram_bytes = 0;              // per rank, store buffers included
    std::uint64_t disk_bytes = 0;             // per rank
    std::string text;
  };

  inline std::uint64_t checkpointAddBytes(const std::uint64_t a, const std::uint64_t b) {
    return (a > UINT64_MAX - b) ? UINT64_MAX : a + b;
  }

  inline std::uint64_t checkpointMulBytes(const std::uint64_t a, const std::uint64_t b) {
    return (b != 0 && a > UINT64_MAX / b) ? UINT64_MAX : a*b;
  }

  inline std::string checkpointMB(const std::uint64_t bytes) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.1f", static_cast<double>(bytes)/1048576.0);
    return buf;
  }

  inline std::string checkpointBytes(const std::uint64_t bytes) {
    return std::to_string(bytes) + " bytes (" + checkpointMB(bytes) + " MB)";
  }

  // t(N,c) = rN - C(c+r,c+1), r the smallest integer with C(c+r,c) >= N: Revolve's forward steps to reverse N steps.
  inline long long revolveForwardSteps(const long long N, const long long c) {
    if (N < 1 || N > INT_MAX) {
      throw std::invalid_argument("revolveForwardSteps: the step count " + std::to_string(N)
                                  + " is outside [1, " + std::to_string(INT_MAX) + "].");
    }
    if (N == 1) {
      return 0;
    }
    if (c < 1) {
      throw std::invalid_argument("revolveForwardSteps: " + std::to_string(N) + " steps need at least 1 checkpoint.");
    }
    // t(N,c) = N - 1 for c >= N - 1; with c <= N - 1 every product below stays under N^2 < 2^62
    const long long s = std::min(c, N - 1);
    // c = 1 needs r = N - 1, so skip the O(N) loop
    if (s == 1) {
      return N*(N - 1)/2;
    }
    long long r = 0, binom = 1;
    while (binom < N) {
      ++r;
      binom = binom*(s + r)/r;
    }
    return r*N - binom*r/(s + 1);
  }

  inline long long revolveRecomputations(const long long N, const long long c) {
    return (N >= 2) ? revolveForwardSteps(N, c) - (N - 1) : 0;
  }

  // Steps in the last of TwoLevelSchedule's D segments, which is the longest.
  inline long long twoLevelLastSegment(const long long N, const long long D) {
    return N - (D - 1)*(N/D);
  }

  inline CheckpointDecision chooseCheckpointing(const CheckpointInputs & in) {

    const std::string where = "Error: Solver: Trajectory checkpointing: ";
    const long long N = in.num_steps;
    if (N < 1 || N > INT_MAX) {
      throw std::invalid_argument(where + "the step count " + std::to_string(N) + " is outside [1, "
                                  + std::to_string(INT_MAX) + "].");
    }
    if (in.state_bytes == 0) {
      throw std::invalid_argument(where + "the state size is 0 bytes.");
    }
    for (double t : {in.forward_seconds, in.write_seconds, in.read_seconds}) {
      if (!(t >= 0.0) || !std::isfinite(t)) {
        throw std::invalid_argument(where + "step and I/O times must be finite and >= 0 (0 = not measured).");
      }
    }
    if (in.num_checkpoints < 0) {
      throw std::invalid_argument(where + "number of checkpoints " + std::to_string(in.num_checkpoints)
                                  + " is negative; give an integer of at least 1 or auto.");
    }
    const bool explicit_c = (in.num_checkpoints > 0);
    if (explicit_c && (in.type == CheckpointType::None || in.type == CheckpointType::Disk)) {
      throw std::invalid_argument(where + "type " + checkpointTypeName(in.type)
                                  + " keeps every state; 'number of checkpoints' applies to revolve, two-level and auto.");
    }

    const std::uint64_t S = in.state_bytes, E = in.store_extra_bytes;
    const std::uint64_t R = (in.ram_bytes > 0) ? static_cast<std::uint64_t>(in.ram_bytes) : 0;
    // store-all is Revolve with c = N - 1 in RAM, or u_0..u_{N-1} on disk; either way u_N stays in a buffer
    const std::uint64_t states = static_cast<std::uint64_t>(N);
    const std::uint64_t store_all_ram = checkpointAddBytes(checkpointMulBytes(states - 1, S), E);
    const std::uint64_t store_all_disk = checkpointMulBytes(states, S);
    const bool disk_unlimited = in.have_disk && in.disk_bytes == 0;
    const std::uint64_t disk_states = !in.have_disk ? 0 : (disk_unlimited ? UINT64_MAX : in.disk_bytes/S);

    // RAM checkpoints that fit beside the buffers, or -1 when the buffers alone do not
    const long long c_fit = (R >= E) ? static_cast<long long>(std::min<std::uint64_t>((R - E)/S, LLONG_MAX)) : -1;

    auto heldRam = [&](const long long c, const long long longest) {
      const long long held = std::min(c, longest - 1);
      return checkpointAddBytes(checkpointMulBytes(static_cast<std::uint64_t>(held), S), E);
    };

    // c for one Revolve reversal of 'longest' steps: the deck's, else the largest that fits; false when it does not fit
    auto pickC = [&](const long long longest, long long & c) {
      if (longest <= 1) {
        c = 1;
      }
      else if (explicit_c) {
        c = std::min(in.num_checkpoints, longest - 1);
      }
      else {
        c = std::min(c_fit, longest - 1);
        if (c < 1) {
          return false;
        }
      }
      return heldRam(c, longest) <= R;
    };

    CheckpointDecision d;
    std::string reason = "requested";

    auto finish = [&](const CheckpointType mode, const long long c, const long long slots) {
      d.mode = mode;
      d.checkpoints = c;
      d.disk_slots = slots;
      if (mode == CheckpointType::None) {
        d.recomputations = 0;
        d.ram_bytes = store_all_ram;
      }
      else if (mode == CheckpointType::Disk) {
        d.recomputations = 0;
        d.ram_bytes = E;
        d.disk_bytes = store_all_disk;
      }
      else if (mode == CheckpointType::Revolve) {
        d.recomputations = revolveRecomputations(N, c);
        d.ram_bytes = heldRam(c, N);
      }
      else {
        d.recomputations = TwoLevelSchedule::predict(static_cast<int>(N), static_cast<int>(slots), static_cast<int>(c)).recomputed;
        d.ram_bytes = heldRam(c, twoLevelLastSegment(N, slots));
        d.disk_bytes = checkpointMulBytes(static_cast<std::uint64_t>(slots), S);
      }
      const std::string disk = !in.have_disk ? "no disk directory"
                               : "disk " + checkpointMB(d.disk_bytes) + " MB of "
                                 + (disk_unlimited ? std::string("unlimited") : checkpointMB(in.disk_bytes) + " MB") + " per rank";
      d.text = std::string("**** Trajectory checkpointing choice: ") + checkpointTypeName(mode)
               + ", steps " + std::to_string(N) + ", checkpoints " + std::to_string(c)
               + ", disk slots " + std::to_string(slots) + ", predicted re-solves " + std::to_string(d.recomputations)
               + ", RAM " + checkpointMB(d.ram_bytes) + " of " + checkpointMB(R) + " MB per rank, " + disk
               + ", state " + checkpointMB(S) + " MB (" + reason + ")";
      return d;
    };

    const std::string revolve_short = "Revolve with " + std::to_string(explicit_c ? in.num_checkpoints : 1)
                                      + " checkpoint(s) needs " + checkpointBytes(heldRam(explicit_c ? in.num_checkpoints : 1, N))
                                      + " per rank";
    const std::string have = checkpointBytes(R) + " are available per rank after what stays allocated";
    const bool timed = in.forward_seconds > 0.0 && in.write_seconds > 0.0 && in.read_seconds > 0.0;

    // Seconds when every time is measured, else re-solves alone: S disk segments cost their re-solves plus S writes and reads.
    auto twoLevelCost = [&](const long long segments, const long long c) {
      const double resolves = static_cast<double>(TwoLevelSchedule::predict(static_cast<int>(N), static_cast<int>(segments),
                                                                            static_cast<int>(c)).recomputed);
      return timed ? resolves*in.forward_seconds + segments*(in.write_seconds + in.read_seconds) : resolves;
    };

    // The segment count in [lo, D] with the lowest cost whose RAM checkpoints fit; false when none fits.
    auto bestSegments = [&](const long long lo, const long long D, long long & best_s, long long & best_c) {
      bool found = false;
      double best = 0.0;
      for (long long seg = lo; seg <= D; ++seg) {
        long long c = 0;
        if (!pickC(twoLevelLastSegment(N, seg), c)) {
          continue;
        }
        const double cost = twoLevelCost(seg, c);
        if (!found || cost < best) {
          found = true;
          best = cost;
          best_s = seg;
          best_c = c;
        }
      }
      return found;
    };

    if (in.type == CheckpointType::None) {
      if (store_all_ram > R) {
        throw std::runtime_error(where + "type none keeps all " + std::to_string(states + 1) + " states in RAM and needs "
                                 + checkpointBytes(store_all_ram) + " per rank; " + have + ".");
      }
      return finish(CheckpointType::None, 0, 0);
    }

    if (in.type == CheckpointType::Revolve) {
      long long c = 0;
      if (!pickC(N, c)) {
        throw std::runtime_error(where + "type revolve: " + revolve_short + "; " + have + " (room for "
                                 + std::to_string(std::max(c_fit, 0LL)) + " checkpoints).");
      }
      return finish(CheckpointType::Revolve, c, 0);
    }

    if (in.type == CheckpointType::Disk || in.type == CheckpointType::TwoLevel) {
      if (!in.have_disk) {
        throw std::runtime_error(where + "type " + checkpointTypeName(in.type) + " needs a disk directory.");
      }
      if (E > R) {
        throw std::runtime_error(where + "type " + checkpointTypeName(in.type) + " needs " + checkpointBytes(E)
                                 + " of RAM buffers per rank; " + have + ".");
      }
    }

    if (in.type == CheckpointType::Disk) {
      if (disk_states < states) {
        throw std::runtime_error(where + "type disk keeps all " + std::to_string(states) + " states on disk and needs "
                                 + checkpointBytes(store_all_disk) + " of disk per rank; the disk budget is "
                                 + checkpointBytes(in.disk_bytes) + ".");
      }
      return finish(CheckpointType::Disk, 0, N);
    }

    if (in.type == CheckpointType::TwoLevel) {
      const long long D = static_cast<long long>(std::min<std::uint64_t>(disk_states, static_cast<std::uint64_t>(N)));
      if (D < 1) {
        throw std::runtime_error(where + "type two-level needs disk room for at least one state of "
                                 + checkpointBytes(S) + " per rank; the disk budget is " + checkpointBytes(in.disk_bytes) + ".");
      }
      long long seg = 0, c = 0;
      if (!bestSegments(1, D, seg, c)) {
        const long long longest = twoLevelLastSegment(N, D);
        throw std::runtime_error(where + "type two-level with " + std::to_string(D) + " disk segments: "
                                 + std::to_string(explicit_c ? std::min(in.num_checkpoints, longest - 1) : 1LL)
                                 + " RAM checkpoint(s) need " + checkpointBytes(heldRam(explicit_c ? in.num_checkpoints : 1, longest))
                                 + " per rank; " + have + ".");
      }
      reason = "requested, best of 1 to " + std::to_string(D) + " disk segments";
      return finish(CheckpointType::TwoLevel, c, seg);
    }

    // auto: (a) RAM store-all, (b) disk store-all unless Revolve is no slower, (c) two-level, (d) RAM Revolve
    if (store_all_ram <= R) {
      reason = "auto: RAM store-all fits";
      return finish(CheckpointType::None, 0, 0);
    }
    const std::string ram_short = "auto: RAM store-all needs " + checkpointMB(store_all_ram) + " MB";

    long long c_ram = 0;
    const bool revolve_fits = pickC(N, c_ram);

    if (in.have_disk && disk_states >= states && E <= R) {
      if (!timed || !revolve_fits) {
        reason = ram_short + (timed ? "; no Revolve checkpoint fits" : "; step and I/O times not measured");
        return finish(CheckpointType::Disk, 0, N);
      }
      // per forward-backward pair: disk costs N (T_w + T_r), Revolve (t(N,c) + 1 - N) T_f
      const double io = in.write_seconds + in.read_seconds;
      const long long extra = revolveRecomputations(N, c_ram);
      char buf[160];
      std::snprintf(buf, sizeof(buf), "; I/O %.3g s per step against %.3g s of re-solves per step",
                    io, static_cast<double>(extra)*in.forward_seconds/static_cast<double>(N));
      reason = ram_short + buf;
      if (static_cast<double>(N)*io >= static_cast<double>(extra)*in.forward_seconds) {
        return finish(CheckpointType::Revolve, c_ram, 0);
      }
      return finish(CheckpointType::Disk, 0, N);
    }

    // a single disk segment would be RAM Revolve plus a disk write, so two-level starts at two
    const long long D = static_cast<long long>(std::min<std::uint64_t>(disk_states, static_cast<std::uint64_t>(N)));
    long long seg = 0, c_two = 0;
    if (in.have_disk && D >= 2 && bestSegments(2, D, seg, c_two)) {
      const double two_cost = twoLevelCost(seg, c_two);
      const double ram_cost = !revolve_fits ? 0.0
                              : static_cast<double>(revolveRecomputations(N, c_ram))*(timed ? in.forward_seconds : 1.0);
      if (!revolve_fits || two_cost < ram_cost) {
        char buf[200];
        std::snprintf(buf, sizeof(buf), "; disk holds %lld of %lld states; %lld segments cost %.4g %s against %.4g for Revolve",
                      D, static_cast<long long>(states), seg, two_cost, timed ? "s" : "re-solves", ram_cost);
        reason = ram_short + buf;
        return finish(CheckpointType::TwoLevel, c_two, seg);
      }
    }

    if (revolve_fits) {
      reason = ram_short + (in.have_disk ? "; disk holds " + std::to_string(D) + " of " + std::to_string(states) + " states"
                                         : std::string());
      return finish(CheckpointType::Revolve, c_ram, 0);
    }

    throw std::runtime_error(where + "no trajectory storage fits: " + revolve_short + " and RAM store-all needs "
                             + checkpointBytes(store_all_ram) + "; " + have
                             + ". Raise 'memory budget per rank' or 'memory fraction', or run on more ranks.");
  }

}

#endif
