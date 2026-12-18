/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for
 large-scale multiphysics and multiscale systems.

 Questions? Contact Tim Wildey (tmwilde@sandia.gov)
************************************************************************/

#ifndef MRHYDE_TWO_LEVEL_SCHEDULE_H
#define MRHYDE_TWO_LEVEL_SCHEDULE_H

#include "revolve.hpp"

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>

namespace MrHyDE {

  // The driver holds cur, starting as u_0, and keep. Actions before the first Reverse run inside the recorded
  // forward sweep, which goes on to u_N, the first keep; after a Reverse, a Restore or DiskRead refills cur.
  enum class TwoLevelActionType {
    DiskWrite,  // disk[slot] := cur = u_step
    DiskRead,   // cur := disk[slot] = u_step
    Advance,    // cur: u_step -> u_to
    Store,      // ram[slot] := cur = u_step
    Restore,    // cur := ram[slot] = u_step
    Reverse,    // adjoint step 'step' from keep = u_step and cur = u_{step-1}; then keep := cur
    Terminate
  };

  struct TwoLevelAction {
    TwoLevelActionType type;
    int slot;
    int step;
    int to;
  };

  struct TwoLevelCost {
    long recomputed;  // forward steps beyond the recorded sweep's N
    int disk_slots;
    int ram_slots;    // checkpoints only; the driver also holds cur and keep
  };

  // Reverses N steps with D disk and c RAM checkpoints: the recorded sweep writes the start of each of
  // min(D, N) equal segments to disk, and each segment is reversed, last first, with Revolve(L, c).
  class TwoLevelSchedule {

  public:

    TwoLevelSchedule(const int num_steps, const int disk_checkpoints, const int ram_checkpoints)
      : N_(num_steps), D_(disk_checkpoints), c_(ram_checkpoints) {
      validate(N_, D_, c_);
      S_ = numSegments(N_, D_);
      L_ = N_/S_;
      if (D_ == 0) {
        phase_ = Phase::Segment;
        revolve_.reset(new Revolve(N_, c_));
      }
    }

    int numSteps() const { return N_; }
    int numSegments() const { return S_; }
    int segmentStart(const int i) const { return i*L_; }
    int segmentLength(const int i) const { return (i < S_ - 1) ? L_ : N_ - (S_ - 1)*L_; }
    TwoLevelCost cost() const { return predict(N_, D_, c_); }

    TwoLevelAction next() {
      if (phase_ == Phase::Disk) {
        const int start = segmentStart(seg_);
        if (!wrote_start_) {
          wrote_start_ = true;
          return {TwoLevelActionType::DiskWrite, seg_, start, -1};
        }
        if (seg_ < S_ - 1) {
          ++seg_;
          wrote_start_ = false;
          return {TwoLevelActionType::Advance, -1, start, segmentStart(seg_)};
        }
        phase_ = Phase::Segment;
        revolve_.reset(new Revolve(segmentLength(seg_), c_));
      }

      if (phase_ == Phase::Segment) {
        const int base = segmentStart(seg_);
        const int from = base + revolve_->getRangeStart();
        const RevolveAction a = revolve_->next();
        const int at = base + revolve_->getRangeStart();
        const int slot = revolve_->getNumCheckpointsStored() - 1;
        switch (a) {
          case RevolveAction::Advance:
            return {TwoLevelActionType::Advance, -1, from, at};
          case RevolveAction::Store:
            return {TwoLevelActionType::Store, slot, at, -1};
          case RevolveAction::Restore:
            return {TwoLevelActionType::Restore, slot, at, -1};
          case RevolveAction::FirstReverse:
          case RevolveAction::Reverse:
            return {TwoLevelActionType::Reverse, -1, at + 1, -1};
          case RevolveAction::Terminate:
            if (seg_ == 0) {
              phase_ = Phase::Done;
              revolve_.reset();
              break;
            }
            --seg_;
            revolve_.reset(new Revolve(segmentLength(seg_), c_));
            return {TwoLevelActionType::DiskRead, seg_, segmentStart(seg_), -1};
          default:
            throw std::logic_error("TwoLevelSchedule: Revolve(" + std::to_string(segmentLength(seg_)) + ", "
                                   + std::to_string(c_) + ") of segment " + std::to_string(seg_)
                                   + " failed with status " + std::to_string(revolve_->getStatus()) + ".");
        }
      }
      return {TwoLevelActionType::Terminate, -1, -1, -1};
    }

    // The last segment's first Revolve sweep runs inside the recorded sweep; every other segment recomputes its own.
    static TwoLevelCost predict(const int num_steps, const int disk_checkpoints, const int ram_checkpoints) {
      validate(num_steps, disk_checkpoints, ram_checkpoints);
      const int S = numSegments(num_steps, disk_checkpoints);
      const int L = num_steps/S;
      const int L_last = num_steps - (S - 1)*L;
      TwoLevelCost cost;
      cost.recomputed = (S - 1)*Revolve::minExtraForwardSteps(L, ram_checkpoints)
                        + Revolve::minExtraForwardSteps(L_last, ram_checkpoints) - (L_last - 1);
      cost.disk_slots = (disk_checkpoints == 0) ? 0 : S;
      cost.ram_slots = std::min(ram_checkpoints, L_last - 1);
      return cost;
    }

  private:

    enum class Phase { Disk, Segment, Done };

    static int numSegments(const int num_steps, const int disk_checkpoints) {
      return (disk_checkpoints == 0) ? 1 : std::min(disk_checkpoints, num_steps);
    }

    static void validate(const int num_steps, const int disk_checkpoints, const int ram_checkpoints) {
      if (num_steps < 1 || disk_checkpoints < 0 || ram_checkpoints < 1) {
        throw std::invalid_argument("TwoLevelSchedule: needs N >= 1 steps, D >= 0 disk and c >= 1 RAM checkpoints,"
                                    " not N = " + std::to_string(num_steps) + ", D = "
                                    + std::to_string(disk_checkpoints) + ", c = " + std::to_string(ram_checkpoints)
                                    + ".");
      }
    }

    int N_, D_, c_, S_ = 1, L_ = 1;
    int seg_ = 0;
    bool wrote_start_ = false;
    Phase phase_ = Phase::Disk;
    std::unique_ptr<Revolve> revolve_;
  };

}

#endif
