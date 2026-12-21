/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for
 large-scale multiphysics and multiscale systems.

 Questions? Contact Tim Wildey (tmwilde@sandia.gov)
************************************************************************/

#ifndef MRHYDE_REVOLVE_TRAJECTORY_H
#define MRHYDE_REVOLVE_TRAJECTORY_H

#include "revolve.hpp"
#include "twoLevelSchedule.hpp"

#include <algorithm>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace MrHyDE {

  // Recomputes u_j from u_{j-1} in place; begin and end bracket each run of recomputed steps.
  template<class V>
  struct TrajectoryStepper {
    std::function<void()> begin;
    std::function<void(V & u, const int j, const double t_prev, const double dt)> step;
    std::function<void()> end;
  };

  // One forward trajectory reversed with Revolve, over D disk segments when D > 0 (TwoLevelSchedule, which is plain
  // Revolve at D = 0); the recorded forward sweep is the schedule's first sweep.
  template<class V>
  class RevolveTrajectory {

  public:

    // 'make' builds checkpoints and buffers, 'make_work' the vectors handed to the stepper and to the caller.
    RevolveTrajectory(std::function<V()> make, std::function<void(V &, const V &)> copy,
                      std::function<V()> make_work = nullptr)
      : make_(make), make_work_(make_work ? make_work : make), copy_(copy) {}

    void setDisk(std::function<void(const int, const V &)> write, std::function<void(const int, V &)> read) {
      disk_write_ = write;
      disk_read_ = read;
    }

    void begin(const int num_steps, const int num_checkpoints, const int disk_checkpoints = 0) {
      if (num_steps < 0) {
        throw std::invalid_argument("RevolveTrajectory: negative step count.");
      }
      if (num_checkpoints < 1) {
        throw std::invalid_argument("RevolveTrajectory: number of checkpoints must be at least 1.");
      }
      if (disk_checkpoints < 0 || (disk_checkpoints > 0 && (!disk_write_ || !disk_read_))) {
        throw std::invalid_argument("RevolveTrajectory: disk checkpoints need D >= 0 and setDisk.");
      }
      N_ = num_steps;
      c_ = 0;
      D_ = 0;
      c_sched_ = std::max(1, std::min(num_checkpoints, N_ - 1));
      d_sched_ = disk_checkpoints;
      recorded_ = 0;
      times_.assign(N_ + 1, 0.0);
      dts_.assign(N_ + 1, 0.0);
      first_slot_.assign(N_ + 1, -1);
      disk_slot_.assign(N_ + 1, -1);
      last_store_ = 0;
      last_start_ = 0;
      last_disk_slot_ = -1;
      next_k_ = -1;
      reversed_ = false;
      resolves_ = 0;
      predicted_ = 0;
      max_stored_ = 0;
      schedule_.reset();
      if (N_ >= 2) {
        const TwoLevelCost cost = TwoLevelSchedule::predict(N_, d_sched_, c_sched_);
        c_ = cost.ram_slots;
        D_ = cost.disk_slots;
        this->planFirstSweep();
      }
      while (static_cast<int>(slots_.size()) < c_) {
        slots_.push_back(make_());
      }
      slots_.erase(slots_.begin() + c_, slots_.end());
      if (!have_buffers_) {
        buf_[0] = make_();
        buf_[1] = make_();
        work_[0] = make_work_();
        work_[1] = make_work_();
        have_buffers_ = true;
      }
    }

    void record(const int k, const V & u, const double t, const double dt) {
      if (k > N_) {
        throw std::runtime_error("RevolveTrajectory: the forward sweep reached step " + std::to_string(k)
                                 + " of a schedule planned for " + std::to_string(N_) + " steps.");
      }
      if (k != recorded_) {
        throw std::runtime_error("RevolveTrajectory: recorded step " + std::to_string(k) + ", expected step "
                                 + std::to_string(recorded_) + " of " + std::to_string(N_) + ".");
      }
      times_[k] = t;
      dts_[k] = dt;
      if (disk_slot_[k] >= 0) {
        disk_write_(disk_slot_[k], u);
      }
      if (first_slot_[k] >= 0) {
        copy_(slots_[first_slot_[k]], u);
      }
      if (k == N_ - 1) {
        copy_(buf_[0], u);
      }
      if (k == N_) {
        copy_(buf_[1], u);
      }
      ++recorded_;
    }

    int numRecordedSteps() const { return recorded_ - 1; }
    int numSteps() const { return N_; }
    int numCheckpoints() const { return c_; }
    int numDiskSlots() const { return D_; }
    int numSlotsAllocated() const { return static_cast<int>(slots_.size()); }
    bool haveBuffers() const { return have_buffers_; }
    long resolves() const { return resolves_; }
    long predictedResolves() const { return predicted_; }
    int maxCheckpointsHeld() const { return max_stored_; }

    // recorded time of step k, 0 <= k <= N
    double time(const int k) const { return times_.at(k); }

    // Reverse step k (N down to 1, once each): u_k, u_{k-1} and t_{k-1}. Valid until the next call.
    void fetch(const int k, TrajectoryStepper<V> & stepper, V & u_k, V & u_km1, double & t_km1) {
      if (recorded_ != N_ + 1) {
        throw std::runtime_error("RevolveTrajectory: the forward sweep recorded " + std::to_string(recorded_ - 1)
                                 + " steps, the schedule was planned for " + std::to_string(N_) + ".");
      }
      if (k == N_ && k >= 1) {
        resolves_ = 0;
        predicted_ = (N_ >= 2) ? TwoLevelSchedule::predict(N_, d_sched_, c_sched_).recomputed : 0;
        if (reversed_ && N_ >= 2) {
          this->replayFirstSweep(stepper);
        }
        reversed_ = true;
        copy_(work_[0], buf_[1]);
        copy_(work_[1], buf_[0]);
        carried_ = &work_[1];
        next_k_ = N_ - 1;
        u_k = work_[0];
        u_km1 = work_[1];
        t_km1 = times_[N_ - 1];
        return;
      }
      if (k != next_k_ || k < 1) {
        throw std::runtime_error("RevolveTrajectory: reverse step " + std::to_string(k) + " requested, expected step "
                                 + std::to_string(next_k_) + " (steps reverse from N to 1, once each).");
      }

      std::vector<TwoLevelAction> actions;
      while (true) {
        const TwoLevelAction a = schedule_->next();
        if (a.type == TwoLevelActionType::Reverse && a.step == k) {
          break;
        }
        if (a.type == TwoLevelActionType::Reverse || a.type == TwoLevelActionType::Terminate ||
            a.type == TwoLevelActionType::DiskWrite) {
          throw std::runtime_error("RevolveTrajectory: schedule out of step at reverse step " + std::to_string(k) + ".");
        }
        if (a.type == TwoLevelActionType::Store) {
          max_stored_ = std::max(max_stored_, a.slot + 1);
        }
        actions.push_back(a);
      }

      V & run = (carried_ == &work_[0]) ? work_[1] : work_[0];
      this->execute(actions, run, stepper);

      u_k = *carried_;
      u_km1 = run;
      t_km1 = times_[k - 1];
      carried_ = &run;
      next_k_ = k - 1;

      if (k == 1 && schedule_->next().type != TwoLevelActionType::Terminate) {
        throw std::runtime_error("RevolveTrajectory: schedule did not terminate after reverse step 1.");
      }
    }

  private:

    void planFirstSweep() {
      schedule_.reset(new TwoLevelSchedule(N_, d_sched_, c_sched_));
      int at = 0;
      while (true) {
        const TwoLevelAction a = schedule_->next();
        if (a.type == TwoLevelActionType::DiskWrite && a.step == at) {
          disk_slot_[at] = a.slot;
          last_start_ = at;
          last_disk_slot_ = a.slot;
        }
        else if (a.type == TwoLevelActionType::Store && a.step == at) {
          first_slot_[at] = a.slot;
          last_store_ = at;
          max_stored_ = std::max(max_stored_, a.slot + 1);
        }
        else if (a.type == TwoLevelActionType::Advance && a.step == at && a.to > at) {
          at = a.to;
        }
        else if (a.type == TwoLevelActionType::Reverse && a.step == N_ && at == N_ - 1) {
          break;
        }
        else {
          throw std::runtime_error("RevolveTrajectory: unexpected action in the first sweep of the schedule for N = "
                                   + std::to_string(N_) + ", D = " + std::to_string(d_sched_) + ", c = "
                                   + std::to_string(c_sched_) + ".");
        }
      }
      last_store_ = std::max(last_store_, last_start_);
    }

    // A second reverse sweep without a new forward one: the last segment's start is in RAM slot 0 (D = 0) or on
    // disk, and the buffers still hold u_{N-1} and u_N, so only the last segment's first sweep is redone.
    void replayFirstSweep(TrajectoryStepper<V> & stepper) {
      this->planFirstSweep();
      std::vector<TwoLevelAction> actions;
      if (last_disk_slot_ < 0) {
        actions.push_back({TwoLevelActionType::Restore, first_slot_[0], 0, -1});
      }
      else {
        actions.push_back({TwoLevelActionType::DiskRead, last_disk_slot_, last_start_, -1});
        if (first_slot_[last_start_] >= 0) {
          actions.push_back({TwoLevelActionType::Store, first_slot_[last_start_], last_start_, -1});
        }
      }
      for (int k = last_start_ + 1; k <= last_store_; ++k) {
        actions.push_back({TwoLevelActionType::Advance, -1, k - 1, k});
        if (first_slot_[k] >= 0) {
          actions.push_back({TwoLevelActionType::Store, first_slot_[k], k, -1});
        }
      }
      predicted_ += last_store_ - last_start_;
      this->execute(actions, work_[0], stepper);
    }

    void execute(const std::vector<TwoLevelAction> & actions, V & run, TrajectoryStepper<V> & stepper) {
      bool advances = false;
      for (const TwoLevelAction & a : actions) {
        advances = advances || (a.type == TwoLevelActionType::Advance && a.to > a.step);
      }
      struct EndGuard {
        TrajectoryStepper<V> * s;
        ~EndGuard() { if (s) s->end(); }
      } guard{nullptr};
      if (advances) {
        stepper.begin();
        guard.s = &stepper;
      }
      for (const TwoLevelAction & a : actions) {
        if (a.type == TwoLevelActionType::Restore) {
          copy_(run, slots_[a.slot]);
        }
        else if (a.type == TwoLevelActionType::Store) {
          copy_(slots_[a.slot], run);
        }
        else if (a.type == TwoLevelActionType::DiskRead) {
          disk_read_(a.slot, run);
        }
        else {
          for (int j = a.step + 1; j <= a.to; ++j) {
            stepper.step(run, j, times_[j - 1], dts_[j]);
            ++resolves_;
          }
        }
      }
    }

    std::function<V()> make_, make_work_;
    std::function<void(V &, const V &)> copy_;
    std::function<void(const int, const V &)> disk_write_;
    std::function<void(const int, V &)> disk_read_;

    int N_ = 0, c_ = 0, D_ = 0, c_sched_ = 1, d_sched_ = 0, recorded_ = 0, next_k_ = -1;
    int last_store_ = 0, last_start_ = 0, last_disk_slot_ = -1, max_stored_ = 0;
    bool reversed_ = false, have_buffers_ = false;
    long resolves_ = 0, predicted_ = 0;
    std::vector<double> times_, dts_;
    std::vector<int> first_slot_;          // first-sweep RAM slot of each step, or -1
    std::vector<int> disk_slot_;           // disk slot of each step, or -1
    std::unique_ptr<TwoLevelSchedule> schedule_;
    std::vector<V> slots_;
    V buf_[2];                             // u_{N-1}, u_N
    V work_[2];                            // the state carried from the last reversal and the one being advanced
    V * carried_ = nullptr;
  };

}

#endif
