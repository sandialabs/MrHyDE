/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for
 large-scale multiphysics and multiscale systems.

 Questions? Contact Tim Wildey (tmwilde@sandia.gov)
************************************************************************/

#ifndef MRHYDE_TRAJECTORY_STORE_H
#define MRHYDE_TRAJECTORY_STORE_H

#include "trilinos.hpp"
#include "preferences.hpp"
#include "revolveTrajectory.hpp"
#include "trajectoryFile.hpp"
#include "checkpointChooser.hpp"
#include "memoryInfo.hpp"

#include <chrono>
#include <cstring>
#include <memory>
#include <type_traits>

namespace MrHyDE {

  // 'Solver: Trajectory checkpointing' as parsed; both kinds share it.
  struct TrajectorySettings {
    CheckpointType type = CheckpointType::None;
    long long num_checkpoints = 0;      // 0 = auto
    double memory_budget_mb = 0.0;      // 0 = use memory_fraction
    double memory_fraction = 0.5;
    string disk_directory;              // empty = no disk
    double disk_budget_mb = 0.0;        // 0 = no limit
    bool report = false;
    string run_id;                      // file name prefix, the same on every rank
  };

  // One trajectory kind, state or tangent. A checkpointed kind is kept here, in the storage the chooser picks at the
  // start of each forward sweep; any other kind is left to SolutionStorage.
  template<class Node>
  class TrajectoryStore {

    typedef Tpetra::MultiVector<ScalarT,LO,GO,Node> LA_MultiVector;
    typedef Tpetra::Map<LO,GO,Node> LA_Map;
    typedef Tpetra::Import<LO,GO,Node> LA_Import;
    typedef std::chrono::steady_clock Clock;

  public:

    typedef Teuchos::RCP<LA_MultiVector> vector_RCP;
    // one vector per physics set, stepped together
    typedef std::vector<vector_RCP> State;
    typedef std::vector<State> SlotPool;

    TrajectoryStore(const string & kind, const bool checkpointed, const TrajectorySettings & settings,
                    const Teuchos::RCP<MpiComm> & comm, const std::vector<Teuchos::RCP<const LA_Map> > & owned_maps,
                    const std::vector<Teuchos::RCP<const LA_Map> > & overlapped_maps,
                    const std::vector<Teuchos::RCP<LA_Import> > & importers, const bool owned_allowed,
                    const Teuchos::RCP<SlotPool> & pool)
      : kind_(kind), checkpointed_(checkpointed), settings_(settings), comm_(comm),
        owned_maps_(owned_maps), overlapped_maps_(overlapped_maps), importers_(importers),
        owned_allowed_(owned_allowed), pool_(pool) {
      const size_t num_sets = owned_maps_.size();
      distinct_maps_.assign(num_sets, false);
      owned_rows_.resize(num_sets);
      num_vectors_.assign(num_sets, 1);
      for (size_t set=0; set<num_sets; ++set) {
        distinct_maps_[set] = owned_maps_[set].get() != overlapped_maps_[set].get();
        if (distinct_maps_[set]) {
          const size_t n = owned_maps_[set]->getLocalNumElements();
          owned_rows_[set].resize(n, 0);
          for (size_t i=0; i<n; ++i) {
            const LO row = overlapped_maps_[set]->getLocalElement(owned_maps_[set]->getGlobalElement(static_cast<LO>(i)));
            if (row == Teuchos::OrdinalTraits<LO>::invalid()) {
              rows_found_ = false;
            }
            else {
              owned_rows_[set][i] = row;
            }
          }
        }
      }
    }

    bool isCheckpointed() const { return checkpointed_; }

    bool report() const { return settings_.report; }

    // Collective: picks the storage for the N steps of this forward sweep from u_0 and the memory available now.
    void begin(const int num_steps, const State & u0) {

      ++generation_;
      disk_writes_ = 0;
      disk_reads_ = 0;
      const bool distinct = std::find(distinct_maps_.begin(), distinct_maps_.end(), true) != distinct_maps_.end();
      for (size_t set=0; set<u0.size(); ++set) {
        num_vectors_[set] = u0[set]->getNumVectors();
      }

      const bool owned = distinct && owned_allowed_ && this->ownedImportIsExact(u0);
      std::uint64_t held = this->heldBytes();
      if (!pool_.is_null()) {
        // Idle slots this sweep cannot take are freed, as a release without the pool frees them; with owned slots it
        // takes overlapped ones only for the two work vectors of a new trajectory.
        const std::vector<Teuchos::RCP<const LA_Map> > & slot_maps = owned ? owned_maps_ : overlapped_maps_;
        int work = (owned && (traj_.is_null() || !owned_)) ? 2 : 0;
        SlotPool kept;
        for (const State & u : *pool_) {
          const bool slot = this->onMaps(u, slot_maps);
          if (slot || (work > 0 && this->onMaps(u, overlapped_maps_))) {
            work -= slot ? 0 : 1;
            held += bytesOf(u);
            kept.push_back(u);
          }
        }
        pool_->swap(kept);
      }
      const std::uint64_t width = sizeof(ScalarT);
      std::uint64_t store_len = 0, over_len = 0, owned_len = 0;
      for (size_t set=0; set<u0.size(); ++set) {
        store_len += (owned ? owned_maps_[set] : overlapped_maps_[set])->getLocalNumElements()*num_vectors_[set];
        over_len += overlapped_maps_[set]->getLocalNumElements()*num_vectors_[set];
        owned_len += owned_maps_[set]->getLocalNumElements()*num_vectors_[set];
      }
      const bool have_disk = !settings_.disk_directory.empty();

      // one stored state, the RAM besides the checkpoints (two buffers, two work vectors, the disk staging vector)
      // and one overlapped state, each on the largest rank
      std::uint64_t local[3] = {store_len*width, 0, over_len*width};
      local[1] = 2*local[0] + 2*local[2] + ((owned && have_disk) ? local[0] : 0);
      std::uint64_t sizes[3] = {0, 0, 0};
      Teuchos::reduceAll(*comm_, Teuchos::REDUCE_MAX, 3, local, sizes);
      std::uint64_t mine[2] = {owned_len*width, local[2]}, totals[2] = {0, 0};
      Teuchos::reduceAll(*comm_, Teuchos::REDUCE_SUM, 2, mine, totals);

      const RankMemoryBudget budget = rankMemoryBudget(*(comm_->getRawMpiComm()), settings_.memory_budget_mb,
                                                       settings_.memory_fraction);
      // A deck budget includes what the rank holds. Available node memory excludes what the store holds, so the
      // fraction applies to that too; adding it back whole would let the store grow at every sweep.
      long long room = budget.from_deck ? static_cast<long long>(budget.bytes) - static_cast<long long>(budget.resident)
                                          + static_cast<long long>(held)
                                        : static_cast<long long>(budget.bytes)
                                          + static_cast<long long>(settings_.memory_fraction*static_cast<double>(held));
      long long min_room = 0;
      Teuchos::reduceAll(*comm_, Teuchos::REDUCE_MIN, 1, &room, &min_room);
      // a tenth stays free for what grows later, such as Krylov bases and optimizer vectors
      const long long headroom = (min_room > 0) ? min_room - min_room/10 : min_room;

      double times[3] = {forward_seconds_, 0.0, 0.0};
      if (file_ && file_->bytesWritten() > 0) {
        times[1] = file_->secondsWritten()/(static_cast<double>(file_->bytesWritten())/this->fileSlotBytes());
      }
      if (file_ && file_->bytesRead() > 0) {
        times[2] = file_->secondsRead()/(static_cast<double>(file_->bytesRead())/this->fileSlotBytes());
      }
      double slowest[3] = {0.0, 0.0, 0.0};
      Teuchos::reduceAll(*comm_, Teuchos::REDUCE_MAX, 3, times, slowest);

      int c = 1, D = 0;
      decision_ = CheckpointDecision();
      decision_.mode = CheckpointType::Revolve;
      if (num_steps >= 1) {
        CheckpointInputs in;
        in.num_steps = num_steps;
        in.state_bytes = sizes[0];
        in.ram_bytes = headroom;
        in.store_extra_bytes = sizes[1];
        in.have_disk = have_disk;
        in.disk_bytes = static_cast<std::uint64_t>(settings_.disk_budget_mb*1048576.0);
        in.forward_seconds = slowest[0];
        in.write_seconds = slowest[1];
        in.read_seconds = slowest[2];
        in.type = settings_.type;
        in.num_checkpoints = settings_.num_checkpoints;
        try {
          decision_ = chooseCheckpointing(in);
        }
        catch (const std::runtime_error & e) {
          // the chooser sees only what is left, so name what a deck budget was measured against
          TEUCHOS_TEST_FOR_EXCEPTION(budget.from_deck && min_room <= 0, std::runtime_error, string(e.what())
            + " 'memory budget per rank' is " + checkpointBytes(budget.bytes) + ", and this rank already holds "
            + checkpointBytes(budget.resident) + ".");
          throw;
        }
        // RAM store-all is Revolve with a checkpoint for every step
        if (decision_.mode == CheckpointType::None) {
          c = std::max(1, num_steps - 1);
        }
        else if (decision_.mode == CheckpointType::Disk) {
          D = num_steps;
        }
        else {
          c = static_cast<int>(decision_.checkpoints);
          D = (decision_.mode == CheckpointType::TwoLevel) ? static_cast<int>(decision_.disk_slots) : 0;
        }
      }

      if (traj_.is_null() || owned != owned_) {
        traj_ = Teuchos::null;
        staging_ = Teuchos::null;
        given_.clear();
        owned_ = owned;
        this->makeTrajectory();
      }
      if (D > 0 && num_steps >= 2) {
        this->openFile(std::min(D, num_steps), store_len);
      }
      traj_->begin(num_steps, c, D);
      // slots the trajectory dropped for a smaller checkpoint count go back to the pool, or are freed without one
      std::vector<State> holding;
      for (const State & u : given_) {
        if (!unused(u)) {
          holding.push_back(u);
        }
        else if (!pool_.is_null()) {
          pool_->push_back(u);
        }
      }
      given_.swap(holding);

      if (settings_.report && comm_->getRank() == 0) {
        const string storage = !distinct ? " (owned and overlapped maps agree)"
                               : owned ? " owned (" + std::to_string(sizes[2]) + " overlapped)"
                               : !owned_allowed_ ? " overlapped (strong Dirichlet data that change in time)"
                               : " overlapped (an import of the owned rows differs from the overlapped state)";
        cout << decision_.text << "; kind " << kind_ << ", state bytes " << sizes[0] << storage << ", all ranks "
             << totals[0] << " owned and " << totals[1] << " overlapped, RAM headroom " << headroom
             << " bytes, budget bound by " << memorySourceName(budget.bound) << endl;
      }
    }

    void record(const int k, const State & u, const ScalarT & t, const ScalarT & dt) {
      TEUCHOS_TEST_FOR_EXCEPTION(k > traj_->numSteps(), std::runtime_error,
        "Error: the " + kind_ + " forward sweep took more than the " + std::to_string(traj_->numSteps())
        + " planned steps, as a cut time step does; 'Solver: Trajectory checkpointing' needs a fixed step count.");
      const Clock::time_point start = Clock::now();
      if (k == traj_->numSteps() && k > 0) {
        const double sweep = std::chrono::duration<double>(start - sweep_start_).count();
        forward_seconds_ = std::max(0.0, sweep - record_seconds_)/k;
      }
      traj_->record(k, u, t, dt);
      const Clock::time_point end = Clock::now();
      if (k == 0) {
        sweep_start_ = end;
        record_seconds_ = 0.0;
      }
      else {
        record_seconds_ += std::chrono::duration<double>(end - start).count();
      }
    }

    size_t numRecordedSteps() const {
      TEUCHOS_TEST_FOR_EXCEPTION(traj_.is_null() || traj_->numRecordedSteps() != traj_->numSteps(), std::runtime_error,
        "Error: the " + kind_ + " trajectory is incomplete; with 'Solver: Trajectory checkpointing'"
        " every reverse sweep must follow a complete forward sweep.");
      return static_cast<size_t>(traj_->numSteps());
    }

    void fetch(const int k, TrajectoryStepper<State> & stepper, State & u_k, State & u_km1, ScalarT & t_km1) {
      if (k == traj_->numSteps()) {
        disk_reads_ = 0;
      }
      double t = 0.0;
      traj_->fetch(k, stepper, u_k, u_km1, t);
      t_km1 = t;
    }

    // time of step k as the forward sweep recorded it
    ScalarT time(const int k) const { return traj_->time(k); }

    string summary(const size_t stored_states) const {
      return "**** Trajectory checkpointing: kind " + kind_ + ", steps " + std::to_string(traj_->numSteps())
             + ", checkpoints " + std::to_string(traj_->numCheckpoints()) + ", re-solves "
             + std::to_string(traj_->resolves()) + ", predicted " + std::to_string(traj_->predictedResolves())
             + ", stored states " + std::to_string(stored_states) + ", mode " + checkpointTypeName(decision_.mode)
             + ", disk slots " + std::to_string(traj_->numDiskSlots()) + ", disk writes " + std::to_string(disk_writes_)
             + ", disk reads " + std::to_string(disk_reads_);
    }

    // Returns this trajectory's slots to the shared pool; any disk file is kept for the next begin.
    void release() {
      if (traj_.is_null()) {
        return;
      }
      const std::uint64_t held = this->heldBytes();
      std::uint64_t pooled = 0;
      traj_ = Teuchos::null;
      staging_ = Teuchos::null;
      for (const State & u : given_) {
        if (!pool_.is_null() && unused(u)) {
          pool_->push_back(u);
          pooled += bytesOf(u);
        }
      }
      given_.clear();
      if (settings_.report && comm_->getRank() == 0) {
        cout << "**** Trajectory checkpointing release: kind " << kind_ << ", "
             << (pool_.is_null() ? std::to_string(held) + " bytes freed"
                                 : std::to_string(pooled) + " bytes returned to the slot pool") << " on rank 0" << endl;
      }
    }

  private:

    void makeTrajectory() {
      const bool owned = owned_;
      auto make = [this, owned]() { return this->take(owned ? owned_maps_ : overlapped_maps_); };
      auto make_work = [this]() { return this->take(overlapped_maps_); };
      auto copy = [this, owned](State & dst, const State & src) {
        if (owned && this->onMaps(dst, owned_maps_) && this->onMaps(src, overlapped_maps_)) {
          this->requireOwnedImport(src, "a RAM checkpoint");
        }
        for (size_t set=0; set<dst.size(); ++set) {
          this->transfer(set, dst[set], src[set]);
        }
      };
      traj_ = Teuchos::rcp(new RevolveTrajectory<State>(make, copy, make_work));
      traj_->setDisk([this](const int slot, const State & u) { this->diskWrite(slot, u); },
                     [this](const int slot, State & u) { this->diskRead(slot, u); });
    }

    // A state on the given maps, from the pool when it holds one
    State take(const std::vector<Teuchos::RCP<const LA_Map> > & maps) {
      State u;
      if (!pool_.is_null()) {
        auto it = std::find_if(pool_->rbegin(), pool_->rend(), [&](const State & s) { return this->onMaps(s, maps); });
        if (it != pool_->rend()) {
          u = *it;
          pool_->erase((it + 1).base());
        }
      }
      if (u.empty()) {
        for (size_t set=0; set<maps.size(); ++set) {
          u.push_back(Teuchos::rcp(new LA_MultiVector(maps[set], num_vectors_[set])));
        }
      }
      given_.push_back(u);
      return u;
    }

    bool onMaps(const State & u, const std::vector<Teuchos::RCP<const LA_Map> > & maps) const {
      bool same = u.size() == maps.size();
      for (size_t set=0; same && set<u.size(); ++set) {
        same = u[set]->getMap().get() == maps[set].get() && u[set]->getNumVectors() == num_vectors_[set];
      }
      return same;
    }

    // true when nothing but given_ holds u
    static bool unused(const State & u) {
      return std::all_of(u.begin(), u.end(), [](const vector_RCP & v) { return v.strong_count() == 1; });
    }

    static std::uint64_t bytesOf(const State & u) {
      std::uint64_t len = 0;
      for (const vector_RCP & v : u) {
        len += v->getLocalLength()*v->getNumVectors();
      }
      return len*sizeof(ScalarT);
    }

    bool isOwned(const size_t set, const vector_RCP & v) const {
      return distinct_maps_[set] && v->getMap().get() == owned_maps_[set].get();
    }

    void gather(const size_t set, const vector_RCP & owned, const vector_RCP & overlapped) const {
      auto src = overlapped->getLocalViewHost(Tpetra::Access::ReadOnly);
      auto dst = owned->getLocalViewHost(Tpetra::Access::OverwriteAll);
      const std::vector<LO> & rows = owned_rows_[set];
      for (size_t j=0; j<dst.extent(1); ++j) {
        for (size_t i=0; i<rows.size(); ++i) {
          dst(i,j) = rows_found_ ? src(rows[i],j) : 0.0;
        }
      }
    }

    // A checkpoint keeps the owned rows and the overlapped state comes back by import. Collective.
    void transfer(const size_t set, const vector_RCP & dst, const vector_RCP & src) const {
      const bool dst_owned = this->isOwned(set, dst), src_owned = this->isOwned(set, src);
      if (dst_owned == src_owned) {
        dst->assign(*src);
      }
      else if (dst_owned) {
        this->gather(set, dst, src);
      }
      else {
        dst->doImport(*src, *importers_[set], Tpetra::REPLACE);
      }
    }

    // Collective: true on every rank only if importing the owned rows reproduces u bitwise for every set on every rank.
    bool ownedImportIsExact(const State & u) const {
      int same = rows_found_ ? 1 : 0;
      for (size_t set=0; set<u.size(); ++set) {
        if (!distinct_maps_[set]) {
          continue;
        }
        vector_RCP owned = Teuchos::rcp(new LA_MultiVector(owned_maps_[set], u[set]->getNumVectors()));
        vector_RCP back = Teuchos::rcp(new LA_MultiVector(overlapped_maps_[set], u[set]->getNumVectors()));
        this->gather(set, owned, u[set]);
        back->doImport(*owned, *importers_[set], Tpetra::REPLACE);
        auto a = u[set]->getLocalViewHost(Tpetra::Access::ReadOnly);
        auto b = back->getLocalViewHost(Tpetra::Access::ReadOnly);
        for (size_t j=0; same && j<a.extent(1); ++j) {
          for (size_t i=0; same && i<a.extent(0); ++i) {
            same = (std::memcmp(&a(i,j), &b(i,j), sizeof(ScalarT)) == 0) ? 1 : 0;
          }
        }
      }
      int all = 0;
      Teuchos::reduceAll(*comm_, Teuchos::REDUCE_MIN, 1, &same, &all);
      return all == 1;
    }

    // Collective: throws on every rank when owned storage would not restore u, which begin could test on u_0 only.
    void requireOwnedImport(const State & u, const string & where) const {
      TEUCHOS_TEST_FOR_EXCEPTION(!this->ownedImportIsExact(u), std::runtime_error,
        "Error: Solver: Trajectory checkpointing: a step of the " + kind_ + " trajectory stored in " + where
        + " has ghost rows that differ from their owners, and only the owned rows are kept; owned storage was chosen"
        " from u_0, which had none.");
    }

    std::uint64_t heldBytes() const {
      if (traj_.is_null()) {
        return 0;
      }
      std::uint64_t store_len = 0, over_len = 0;
      for (size_t set=0; set<owned_maps_.size(); ++set) {
        store_len += (owned_ ? owned_maps_[set] : overlapped_maps_[set])->getLocalNumElements()*num_vectors_[set];
        over_len += overlapped_maps_[set]->getLocalNumElements()*num_vectors_[set];
      }
      const std::uint64_t stored = traj_->numSlotsAllocated() + (traj_->haveBuffers() ? 2 : 0)
                                   + (staging_.is_null() ? 0 : 1);
      return (stored*store_len + (traj_->haveBuffers() ? 2*over_len : 0))*sizeof(ScalarT);
    }

    double fileSlotBytes() const { return static_cast<double>(file_->slotLength()*sizeof(double)); }

    // Throws on every rank when any rank fails, so a local I/O error cannot leave the others waiting in a collective.
    template<class F>
    void collectively(const string & what, F && f) {
      int bad = 0, any = 0;
      string msg;
      try {
        f();
      }
      catch (const std::exception & e) {
        bad = 1;
        msg = e.what();
      }
      Teuchos::reduceAll(*comm_, Teuchos::REDUCE_MAX, 1, &bad, &any);
      TEUCHOS_TEST_FOR_EXCEPTION(any != 0, std::runtime_error,
        "Error: Solver: Trajectory checkpointing: " + what + " failed"
        + (bad ? ": " + msg : string(" on another rank")) + ".");
    }

    void openFile(const int slots, const std::uint64_t length) {
      TEUCHOS_TEST_FOR_EXCEPTION(!(std::is_same<ScalarT,double>::value), std::runtime_error,
        "Error: Solver: Trajectory checkpointing: disk storage needs double precision.");
      if (owned_ && staging_.is_null()) {
        staging_ = this->take(owned_maps_)[0];
      }
      const bool reuse = file_ && file_->numSlots() >= static_cast<size_t>(slots) && file_->slotLength() == length;
      int mine = (reuse || length == 0) ? 1 : 0, all_reuse = 0;
      Teuchos::reduceAll(*comm_, Teuchos::REDUCE_MIN, 1, &mine, &all_reuse);
      if (all_reuse == 1) {
        return;
      }
      file_.reset();
      slot_generation_.assign(slots, 0);
      this->collectively("creating the " + kind_ + " trajectory file in '" + settings_.disk_directory + "'", [&]() {
        if (length > 0) {
          file_.reset(new TrajectoryFile(settings_.disk_directory, settings_.run_id + "." + kind_, comm_->getRank(),
                                         static_cast<size_t>(slots), static_cast<size_t>(length)));
        }
      });
    }

    void diskWrite(const int slot, const State & u) {
      if (owned_) {
        this->requireOwnedImport(u, "disk slot " + std::to_string(slot));
        this->gather(0, staging_, u[0]);
      }
      const vector_RCP & from = owned_ ? staging_ : u[0];
      this->collectively("writing " + kind_ + " disk slot " + std::to_string(slot), [&]() {
        if (file_) {
          TEUCHOS_TEST_FOR_EXCEPTION(!from->isConstantStride(), std::runtime_error, "the state is not contiguous");
          auto view = from->getLocalViewHost(Tpetra::Access::ReadOnly);
          file_->write(static_cast<size_t>(slot), reinterpret_cast<const double *>(view.data()), file_->slotLength());
        }
      });
      slot_generation_[slot] = generation_;
      ++disk_writes_;
    }

    void diskRead(const int slot, State & u) {
      TEUCHOS_TEST_FOR_EXCEPTION(slot_generation_[slot] != generation_, std::runtime_error,
        "Error: Solver: Trajectory checkpointing: " + kind_ + " disk slot " + std::to_string(slot)
        + " holds a state of an earlier forward sweep.");
      vector_RCP & into = owned_ ? staging_ : u[0];
      this->collectively("reading " + kind_ + " disk slot " + std::to_string(slot), [&]() {
        if (file_) {
          TEUCHOS_TEST_FOR_EXCEPTION(!into->isConstantStride(), std::runtime_error, "the state is not contiguous");
          auto view = into->getLocalViewHost(Tpetra::Access::OverwriteAll);
          file_->read(static_cast<size_t>(slot), reinterpret_cast<double *>(view.data()), file_->slotLength());
        }
      });
      if (owned_) {
        u[0]->doImport(*staging_, *importers_[0], Tpetra::REPLACE);
      }
      ++disk_reads_;
    }

    string kind_;
    bool checkpointed_;
    TrajectorySettings settings_;
    Teuchos::RCP<MpiComm> comm_;
    std::vector<Teuchos::RCP<const LA_Map> > owned_maps_, overlapped_maps_;
    std::vector<Teuchos::RCP<LA_Import> > importers_;
    bool owned_allowed_ = true, rows_found_ = true, owned_ = false;
    std::vector<bool> distinct_maps_;
    std::vector<std::vector<LO> > owned_rows_;   // overlapped row of each owned row
    std::vector<size_t> num_vectors_;

    Teuchos::RCP<RevolveTrajectory<State> > traj_;
    std::vector<State> given_;             // states take() handed out that traj_ or staging_ still holds
    // Slots shared by the state and tangent stores; one store uses them at a time, and begin counts them as held.
    Teuchos::RCP<SlotPool> pool_;
    CheckpointDecision decision_;
    std::unique_ptr<TrajectoryFile> file_;
    vector_RCP staging_;                   // owned rows of one disk slot
    std::vector<long> slot_generation_;    // forward sweep that wrote each disk slot
    long generation_ = 0, disk_writes_ = 0, disk_reads_ = 0;

    Clock::time_point sweep_start_;
    double record_seconds_ = 0.0, forward_seconds_ = 0.0;
  };

}

#endif
