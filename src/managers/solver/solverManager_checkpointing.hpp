/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for
 large-scale multiphysics and multiscale systems.

 Questions? Contact Tim Wildey (tmwilde@sandia.gov)
************************************************************************/

#include <chrono>
#include <cstdio>
#include <random>

// ========================================================================================
/* 'Solver: Trajectory checkpointing', read with isParameter so no default enters the deck */
// ========================================================================================

template<class Node>
void SolverManager<Node>::parseTrajectoryCheckpointing() {

  const string where = "Error: Solver: Trajectory checkpointing: ";
  const Teuchos::ParameterList & solver_pl = settings->sublist("Solver");
  TEUCHOS_TEST_FOR_EXCEPTION(solver_pl.isParameter("Trajectory checkpointing") && !solver_pl.isSublist("Trajectory checkpointing"),
    std::runtime_error, "Error: 'Solver: Trajectory checkpointing' must be a sublist with a 'type' key, not a value.");

  // Older spelling: 'Analysis: forward state recovery type: checkpointing' checkpoints the state and the tangent.
  bool older = false;
  bool older_count_set = false;
  long long older_count = 10;
  if (settings->isSublist("Analysis")) {
    const Teuchos::ParameterList & apl = settings->sublist("Analysis");
    older_count_set = apl.isParameter("number of checkpoints");
    if (apl.isType<string>("forward state recovery type") &&
        apl.get<string>("forward state recovery type") == "checkpointing") {
      older = true;
      if (apl.isParameter("number of checkpoints")) {
        TEUCHOS_TEST_FOR_EXCEPTION(!apl.isType<int>("number of checkpoints"), std::runtime_error,
          "Error: 'Analysis: number of checkpoints' must be an integer of at least 1.");
        older_count = apl.get<int>("number of checkpoints");
        TEUCHOS_TEST_FOR_EXCEPTION(older_count < 1, std::runtime_error,
          "Error: 'Analysis: number of checkpoints' must be at least 1, not " + std::to_string(older_count) + ".");
      }
    }
  }

  TrajectorySettings & ts = ckpt_settings;
  string apply = "both";
  if (solver_pl.isSublist("Trajectory checkpointing")) {
    const Teuchos::ParameterList & pl = solver_pl.sublist("Trajectory checkpointing");
    const vector<string> keys = {"type", "number of checkpoints", "memory budget per rank", "memory fraction",
                                 "disk directory", "disk budget per rank", "apply to", "report"};
    for (auto it = pl.begin(); it != pl.end(); ++it) {
      const string & key = pl.name(it);
      TEUCHOS_TEST_FOR_EXCEPTION(std::find(keys.begin(), keys.end(), key) == keys.end(), std::runtime_error,
        where + "unknown key '" + key + "'; the keys are 'type', 'number of checkpoints', 'memory budget per rank',"
        " 'memory fraction', 'disk directory', 'disk budget per rank', 'apply to' and 'report'.");
    }
    auto number = [&](const string & key) {
      TEUCHOS_TEST_FOR_EXCEPTION(!pl.isType<int>(key) && !pl.isType<double>(key), std::runtime_error,
        where + "'" + key + "' must be a number.");
      return pl.isType<int>(key) ? static_cast<double>(pl.get<int>(key)) : pl.get<double>(key);
    };

    // Without 'type' the sublist only adds settings to the older spelling.
    if (pl.isParameter("type")) {
      TEUCHOS_TEST_FOR_EXCEPTION(older || older_count_set, std::runtime_error,
        where + "'type' replaces 'Analysis: forward state recovery type: checkpointing' and"
        " 'Analysis: number of checkpoints'; remove them and give any count in this sublist.");
      TEUCHOS_TEST_FOR_EXCEPTION(!pl.isType<string>("type"), std::runtime_error,
        where + "'type' must be one of none, revolve, disk, two-level, auto.");
      ts.type = checkpointTypeFromName(pl.get<string>("type"));
    }
    else {
      TEUCHOS_TEST_FOR_EXCEPTION(!older, std::runtime_error,
        where + "'type' is required: none, revolve, disk, two-level or auto.");
      ts.type = CheckpointType::Revolve;
      ts.num_checkpoints = older_count;
    }

    if (pl.isParameter("number of checkpoints")) {
      if (pl.isType<string>("number of checkpoints")) {
        const string value = pl.get<string>("number of checkpoints");
        TEUCHOS_TEST_FOR_EXCEPTION(value != "auto", std::runtime_error,
          where + "number of checkpoints '" + value + "' is neither an integer of at least 1 nor auto.");
        ts.num_checkpoints = 0;
      }
      else {
        TEUCHOS_TEST_FOR_EXCEPTION(!pl.isType<int>("number of checkpoints"), std::runtime_error,
          where + "'number of checkpoints' must be an integer of at least 1, or auto.");
        ts.num_checkpoints = pl.get<int>("number of checkpoints");
        TEUCHOS_TEST_FOR_EXCEPTION(ts.num_checkpoints < 1, std::runtime_error,
          where + "'number of checkpoints' must be at least 1, not " + std::to_string(ts.num_checkpoints) + ".");
      }
      TEUCHOS_TEST_FOR_EXCEPTION(ts.num_checkpoints > 0 && (ts.type == CheckpointType::None || ts.type == CheckpointType::Disk),
        std::runtime_error, where + "type " + checkpointTypeName(ts.type) + " keeps every state; 'number of checkpoints'"
        " applies to revolve, two-level and auto.");
    }
    if (pl.isParameter("memory budget per rank")) {
      ts.memory_budget_mb = number("memory budget per rank");
      TEUCHOS_TEST_FOR_EXCEPTION(!(ts.memory_budget_mb >= 0.0) || !std::isfinite(ts.memory_budget_mb), std::runtime_error,
        where + "'memory budget per rank' must be a number of MB >= 0, with 0 to use 'memory fraction'.");
    }
    if (pl.isParameter("memory fraction")) {
      ts.memory_fraction = number("memory fraction");
      TEUCHOS_TEST_FOR_EXCEPTION(!(ts.memory_fraction > 0.0 && ts.memory_fraction <= 1.0), std::runtime_error,
        where + "'memory fraction' must be in (0, 1], not " + std::to_string(ts.memory_fraction) + ".");
    }
    if (pl.isParameter("disk directory")) {
      TEUCHOS_TEST_FOR_EXCEPTION(!pl.isType<string>("disk directory") || pl.get<string>("disk directory").empty(),
        std::runtime_error, where + "'disk directory' must be a nonempty path.");
      ts.disk_directory = pl.get<string>("disk directory");
    }
    if (pl.isParameter("disk budget per rank")) {
      ts.disk_budget_mb = number("disk budget per rank");
      TEUCHOS_TEST_FOR_EXCEPTION(!(ts.disk_budget_mb >= 0.0) || !std::isfinite(ts.disk_budget_mb), std::runtime_error,
        where + "'disk budget per rank' must be a number of MB >= 0, with 0 for no limit.");
    }
    if (pl.isParameter("apply to")) {
      TEUCHOS_TEST_FOR_EXCEPTION(!pl.isType<string>("apply to"), std::runtime_error,
        where + "'apply to' must be gradient, hessian or both.");
      apply = pl.get<string>("apply to");
      TEUCHOS_TEST_FOR_EXCEPTION(apply != "gradient" && apply != "hessian" && apply != "both", std::runtime_error,
        where + "apply to '" + apply + "' is not one of gradient, hessian, both.");
    }
    if (pl.isParameter("report")) {
      TEUCHOS_TEST_FOR_EXCEPTION(!pl.isType<bool>("report"), std::runtime_error, where + "'report' must be true or false.");
      ts.report = pl.get<bool>("report");
    }
    TEUCHOS_TEST_FOR_EXCEPTION((ts.type == CheckpointType::Disk || ts.type == CheckpointType::TwoLevel)
                               && ts.disk_directory.empty(), std::runtime_error,
      where + "type " + checkpointTypeName(ts.type) + " needs 'disk directory'.");
  }
  else if (older) {
    ts.type = CheckpointType::Revolve;
    ts.num_checkpoints = older_count;
  }

  ckpt_enabled = ts.type != CheckpointType::None;
  ckpt_gradient = ckpt_enabled && apply != "hessian";
  ckpt_hessian = ckpt_enabled && apply != "gradient";
}

// ========================================================================================
/* reject what a checkpointed trajectory cannot serve, then create the stores */
// ========================================================================================

template<class Node>
void SolverManager<Node>::setupTrajectoryCheckpointing() {

  if (!ckpt_enabled || postproc.is_null() || !this->adjointRequested()) {
    return;
  }

  const string where = "Error: Solver: Trajectory checkpointing: ";
  const Teuchos::ParameterList & solver_pl = settings->sublist("Solver");
  const bool have_sublist = solver_pl.isSublist("Trajectory checkpointing");
  const bool new_spelling = have_sublist && solver_pl.sublist("Trajectory checkpointing").isParameter("type");
  const bool apply_written = have_sublist && solver_pl.sublist("Trajectory checkpointing").isParameter("apply to");

  // Under checkpointing the adjoint drivers recompute the states and record() stores none, so refuse
  // whatever reads stored states. Deck data only: every rank throws or none does.
  const Teuchos::ParameterList & apl = settings->sublist("Analysis");
  const string atype = apl.get<string>("analysis type");
  auto flag = [](const Teuchos::ParameterList & pl, const string & key) {
    return pl.isType<bool>(key) && pl.get<bool>(key);
  };
  string fail;
  if (solver_type == "steady-state") {
    fail += "\n  'Solver: solver: steady-state': the steady-state adjoint and Hessian read the stored states";
  }
  if (ckpt_gradient) {
    if ((atype == "ROL" || atype == "ROL2") && apl.isSublist(atype) && apl.sublist(atype).isSublist("General") &&
        flag(apl.sublist(atype).sublist("General"), "Generate data")) {
      fail += "\n  'Analysis: " + atype + ": General: Generate data' copies the stored forward states";
    }
    if ((atype == "UQ" || atype == "DCI") && apl.isSublist("UQ") && flag(apl.sublist("UQ"), "write solutions to text file")) {
      fail += "\n  'Analysis: UQ: write solutions to text file' writes the stored forward states";
    }
    if (atype == "ROLStoch") {
      fail += "\n  'Analysis: analysis type: ROLStoch' caches the stored forward states of every sample";
    }
    const string recovery = apl.isType<string>("forward state recovery type") ?
                            apl.get<string>("forward state recovery type") : "file";
    if (atype == "adjoint" && recovery == "file") {
      fail += "\n  'Analysis: forward state recovery type: file' reads the forward states from files; use recompute";
    }
  }
  TEUCHOS_TEST_FOR_EXCEPTION(!fail.empty(), std::runtime_error,
    (new_spelling ? string("Error: 'Solver: Trajectory checkpointing' stores no forward states, ")
                  : string("Error: 'Analysis: forward state recovery type: checkpointing' stores no forward states, "))
    + "but these settings read them:" + fail);

  TEUCHOS_TEST_FOR_EXCEPTION(!fully_explicit && setnames.size() != 1, std::runtime_error,
    where + "supports one physics set, not " + std::to_string(setnames.size()) + ".");
  for (size_t set=0; set<setnames.size(); ++set) {
    TEUCHOS_TEST_FOR_EXCEPTION(maxnumsteps[set] != 1, std::runtime_error,
      where + "needs a one-step integrator; 'transient BDF order' " + std::to_string(BDForder[set])
      + " keeps " + std::to_string(maxnumsteps[set]) + " previous states.");
    TEUCHOS_TEST_FOR_EXCEPTION(maxnumstages[set] != 1, std::runtime_error,
      where + "needs a one-stage integrator; 'transient Butcher tableau' " + ButcherTab[set] + " has "
      + std::to_string(maxnumstages[set]) + " stages.");
  }
  TEUCHOS_TEST_FOR_EXCEPTION(!multiscale_manager.is_null() && multiscale_manager->subgridModels.size() > 0,
    std::runtime_error, where + "does not support the subgrid models of the 'Subgrid' sublist.");
  TEUCHOS_TEST_FOR_EXCEPTION(!ckpt_settings.disk_directory.empty() && setnames.size() > 1, std::runtime_error,
    where + "'disk directory' supports one physics set, not " + std::to_string(setnames.size()) + ".");

  if (ckpt_hessian) {
    const string apply = "'apply to: " + string(ckpt_gradient ? "both" : "hessian") + "'";
    const vector<string> inactive = params->getParamsNames(0);
    const bool have_gate = std::find(inactive.begin(), inactive.end(), "src_gate") != inactive.end();
    TEUCHOS_TEST_FOR_EXCEPTION(apply_written && !have_gate, std::runtime_error, where + apply
      + " needs the exact hessVec, which needs an inactive scalar parameter 'src_gate' on the physical source.");
    // With a dynamic scalar every time step has its own parameter slice, and the gates are set in one slice only.
    TEUCHOS_TEST_FOR_EXCEPTION(have_gate && params->have_dynamic_scalar, std::runtime_error,
      where + apply + " does not support an active scalar parameter with 'dynamic: true'.");
  }

  // Rank 0's pid alone repeats across hosts and pid namespaces sharing a directory, so a random number goes with it.
  std::uint64_t run_id[2] = {0, 0};
  if (Comm->getRank() == 0) {
    std::random_device rd;
    run_id[0] = static_cast<std::uint64_t>(getpid());
    run_id[1] = ((static_cast<std::uint64_t>(rd()) << 32) ^ rd())
                ^ static_cast<std::uint64_t>(std::chrono::system_clock::now().time_since_epoch().count());
  }
  Teuchos::broadcast(*Comm, 0, 2, run_id);
  char run_name[48];
  std::snprintf(run_name, sizeof(run_name), "%llu-%016llx", static_cast<unsigned long long>(run_id[0]),
                static_cast<unsigned long long>(run_id[1]));
  ckpt_settings.run_id = run_name;

  if (!ckpt_settings.disk_directory.empty()) {
    TEUCHOS_TEST_FOR_EXCEPTION(!(std::is_same<ScalarT,double>::value), std::runtime_error,
      where + "'disk directory' needs a double-precision build.");
    int bad = 0, any = 0;
    string msg;
    try {
      TrajectoryFile probe(ckpt_settings.disk_directory, ckpt_settings.run_id + ".probe", Comm->getRank(), 1, 1);
      const double zero = 0.0;
      probe.write(0, &zero, 1);
    }
    catch (const std::exception & e) {
      bad = 1;
      msg = e.what();
    }
    Teuchos::reduceAll(*Comm, Teuchos::REDUCE_MAX, 1, &bad, &any);
    TEUCHOS_TEST_FOR_EXCEPTION(any != 0, std::runtime_error, where + "cannot write to 'disk directory' '"
      + ckpt_settings.disk_directory + "'" + (bad ? ": " + msg : string(" on another rank")) + ".");
    int ram = trajectoryDirectoryInRam(ckpt_settings.disk_directory) ? 1 : 0, any_ram = 0;
    Teuchos::reduceAll(*Comm, Teuchos::REDUCE_MAX, 1, &ram, &any_ram);
    TEUCHOS_TEST_FOR_EXCEPTION(any_ram != 0, std::runtime_error, where + "'disk directory' '"
      + ckpt_settings.disk_directory + "' is on tmpfs or ramfs" + (ram ? string() : string(" on another rank"))
      + ", whose files take the RAM that disk storage is meant to save.");
  }

  postproc->soln_checkpointed = ckpt_gradient;
  postproc->incr_soln_checkpointed = ckpt_hessian;

  vector<Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > > owned, overlapped;
  vector<Teuchos::RCP<Tpetra::Import<LO,GO,Node> > > importers;
  for (size_t set=0; set<setnames.size(); ++set) {
    owned.push_back(linalg->owned_map[set]);
    overlapped.push_back(linalg->have_overlapped ? linalg->overlapped_map[set] : linalg->owned_map[set]);
    importers.push_back(linalg->have_overlapped ? linalg->importer[set] : Teuchos::RCP<Tpetra::Import<LO,GO,Node> >());
  }
  // Changing Dirichlet data reach only the ranks that flag the DOF, so an import from the owner would not restore a ghost copy.
  bool owned_allowed = true;
  for (size_t set=0; set<setnames.size(); ++set) {
    owned_allowed = owned_allowed && (!usestrongDBCs || staticDirichletData[set]);
  }
  // Two checkpointed kinds keep their files at once, so each gets half of the rank's 'disk budget per rank'.
  TrajectorySettings kind_settings = ckpt_settings;
  if (ckpt_gradient && ckpt_hessian) {
    kind_settings.disk_budget_mb *= 0.5;
  }
  // A single checkpointed kind has no other store to take its slots, so its release frees them.
  Teuchos::RCP<typename TrajectoryStore<Node>::SlotPool> pool;
  if (ckpt_gradient && ckpt_hessian) {
    pool = Teuchos::rcp(new typename TrajectoryStore<Node>::SlotPool());
  }
  state_store = Teuchos::rcp(new TrajectoryStore<Node>("state", ckpt_gradient, kind_settings, Comm,
                                                       owned, overlapped, importers, owned_allowed, pool));
  tangent_store = Teuchos::rcp(new TrajectoryStore<Node>("tangent", ckpt_hessian, kind_settings, Comm,
                                                         owned, overlapped, importers, owned_allowed, pool));
}

// ========================================================================================
// ========================================================================================

template<class Node>
Teuchos::RCP<TrajectoryStore<Node> > SolverManager<Node>::checkpointedTrajectory(const bool tangent) {
  Teuchos::RCP<TrajectoryStore<Node> > store = tangent ? tangent_store : state_store;
  if (!store.is_null() && store->isCheckpointed()) {
    return store;
  }
  return Teuchos::null;
}

// ========================================================================================
// ========================================================================================

template<class Node>
void SolverManager<Node>::releaseIdleForwardTrajectory() {
  // The exact hessVec's tangent and second-order adjoint sweeps never read the state; gradient() reruns the
  // forward sweep once the state is released.
  Teuchos::RCP<TrajectoryStore<Node> > state = this->checkpointedTrajectory(false);
  if (!state.is_null()) {
    state->release();
    forward_trajectory_released = true;
  }
}

// ========================================================================================
// ========================================================================================

template<class Node>
int SolverManager<Node>::countTimeSteps(const ScalarT & start_time, const ScalarT & end_time) {
  // the arithmetic of transientSolver's forward loop, so both agree on N
  double timetol = end_time*1.0e-6;
  ScalarT t = start_time;
  int num_steps = 0;
  while (t < (end_time-timetol)) {
    t += deltat;
    ++num_steps;
  }
  return num_steps;
}

// ========================================================================================
/* recompute forward steps of one kind inside a reverse sweep */
// ========================================================================================

template<class Node>
TrajectoryStepper<vector<typename SolverManager<Node>::vector_RCP> > SolverManager<Node>::recomputeStepper(const bool tangent) {
  TrajectoryStepper<vector<vector_RCP> > stepper;
  stepper.begin = [this, tangent]() {
    recompute_scope = std::make_unique<SweepScope>(*this);
    if (tangent) {
      recompute_gate = std::make_unique<ScalarParamGuard<decltype(params)> >(params, "src_gate", true);
      if (!tangent_trk_gate.empty()) {
        recompute_trk_gate = std::make_unique<ScalarParamGuard<decltype(params)> >(params, "trk_gate", true,
                                                                                    tangent_trk_gate);
      }
    }
  };
  stepper.step = [this](vector<vector_RCP> & u, const int j, const double t_prev, const double dt) {
    this->recomputeStep(u, j, t_prev, dt);
  };
  stepper.end = [this]() {
    recompute_trk_gate.reset();
    recompute_gate.reset();
    recompute_scope.reset();
  };
  return stepper;
}

template<class Node>
void SolverManager<Node>::recomputeStep(vector<vector_RCP> & u, const int j, const ScalarT t_prev, const ScalarT dt) {
  if (recompute_history.size() != u.size()) {
    recompute_history.clear();
    for (size_t set=0; set<u.size(); ++set) {
      vector<vector_RCP> c_prev;
      for (int step=0; step<maxnumsteps[set]; ++step) {
        c_prev.push_back(linalg->getNewOverlappedVector(set));
      }
      recompute_history.push_back(c_prev);
    }
  }
  current_time = t_prev;
  deltat = dt;
  params->updateDynamicParams(j-1);
  assembler->updateTimeStep(j-1);
  int status = 0;
  for (size_t set=0; set<u.size(); ++set) {
    status += this->takeForwardStep(set, u, recompute_history[set], j-1);
  }
  TEUCHOS_TEST_FOR_EXCEPTION(status != 0, std::runtime_error,
    "Error: recomputing forward step " + std::to_string(j) + " from a checkpoint failed; a recomputed step cannot be cut.");
}

// ========================================================================================
/* forward or adjoint sweep state for one scope (see the declaration) */
// ========================================================================================

template<class Node>
SolverManager<Node>::SweepScope::SweepScope(SolverManager<Node> & sm, const bool adjoint)
  : sm_(sm), adjoint_(adjoint), is_adjoint_(sm.is_adjoint),
    is_incremental_(sm.postproc->is_incremental), is_incremental_adjoint_(sm.postproc->is_incremental_adjoint),
    current_time_(sm.current_time), deltat_(sm.deltat), time_index_(sm.postproc->time_index),
    time_step_(sm.assembler->wkset.size() > 0 ? sm.assembler->wkset[0]->time_step : 0),
    dynamic_index_(sm.params->dynamic_timeindex), averaged_loss_set_(sm.assembler->averaged_loss_set) {
  sm_.is_adjoint = adjoint_;
  // A cached state Jacobian belongs to the sweep kind it was assembled for (the kind follows is_adjoint)
  if (adjoint_ != is_adjoint_) {
    sm_.linalg->resetJacobian();
    sm_.linalg->resetPrevJacobian();
  }
  sm_.linalg->setSweepKind(adjoint_);
}

template<class Node>
SolverManager<Node>::SweepScope::~SweepScope() {
  if (adjoint_ != is_adjoint_) {
    sm_.linalg->resetJacobian();
    sm_.linalg->resetPrevJacobian();
  }
  sm_.linalg->setSweepKind(is_adjoint_);
  sm_.is_adjoint = is_adjoint_;
  sm_.current_time = current_time_;
  sm_.deltat = deltat_;
  sm_.postproc->setTimeIndex(time_index_);
  sm_.assembler->updateTimeStep(time_step_);
  sm_.params->updateDynamicParams(dynamic_index_);
  sm_.postproc->is_incremental = is_incremental_;
  sm_.postproc->is_incremental_adjoint = is_incremental_adjoint_;
  sm_.assembler->averaged_loss_set = averaged_loss_set_;
}
