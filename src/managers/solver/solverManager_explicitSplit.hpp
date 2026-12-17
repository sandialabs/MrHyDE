/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for 
 large-scale multiphysics and multiscale systems.
************************************************************************/

// ========================================================================================
// x = deltat*b(stage)*P M_set^{-1} P rhs with the set's mass inverse, for explicitSolver and the explicit split adjoint
// ========================================================================================

template<class Node>
bool SolverManager<Node>::applyExplicitMassInverse(const size_t & set, vector_RCP & rhs, vector_RCP & x,
                                                   const size_t & stage) {
  Teuchos::TimeMonitor localtimer(*explicitMassInv[set].timer);

  // The (matrix-free) mass operators use the current physics set of the assembler
  assembler->updatePhysicsSet(set);

  ScalarT wt = deltat*butcher_b[set](stage);
  x->putScalar(0.0);

  // The mass solve keeps fixed DOFs only if rhs is zero there, but a rank that ghosts a fixed DOF without
  // owning its boundary side does not flag it, and the export sums its value in: P zeroes the owned fixed rows
  this->zeroExplicitFixedDOFs(set, rhs);

  const ExplicitMassInverse & minv = explicitMassInv[set];
  // No norm check: the polynomial maps zero to zero, and the apply stays free of global reductions
  if (minv.mode == ExplicitMassInverse::Mode::Chebyshev) {
    this->chebyshevMassInverse(set, minv, wt, rhs, x);
    return true;
  }

  Teuchos::Array<typename Teuchos::ScalarTraits<ScalarT>::magnitudeType> rnorm(1);
  rhs->norm2(rnorm);
  if (rnorm[0] <= 1.0e-100) {
    return false;
  }

  if (minv.mode != ExplicitMassInverse::Mode::Lumped) {
    rhs->scale(wt);
    if (minv.mode == ExplicitMassInverse::Mode::MatrixFreePCG) {
      this->matrixFreePCG(set, rhs, x, diagMass[set],
                          minv.tol,
                          minv.maxit);
    }
    else {
      if (minv.mode == ExplicitMassInverse::Mode::PCG) {
        this->PCG(set, explicitMass[set], rhs, x, diagMass[set],
                  minv.tol,
                  minv.maxit);
      }
      else {
        linalg->linearSolverL2(set, explicitMass[set], rhs, x);
      }
    }
  }
  else {
    typedef typename Node::execution_space LA_exec;
    auto x_view = x->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
    auto rhs_view = rhs->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
    auto dm_view = diagMass[set]->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
    parallel_for("explicit apply invdiag",
                 RangePolicy<LA_exec>(0,x_view.extent(0)),
                 MRHYDE_LAMBDA (const int k ) {
      x_view(k,0) = wt*rhs_view(k,0)/dm_view(k,0);
    });
  }
  return true;
}

// ========================================================================================
// A coefficient (permittivity, permeability) as one numeric constant over all blocks, as the
// explicit split adjoint and the E-only end terms of its objective need
// ========================================================================================

template<class Node>
ScalarT SolverManager<Node>::explicitSplitConstant(const string & name, string * fail) {
  ScalarT val = 0.0;
  for (size_t block=0; block<blocknames.size(); ++block) {
    Teuchos::ParameterList fs = blockFunctions(settings->sublist("Functions"), blocknames[block]);
    string sval = fs.get<string>(name,"1.0");
    ScalarT bval = 0.0;
    size_t pos = 0;
    try {
      bval = std::stod(sval, &pos);
    }
    catch (...) {
      pos = 0;
    }
    if (block == 0) {
      val = bval;
    }
    const bool numeric = (pos != 0 && sval.find_first_not_of(" ", pos) == string::npos);
    string need;
    if (!numeric) {
      need = "'" + name + "' to be a numeric constant, got '" + sval + "' on " + blocknames[block];
    }
    else if (std::abs(bval-val) > 1.0e-12*std::abs(val)) {
      need = "'" + name + "' to be the same in every block";
    }
    if (!need.empty() && fail != nullptr) {
      *fail += "\n  " + need;
      return 1.0;
    }
    TEUCHOS_TEST_FOR_EXCEPTION(!need.empty(), std::runtime_error,
                               "Error: the explicit split adjoint and objective require " + need + (numeric ? "." : ""));
  }
  return val;
}

// ========================================================================================
// Initial half step of the second-order E/B split (Yee start): B += (dt/2) P M_B^{-1} P r_B(E, B),
// with r_B evaluated as explicitSolver does for set 1 (stage = previous = B, so no time derivative)
// ========================================================================================

template<class Node>
void SolverManager<Node>::explicitHalfStepB(vector_RCP & E_over, vector_RCP & B_over) {

  // The worksets may not hold the stage, time and time step yet (they are set at each step)
  assembler->updateStage(0, current_time, deltat);

  vector_RCP r = linalg->getNewVector(1), du = linalg->getNewVector(1);
  if (explicit_cfg.curl_update) {
    this->applyExplicitCurl(E_over, du, deltat*butcher_b[1](0));
  }
  else {
    this->explicitLinearResidual(1, E_over, B_over, r, false);
    this->applyExplicitMassInverse(1, r, du); // du = dt*b(0) P M_B^{-1} P r, with b(0) = 1 (FWE on B)
  }

  vector_RCP du_over = du;
  if (linalg->getHaveOverlapped()) {
    du_over = linalg->getNewOverlappedVector(1);
    linalg->importVectorToOverlapped(1, du_over, du);
  }
  B_over->update(0.5, *du_over, 1.0);
}

// ========================================================================================
// du = -wt C_h E on the owned B rows from the overlapped E: wt M_B^{-1} r_B(E) of 'exact B update'
// ========================================================================================

template<class Node>
void SolverManager<Node>::applyExplicitCurl(vector_RCP & E_over, vector_RCP & du, const ScalarT & wt) {
  Teuchos::TimeMonitor localtimer(*explicitcurltimer);
  if (!explicit_curl_checked) {
    this->checkExplicitCurl();
  }
  explicitCurl->localApply(*E_over, *du, Teuchos::NO_TRANS, -wt, 0.0);
}

// ========================================================================================
// Start state of a forward sweep (see the declaration)
// ========================================================================================

template<class Node>
void SolverManager<Node>::setForwardStartState(vector<vector_RCP> & sol) {

  if (usestrongDBCs) {
    for (size_t set=0; set<sol.size(); ++set) {
      assembler->updatePhysicsSet(set);
      this->setDirichlet(set,sol[set]);
    }
  }
  if (fully_explicit && explicit_split_second_order) {
    // New vector: sol[1] may be the caller's initial or restart vector
    vector_RCP B_half = linalg->getNewOverlappedVector(1);
    B_half->assign(*(sol[1]));
    this->explicitHalfStepB(sol[0], B_half);
    sol[1] = B_half;
  }
}

// ========================================================================================
// vec = P vec: zero the owned fixed (Dirichlet) DOFs of a set, as explicitSolver does to its residual
// ========================================================================================

template<class Node>
void SolverManager<Node>::zeroExplicitFixedDOFs(const size_t & set, vector_RCP & vec) {
  TEUCHOS_TEST_FOR_EXCEPTION(set >= explicitFixedDOF.size(), std::runtime_error,
                             "Error: no explicit fixed-DOF flags for physics set " + std::to_string(set) + ".");
  typedef typename Node::execution_space LA_exec;
  auto fixed = explicitFixedDOF[set];
  auto vec_view = vec->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  parallel_for("explicit mask fixed DOFs",
               RangePolicy<LA_exec>(0,vec_view.extent(0)),
               MRHYDE_LAMBDA (const int k ) {
    if (fixed(k)) {
      vec_view(k,0) = 0.0;
    }
  });
}

// ========================================================================================
// Linear part of the explicit residual: res = r(x,y,p) with r = -R (what assembleRes returns),
// the physical source switched off by src_gate = 0 and zero time derivative for the current set.
// p defaults to zero discretized parameters. linear_part = false: the full residual, source included.
// ========================================================================================

template<class Node>
void SolverManager<Node>::explicitLinearResidual(const size_t & set, vector_RCP & x_over, vector_RCP & y_over,
                                                 vector_RCP & res, const bool & linear_part,
                                                 vector_RCP p_over) {

  assembler->updatePhysicsSet(set);

  vector_RCP pzero;
  if (params->num_discretized_params > 0) {
    pzero = linalg->getNewOverlappedParamVector();
    pzero->putScalar(0.0);
  }
  else {
    pzero = params->getDiscretizedParamsOver();
  }

  auto evalRes = [&](vector_RCP & u0, vector_RCP & u1, vector_RCP & pvec, vector_RCP & out) {
    vector<vector_RCP> lsol = {u0, u1};
    // stage = prev = current state, so the time derivative of this set vanishes (as in explicitSolver)
    vector<vector_RCP> lstage = {lsol[set]};
    vector<vector_RCP> lprev = {lsol[set]};
    vector<vector_RCP> zero_vec;
    vector_RCP res_over = linalg->getNewOverlappedVector(set);
    res_over->putScalar(0.0);
    matrix_RCP J_over;
    assembler->assembleRes(set, 0, lsol, lstage, lprev, zero_vec, zero_vec, zero_vec,
                           pvec, pzero, res_over, J_over, isTransient, current_time, deltat);
    if (linalg->getHaveOverlapped()) {
      linalg->exportVectorFromOverlapped(set, out, res_over);
    }
    else {
      out->assign(*res_over);
    }
  };

  if (Teuchos::is_null(p_over)) {
    p_over = pzero;
  }
  if (!linear_part) {
    evalRes(x_over, y_over, p_over, res);
    return;
  }

  // r is affine; its constant part (physical sources, nonzero boundary data) must be multiplied by
  // src_gate in the deck. With the gate at 0 the residual is the linear part itself; a constant term
  // left out would stay in the result (explicitSplitAdjoint checks for one in its first sweep). The guard restores the value the gate
  // had (already 0 inside the checkpointed second-order sweep of the Hessian).
  TEUCHOS_TEST_FOR_EXCEPTION(!params->isParameter("src_gate"), std::runtime_error,
    "Error: the explicit adjoint requires the inactive scalar parameter 'src_gate' "
    "(wrap the physical source as src_gate*(...) in Functions).");
  ScalarParamGuard<decltype(params)> gate_guard(params, "src_gate", true);
  evalRes(x_over, y_over, p_over, res);
}

// ========================================================================================
// AD-free discrete adjoint of the fully explicit E/B split
//
// Forward (E = set 0, B = set 1, one explicit stage each, r = -R from assembleRes):
//   E^{n+1} = E^n + dt M_E^{-1} r_E(E^n, B^n, p_n, t_n + c_E dt)
//   B^{n+1} = B^n + dt M_B^{-1} r_B(E^{n+1})
// with (3D maxwell) R_E = (1/eps)(S E + F p + g) - 1/(mu eps) K B and R_B = C E, C = K^T.
// c_E is the Butcher c of the E set: 0 for FWE; FWE-midpoint (A = 0, b = 1, c = 1/2, set by
// 'explicit split second order: true') evaluates the source g at the midpoint t_{n+1/2}, which
// makes the source term second order. The sweep uses
// the linear residual r^lin, which has no source, so it holds for any c_E as long as sigma, eps and
// mu do not depend on t.
// With the averaged loss ('averaged loss: true' on the E set), sigma E is taken as sigma (E^n + E^{n+1})/2,
// which turns the E step into M~_E (E^{n+1} - E^n) = dt r_E(E^n, ...) with M~_E = M_E + dt/2 M_c (setupAveragedLoss).
// M~_E is symmetric and r_E keeps the full -(1/eps) S E^n, so the sweep below holds with M_E read as M~_E;
// applyExplicitMassInverse applies M~_E once the loss term is built.
// With strong Dirichlet conditions, dt M^{-1} stands for dt P M^{-1} P, P the projection onto the
// free DOFs (explicitSolver zeroes the residual on fixed DOFs and the mass solve keeps them fixed).
// This operator is symmetric, so the sweep below holds unchanged with applyExplicitMassInverse
// applying P; mu_E vanishes on fixed DOFs. Dirichlet data do not depend on p, so they drop out.
// Objective (integrated control, t=0 skipped):
//   J = sum_{n=1}^N dt w int_obs 0.5 eps |E^n|^2 + 0.5/mu |B^n|^2.
// With 'explicit split second order: true', B^n ~ B(t_{n+1/2}) and J takes the leapfrog time rule,
// the trapezoid rule on E and the midpoint rule on B (see transientSolver):
//   J = sum_{n=0}^N w_n w int_obs 0.5 eps |E^n|^2 + sum_{m=0}^{N-1} dt w int_obs 0.5/mu |B^m|^2,
// with the time weights w_0 = w_N = dt/2, w_n = dt otherwise (w alone is the objective weight), so dJ/dE^n = g_E(w_n E^n) and dJ/dB^n = [n<N] g_B(dt B^n). The
// n = 0 terms hold E^0 and the stored B^0 = B(0) + (dt/2) M_B^{-1} r_B(E(0)) (explicitHalfStepB), which
// depend on neither p nor a later state, so they and the half step add nothing to the sweep.
// Backward sweep, n = N,...,1, with Ebar^{N+1} = Bbar^{N+1} = mu_E^{N+1} = 0:
//   Bbar^n  = dJ/dB^n + Bbar^{n+1} - 1/(mu eps) r_B(mu_E^{n+1})          [= ... + 1/(mu eps) K^T mu_E]
//   mu_B^n  = dt M_B^{-1} Bbar^n
//   Ebar^n  = dJ/dE^n + Ebar^{n+1} + r_E^lin(mu_E^{n+1}, -mu eps mu_B^n)  [= ... - (1/eps) S mu_E - C^T mu_B]
//   mu_E^n  = dt M_E^{-1} Ebar^n
//   dJ/dp_{n-1} = -(1/eps) F^T mu_E^n
// With 'exact B update: true', dt M_B^{-1} r_B(E) is -dt C_h E with the discrete curl C_h (M_B C_h = C),
// so mu_B is not formed and the term -C^T mu_B is -dt C_h^T Bbar^n.
// r^lin is the residual with zero control and zero source (explicitLinearResidual, which holds
// src_gate at 0 while it evaluates the residual).
// Requires constant eps and mu, no Neumann (ABC) condition on B, the EM-energy objective (checkExplicitForms), and a deck
// that multiplies by src_gate every term independent of (E, B, p), such as sources and nonzero boundary
// data: a term left out would stay in r^lin. The first sweep of a run checks this at every step time.
//
// Hessian-vector products (incrementalAdjointModel): the scheme is affine in (E, B, p) and J is a
// homogeneous quadratic in (E, B), so H v = -(1/eps) F^T mu_E with the same sweep driven by
// dJ/du at the tangent states w = (dE, dB) instead of the forward states. incrementalForwardModel
// computes w with the explicit forward itself (control v, physical source gated off by src_gate)
// and stores it in incr_soln. Its strong Dirichlet data come from the deck, so they must be zero.
// ========================================================================================

template<class Node>
void SolverManager<Node>::explicitSplitAdjoint(MrHyDE_OptVector & gradient) {

  debugger->print(1, "******** Starting SolverManager::explicitSplitAdjoint ...");

  // ---------------------------- checks ----------------------------

  // setupExplicitSplit checked the input and read eps and mu only for the analysis types adjointRequested lists
  TEUCHOS_TEST_FOR_EXCEPTION(!explicit_cfg.adjoint, std::runtime_error,
                             "Error: the explicit split adjoint ran without its setup check; add this analysis type to SolverManager::adjointRequested.");
  if (!postproc->explicit_forms_checked) {
    this->checkExplicitForms();
  }
  // The forward builds M~_E on its first E solve; without it the sweep would use M_E
  TEUCHOS_TEST_FOR_EXCEPTION(averaged_loss && !averaged_loss_ready, std::runtime_error,
                             "Error: the explicit adjoint found the averaged loss on but its mass term not built.");

  // eps and mu are the same numeric constant in every block (C = K^T up to 1/(mu eps))
  ScalarT eps = explicit_cfg.eps;
  ScalarT mu = explicit_cfg.mu;

  // Second-order adjoint: the sweep runs on the tangent states
  bool incremental = postproc->is_incremental_adjoint;
  auto & soln_source = incremental ? postproc->incr_soln : postproc->soln;
  int store_index = 0;
  size_t numFwdSteps = 0;
  if (use_checkpointing) {
    // Nothing is stored: the states are recomputed from checkpoints (see "forward states" below)
    TEUCHOS_TEST_FOR_EXCEPTION(forward_step_cut, std::runtime_error,
                               "Error: the explicit adjoint requires a fixed time step (no time step cuts).");
    TEUCHOS_TEST_FOR_EXCEPTION(use_restart, std::runtime_error,
                               "Error: the checkpointed explicit adjoint does not support a restart solution "
                               "(the forward sweep steps the restart vectors in place).");
    // Count the steps as the loop of transientSolver takes them
    const ScalarT timetol = final_time*1.0e-6;
    ScalarT step_time = initial_time;
    while (step_time < final_time - timetol) {
      step_time += deltat;
      ++numFwdSteps;
    }
    TEUCHOS_TEST_FOR_EXCEPTION(numFwdSteps < 1, std::runtime_error,
                               "Error: the checkpointed explicit adjoint needs at least one time step.");
  }
  else {
    numFwdSteps = soln_source[0]->getTotalTimes(store_index)-1;
    TEUCHOS_TEST_FOR_EXCEPTION(soln_source[1]->getTotalTimes(store_index)-1 != numFwdSteps, std::runtime_error,
                               "Error: the explicit adjoint requires the forward solution of both sets at every time step.");
    for (size_t n=1; n<=numFwdSteps; ++n) {
      ScalarT dtn = soln_source[0]->getSpecificTime(store_index, n) - soln_source[0]->getSpecificTime(store_index, n-1);
      TEUCHOS_TEST_FOR_EXCEPTION(std::abs(dtn-deltat) > 1.0e-8*deltat, std::runtime_error,
                                 "Error: the explicit adjoint requires a fixed time step (no time step cuts).");
    }
  }

  // ---------------------------- helpers ----------------------------

  bool have_over = linalg->getHaveOverlapped();
  auto toOverlapped = [&](const size_t & set, vector_RCP & over, vector_RCP & owned) {
    if (have_over) {
      linalg->importVectorToOverlapped(set, over, owned);
    }
    else {
      over->assign(*owned);
    }
  };

  // Forward states (overlapped), adjoint vectors (owned) and mass-scaled adjoints (overlapped)
  vector<vector_RCP> u_n = {linalg->getNewOverlappedVector(0), linalg->getNewOverlappedVector(1)};
  vector_RCP & E_n = u_n[0], & B_n = u_n[1];
  vector_RCP Ebar = linalg->getNewVector(0), Ebar_next = linalg->getNewVector(0);
  vector_RCP Bbar = linalg->getNewVector(1), Bbar_next = linalg->getNewVector(1);
  vector_RCP muE = linalg->getNewVector(0), muB = linalg->getNewVector(1);
  vector_RCP muE_over = linalg->getNewOverlappedVector(0), muE_next_over = linalg->getNewOverlappedVector(0);
  vector_RCP muB_over = linalg->getNewOverlappedVector(1), zero_B_over = linalg->getNewOverlappedVector(1);
  vector_RCP rhsE = linalg->getNewVector(0), rhsB = linalg->getNewVector(1);
  vector_RCP resE = linalg->getNewVector(0), resB = linalg->getNewVector(1);
  vector_RCP sens;
  if (params->num_discretized_params > 0) {
    sens = linalg->getNewParamVector();
  }
  Ebar_next->putScalar(0.0);
  Bbar_next->putScalar(0.0);
  muE_next_over->putScalar(0.0);
  zero_B_over->putScalar(0.0);

  // Weight of E^n (n >= 1) in J: dt, or dt/2 at n = N with the second-order split (trapezoid rule on E)
  auto wE = [&](const size_t & m) -> ScalarT {
    return (explicit_split_second_order && m == numFwdSteps) ? 0.5*deltat : deltat;
  };

  if (!incremental && explicit_cfg.operator_check) {
    this->checkExplicitAdjointOperators(numFwdSteps, resE, resB, zero_B_over);
  }

  // ---------------------------- forward states ----------------------------

  // The sweep needs the forward state (E^n, B^n) and its time t_n for n = N, N-1, ..., 1, in that order.
  // Stored: read it back. Checkpointed: a Revolve (Algorithm 799) schedule keeps num_checkpoints states and
  // recomputes the others from the nearest one, starting from the copy the forward sweep kept of its start
  // state (forward_start_state), or for the tangent sweep from zero through setForwardStartState, as the
  // tangent forward starts. The recomputed steps repeat the forward operations in the same order, so the
  // states are the forward ones bit for bit.
  ExplicitRecomputeState<Node> & rc = explicit_recompute;
  rc = ExplicitRecomputeState<Node>();
  rc.carried_time = initial_time;
  if (use_checkpointing) {
    rc.schedule = std::make_unique<Revolve>(static_cast<int>(numFwdSteps), num_checkpoints);
    // Revolve keeps checkpoints at distinct steps 0..N-1, so more than N slots are never used
    const int num_slots = std::min(num_checkpoints, static_cast<int>(numFwdSteps));
    rc.ckpt.resize(num_slots);
    rc.ckpt_time.assign(num_slots, initial_time);
    for (int slot=0; slot<num_slots; ++slot) {
      for (size_t set=0; set<setnames.size(); ++set) {
        rc.ckpt[slot].push_back(linalg->getNewOverlappedVector(set));
      }
    }
    for (size_t set=0; set<setnames.size(); ++set) {
      rc.stepped.push_back(linalg->getNewOverlappedVector(set));
      vector<vector_RCP> c_prev;
      for (int step=0; step<maxnumsteps[set]; ++step) {
        c_prev.push_back(linalg->getNewOverlappedVector(set));
      }
      rc.step_prev.push_back(c_prev);
    }
    if (incremental) {
      // The tangent sweep starts from zero (incrementalForwardModel), then gets the same start treatment
      SweepScope forward(*this);
      current_time = initial_time;
      for (size_t set=0; set<setnames.size(); ++set) {
        rc.carried.push_back(linalg->getNewOverlappedVector(set));
        rc.carried[set]->putScalar(0.0);
      }
      this->setForwardStartState(rc.carried);
    }
    else {
      TEUCHOS_TEST_FOR_EXCEPTION(forward_start_state.size() != setnames.size(), std::runtime_error,
                                 "Error: the checkpointed explicit adjoint found no start state from a forward sweep.");
      for (size_t set=0; set<setnames.size(); ++set) {
        rc.carried.push_back(linalg->getNewOverlappedVector(set));
        rc.carried[set]->assign(*(forward_start_state[set]));
      }
    }
    num_forward_solves = 0;
  }

  // ---------------------------- backward sweep ----------------------------

  // Once per run, in the first sweep: with src_gate at 0 the residual at zero state and control must
  // vanish at the step times t_N, ..., t_1 the sweep uses and at t_0, where the Hessian's tangent forward
  // (incrementalForwardModel, gate at 0) takes its first step and the half step. Otherwise the deck has a
  // term that depends on none of (E, B, p) without the gate (a source, nonzero boundary data), which would
  // stay in r^lin and give a wrong derivative.
  const bool check_gate = !explicit_gate_checked;
  vector_RCP zero_E_gate;
  if (check_gate) {
    zero_E_gate = linalg->getNewOverlappedVector(0);
    zero_E_gate->putScalar(0.0);
  }

  for (size_t timeiter=0; timeiter<numFwdSteps; ++timeiter) {

    size_t n = numFwdSteps-timeiter;

    if (Comm->getRank() == 0 && verbosity > 0) {
      cout << endl << endl << "*******************************************************" << endl;
      cout << endl << "**** Beginning Explicit Split Adjoint Time Step " << timeiter << " (forward state " << n << ")" << endl;
      cout << "*******************************************************" << endl << endl << endl;
    }

    ScalarT t_n = 0.0;
    this->explicitForwardState(n, u_n, t_n);

    // The linear residual parts do not depend on time; t_n is the time of the forward step n -> n+1
    current_time = t_n;
    postproc->setTimeIndex(n);
    assembler->updateStage(0, current_time, deltat);

    if (check_gate) {
      this->checkExplicitSourceGate(current_time, zero_E_gate, zero_B_over);
    }

    // Bbar^n = dJ/dB^n + Bbar^{n+1} - 1/(mu eps) r_B(mu_E^{n+1})
    // (second-order split: B^n enters J at the record t_{n+1}, so B^N does not enter)
    Bbar->putScalar(0.0);
    if (!explicit_split_second_order || n < numFwdSteps) {
      postproc->addEnergyObjectiveGradState(1, B_n, deltat/mu, Bbar);
    }
    Bbar->update(1.0, *Bbar_next, 1.0);
    this->explicitLinearResidual(1, muE_next_over, zero_B_over, resB);
    Bbar->update(-1.0/(mu*eps), *resB, 1.0);

    // mu_B^n = dt M_B^{-1} Bbar^n
    const bool curl = explicit_cfg.curl_update;
    if (!curl) {
      rhsB->assign(*Bbar);
      this->applyExplicitMassInverse(1, rhsB, muB);
      toOverlapped(1, muB_over, muB);
      muB_over->scale(-mu*eps);
    }

    // Ebar^n = dJ/dE^n + Ebar^{n+1} + r_E^lin(mu_E^{n+1}, -mu eps mu_B^n)
    Ebar->putScalar(0.0);
    postproc->addEnergyObjectiveGradState(0, E_n, wE(n)*eps, Ebar);
    Ebar->update(1.0, *Ebar_next, 1.0);
    this->explicitLinearResidual(0, muE_next_over, curl ? zero_B_over : muB_over, resE);
    Ebar->update(1.0, *resE, 1.0);
    if (curl) {
      // dB^n/dE^n = -dt C_h, so Ebar^n gets -dt C_h^T Bbar^n in place of the mu_B term
      explicitCurl->apply(*Bbar, *Ebar, Teuchos::TRANS, -deltat*butcher_b[1](0), 1.0);
    }

    // mu_E^n = dt M_E^{-1} Ebar^n
    rhsE->assign(*Ebar);
    this->applyExplicitMassInverse(0, rhsE, muE);
    toOverlapped(0, muE_over, muE);

    // dJ/dp_{n-1} = -(1/eps) F^T mu_E^n + dt R'(p_{n-1}) (the record at t_n sees slot n-1)
    if (params->num_discretized_params > 0) {
      postproc->computeControlTranspose(muE_over, -1.0/eps, explicit_cfg.control_block, sens);
      auto disc_grad = gradient.getField();
      vector_RCP curr_grad = gradient.haveDynamicField() ? disc_grad[n-1]->getVector() : disc_grad[0]->getVector();
      params->toControl(*sens, *curr_grad, true);
      params->updateDynamicParams(n-1);
      vector_RCP p_slot = params->getDiscretizedParamsOver();
      sens->putScalar(0.0);
      postproc->addRegularizationGradParam(p_slot, deltat, sens);
      params->toControl(*sens, *curr_grad, true);
    }

    std::swap(Ebar, Ebar_next);
    std::swap(Bbar, Bbar_next);
    std::swap(muE_over, muE_next_over);

    is_final_time = false;
  }

  if (check_gate) {
    const ScalarT t_last = current_time;
    current_time = initial_time;
    assembler->updateStage(0, current_time, deltat);
    this->checkExplicitSourceGate(current_time, zero_E_gate, zero_B_over);
    current_time = t_last;
    assembler->updateStage(0, current_time, deltat);
    explicit_gate_checked = true;
    if (Comm->getRank() == 0) {
      cout << "[EXPLICIT-SRC-GATE] residual at zero state and control is 0 with src_gate = 0 for all "
           << numFwdSteps + 1 << " step times t_0, ..., t_N" << endl;
    }
  }

  if (use_checkpointing && Comm->getRank() == 0) {
    // States held in full storage should be 0: that is the memory saving
    size_t stored[2] = {0, 0};
    for (size_t set=0; set<2; ++set) {
      vector<vector<ScalarT> > all_times = soln_source[set]->extractAllTimes();
      stored[set] = all_times.size() > 0 ? all_times[0].size() : 0;
    }
    cout << "[EXPLICIT-CHECKPOINT] " << (incremental ? "tangent" : "forward") << " states: steps " << numFwdSteps
         << ", checkpoints " << num_checkpoints << ", steps recomputed " << num_forward_solves
         << " (Revolve minimum " << numFwdSteps + Revolve::minExtraForwardSteps(numFwdSteps, num_checkpoints)
         << "), states in storage " << stored[0] << " E, " << stored[1] << " B" << endl;
  }

  if (!incremental && explicit_cfg.operator_check && params->num_discretized_params > 0) {
    this->checkExplicitAdjointTangent(gradient, numFwdSteps, resE, resB, zero_B_over);
  }

  // Free the checkpoints before the next forward sweep
  explicit_recompute = ExplicitRecomputeState<Node>();

  debugger->print(1, "******** Finished SolverManager::explicitSplitAdjoint");
}

// ========================================================================================
// One recomputed forward step of the checkpointed explicit adjoint (see the declaration)
// ========================================================================================

template<class Node>
void SolverManager<Node>::explicitRecomputeStep(vector<vector_RCP> & u, const int j, const ScalarT t_prev, const ScalarT dt) {
  current_time = t_prev;
  deltat = dt;
  params->updateDynamicParams(j-1);
  assembler->updateTimeStep(j-1);
  int status = 0;
  for (size_t set=0; set<u.size(); ++set) {
    status += this->takeForwardStep(set, u, explicit_recompute.step_prev[set], j-1);
  }
  TEUCHOS_TEST_FOR_EXCEPTION(status != 0, std::runtime_error,
                             "Error: a forward step failed while the explicit adjoint recomputed it from a checkpoint.");
  ++num_forward_solves;
}

// ========================================================================================
// Forward states of the explicit adjoint sweep (see the declaration)
// ========================================================================================

template<class Node>
void SolverManager<Node>::explicitForwardState(const size_t n, vector<vector_RCP> & u_n, ScalarT & t_n) {
  if (!use_checkpointing) {
    auto & soln_source = postproc->is_incremental_adjoint ? postproc->incr_soln : postproc->soln;
    int store_index = 0;
    for (size_t set=0; set<u_n.size(); ++set) {
      bool fnd = soln_source[set]->extract(u_n[set], n);
      TEUCHOS_TEST_FOR_EXCEPTION(!fnd, std::runtime_error, "Error: MrHyDE was not able to find the forward solution for the explicit adjoint");
    }
    t_n = soln_source[0]->getSpecificTime(store_index, n);
    return;
  }
  ExplicitRecomputeState<Node> & rc = explicit_recompute;
  SweepScope forward(*this);
  while (true) {
    const int prev_position = rc.schedule->getRangeStart();
    RevolveAction action = rc.schedule->next();
    if (action == RevolveAction::Advance) {
      for (int k=prev_position+1; k<=rc.schedule->getRangeStart(); ++k) {
        this->explicitRecomputeStep(rc.carried, k, rc.carried_time, deltat);
        rc.carried_time += deltat;
      }
    }
    else if (action == RevolveAction::Store) {
      // next() has already claimed the slot, so the count points one past it
      const int slot = rc.schedule->getNumCheckpointsStored() - 1;
      TEUCHOS_TEST_FOR_EXCEPTION(slot < 0 || slot >= static_cast<int>(rc.ckpt.size()), std::runtime_error,
                                 "Error: the Revolve schedule stored checkpoint " + std::to_string(slot) +
                                 ", but the explicit adjoint has " + std::to_string(rc.ckpt.size()) + " slots.");
      for (size_t set=0; set<rc.carried.size(); ++set) {
        rc.ckpt[slot][set]->assign(*(rc.carried[set]));
      }
      rc.ckpt_time[slot] = rc.carried_time;
    }
    else if (action == RevolveAction::Restore) {
      const int slot = rc.schedule->getNumCheckpointsStored() - 1;
      for (size_t set=0; set<rc.carried.size(); ++set) {
        rc.carried[set]->assign(*(rc.ckpt[slot][set]));
      }
      rc.carried_time = rc.ckpt_time[slot];
    }
    else if (action == RevolveAction::FirstReverse || action == RevolveAction::Reverse) {
      // A reversal at range_start hands over step k = range_start + 1, one step past the carried state
      const int k = rc.schedule->getRangeStart() + 1;
      TEUCHOS_TEST_FOR_EXCEPTION(k != static_cast<int>(n), std::runtime_error,
                                 "Error: the Revolve schedule reversed step " + std::to_string(k) +
                                 ", but the explicit adjoint needs step " + std::to_string(n) + ".");
      for (size_t set=0; set<rc.carried.size(); ++set) {
        rc.stepped[set]->assign(*(rc.carried[set]));
      }
      this->explicitRecomputeStep(rc.stepped, k, rc.carried_time, deltat);
      for (size_t set=0; set<u_n.size(); ++set) {
        u_n[set]->assign(*(rc.stepped[set]));
      }
      t_n = rc.carried_time + deltat;
      return;
    }
    else {
      TEUCHOS_TEST_FOR_EXCEPTION(true, std::runtime_error,
                                 "Error: the Revolve schedule stopped (status " + std::to_string(rc.schedule->getStatus()) +
                                 ") before the explicit adjoint reached step " + std::to_string(n) + ".");
    }
  }
}
