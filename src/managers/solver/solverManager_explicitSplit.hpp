/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for 
 large-scale multiphysics and multiscale systems.
************************************************************************/

// ========================================================================================
// x = deltat*b(0)*P M_set^{-1} P rhs, using the same mass operator and fixed DOFs as explicitSolver
// ========================================================================================

template<class Node>
void SolverManager<Node>::applyExplicitMassInverse(const size_t & set, vector_RCP & rhs, vector_RCP & x) {

  // The (matrix-free) mass operators use the current physics set of the assembler
  assembler->updatePhysicsSet(set);

  ScalarT wt = deltat*butcher_b[set](0);
  x->putScalar(0.0);

  // explicitSolver zeroes the residual on fixed DOFs before its mass solve, so the update is
  // dt P M^{-1} P r with P the projection onto the free DOFs; apply the same P here
  this->zeroExplicitFixedDOFs(set, rhs);

  Teuchos::Array<typename Teuchos::ScalarTraits<ScalarT>::magnitudeType> rnorm(1);
  rhs->norm2(rnorm);
  if (rnorm[0] <= 1.0e-100) {
    return;
  }

  if (!assembler->lump_mass) {
    rhs->scale(wt);
    if (assembler->matrix_free) {
      this->matrixFreePCG(set, rhs, x, diagMass[set],
                          explicit_cfg.mass_tol,
                          explicit_cfg.mass_maxit);
    }
    else {
      if (use_custom_PCG) {
        this->PCG(set, explicitMass[set], rhs, x, diagMass[set],
                  explicit_cfg.mass_tol,
                  explicit_cfg.mass_maxit);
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
    parallel_for("explicit adjoint apply invdiag",
                 RangePolicy<LA_exec>(0,x_view.extent(0)),
                 MRHYDE_LAMBDA (const int k ) {
      x_view(k,0) = wt*rhs_view(k,0)/dm_view(k,0);
    });
  }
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
  this->explicitLinearResidual(1, E_over, B_over, r, false);
  this->applyExplicitMassInverse(1, r, du); // du = dt*b(0) P M_B^{-1} P r, with b(0) = 1 (FWE on B)

  vector_RCP du_over = du;
  if (linalg->getHaveOverlapped()) {
    du_over = linalg->getNewOverlappedVector(1);
    linalg->importVectorToOverlapped(1, du_over, du);
  }
  B_over->update(0.5, *du_over, 1.0);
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
// r^lin is the residual with zero control and zero source (explicitLinearResidual, which holds
// src_gate at 0 while it evaluates the residual).
// Requires constant eps and mu, no Neumann (ABC) condition on B, the EM-energy objective, and a deck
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
  auto extractState = [&](const size_t & set, vector_RCP & vec, const size_t & index) {
    bool fnd = soln_source[set]->extract(vec, index);
    TEUCHOS_TEST_FOR_EXCEPTION(!fnd, std::runtime_error, "Error: MrHyDE was not able to find the forward solution for the explicit adjoint");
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

  // Optional checks ('explicit adjoint operator check: true' in Solver) of what the sweep relies on,
  // run with the gradient only (the forward states and objective values belong to the first-order sweep).
  // With random vectors x, y, d (and a, b in either set):
  //   C = K^T:      -<r_B(x), y> = mu eps <x, r_E^lin(0, y)>
  //   S symmetric:  <r_E^lin(x1, 0), x2> = <x1, r_E^lin(x2, 0)>
  //   F^T:          <-(1/eps) F^T x, d> = <x, r_E^lin(0, 0; d)>
  //   M symmetric:  <dt M^{-1} a, b> = <a, dt M^{-1} b>
  //   CFL:          dt^2 lambda_max(M_E^{-1} K M_B^{-1} C)/(mu eps) <= 4 (symplectic Euler stability)
  //   averaged loss: (M~_E - M_E) E^N vs -(dt/2) r_E^lin(E^N, 0) at the final state, which has reached the
  //                 conductive region; they differ because M_c uses element averages of sigma/eps and the mass
  //                 quadrature (Gauss-Lobatto when sparsified), while r_E has sigma at the residual's quadrature
  //                 points
  //   half step:    stored B^0 - B(0) = (dt/2) M_B^{-1} r_B(E^0) (second-order split only)
  // With the stored forward states at n = N/2:
  //   forward step: E^{n+1} - E^n = dt M_E^{-1} r_E(E^n, B^n; p_n),  B^{n+1} - B^n = dt M_B^{-1} r_B(E^{n+1})
  //   objective:    <dJ/dE^n, E^n> + <dJ/dB^n, B^n> = 2 dt J_n  (J_n is quadratic; with the second-order
  //                 split the record at t_n holds B^{n-1}, so B^n reads B^{n-1} there for n > 0)
  // and, after the sweep, a tangent test of the whole adjoint (see below).
  if (!incremental && explicit_cfg.operator_check) {
    // Random states are zero on fixed DOFs, like the forward states (rows of fixed DOFs are not
    // assembled consistently, see explicitSolver)
    auto randOver = [&](const size_t & set, vector_RCP & owned, vector_RCP & over) {
      owned->randomize();
      this->zeroExplicitFixedDOFs(set, owned);
      toOverlapped(set, over, owned);
    };
    auto dotp = [](vector_RCP & a, vector_RCP & b) {
      Teuchos::Array<ScalarT> d(1);
      a->dot(*b, d);
      return d[0];
    };
    vector_RCP x1 = linalg->getNewVector(0), x2 = linalg->getNewVector(0), y1 = linalg->getNewVector(1), y2 = linalg->getNewVector(1);
    vector_RCP x1o = linalg->getNewOverlappedVector(0), x2o = linalg->getNewOverlappedVector(0);
    vector_RCP y1o = linalg->getNewOverlappedVector(1), zero_E_over = linalg->getNewOverlappedVector(0);
    zero_E_over->putScalar(0.0);
    randOver(0, x1, x1o);
    randOver(0, x2, x2o);
    randOver(1, y1, y1o);
    y2->randomize();
    current_time = soln_source[0]->getSpecificTime(store_index, 0);
    assembler->updateStage(0, current_time, deltat);

    this->explicitLinearResidual(1, x1o, zero_B_over, resB);
    ScalarT lhsC = -dotp(resB, y1);
    this->explicitLinearResidual(0, zero_E_over, y1o, resE);
    ScalarT rhsC = mu*eps*dotp(x1, resE);

    this->explicitLinearResidual(0, x1o, zero_B_over, resE);
    ScalarT lhsS = dotp(resE, x2);
    this->explicitLinearResidual(0, x2o, zero_B_over, resE);
    ScalarT rhsS = dotp(x1, resE);

    ScalarT lhsF = 0.0, rhsF = 0.0;
    if (params->num_discretized_params > 0) {
      vector_RCP d = linalg->getNewParamVector(), d_over = linalg->getNewOverlappedParamVector();
      d->randomize();
      d_over->putScalar(0.0);
      d_over->doImport(*d, *(linalg->param_importer), Tpetra::INSERT);
      vector_RCP s = linalg->getNewParamVector();
      postproc->computeControlTranspose(x1o, -1.0/eps, explicit_cfg.control_block, s);
      lhsF = dotp(s, d);
      this->explicitLinearResidual(0, zero_E_over, zero_B_over, resE, true, d_over);
      rhsF = dotp(x1, resE);
    }
    
    // CFL: power iteration on x <- -A_E r_E^lin(0, A_B r_B(x)) = dt^2/(mu eps) M_E^{-1} K M_B^{-1} C x
    ScalarT lam = 0.0;
    {
      vector_RCP x = linalg->getNewVector(0), xo = linalg->getNewOverlappedVector(0);
      vector_RCP y = linalg->getNewVector(1), yo = linalg->getNewOverlappedVector(1), z = linalg->getNewVector(0);
      randOver(0, x, xo);
      for (int it=0; it<300; ++it) {
        Teuchos::Array<ScalarT> nx(1), nz(1);
        x->norm2(nx);
        this->explicitLinearResidual(1, xo, zero_B_over, resB);
        this->applyExplicitMassInverse(1, resB, y);
        toOverlapped(1, yo, y);
        this->explicitLinearResidual(0, zero_E_over, yo, resE);
        this->applyExplicitMassInverse(0, resE, z);
        z->scale(-1.0);
        z->norm2(nz);
        lam = nz[0]/nx[0];
        x->assign(*z);
        x->scale(1.0/nz[0]);
        toOverlapped(0, xo, x);
      }
    }

    vector<ScalarT> lhsM(2), rhsM(2);
    for (size_t set=0; set<2; ++set) {
      vector_RCP a = (set == 0) ? x1 : y1, b = (set == 0) ? x2 : y2;
      vector_RCP r = linalg->getNewVector(set), xa = linalg->getNewVector(set), xb = linalg->getNewVector(set);
      r->assign(*a);
      this->applyExplicitMassInverse(set, r, xa);
      r->assign(*b);
      this->applyExplicitMassInverse(set, r, xb);
      lhsM[set] = dotp(xa, b);
      rhsM[set] = dotp(a, xb);
    }
    // Averaged loss at the final state: (M~_E - M_E) E^N, with M_E from the mass apply with the loss
    // weights switched off, against the loss term of the residual, -(dt/2) r_E^lin(E^N, 0). Fixed DOFs are
    // zeroed in both (their rows are not used by the update).
    bool checkLoss = averaged_loss && averaged_loss_set == 0 && averaged_loss_ready;
    ScalarT lossDiff = 0.0, lossNorm = 0.0, lossMassNorm = 0.0;
    if (checkLoss) {
      vector_RCP Ef = linalg->getNewOverlappedVector(0);
      extractState(0, Ef, numFwdSteps);
      vector_RCP qo = linalg->getNewOverlappedVector(0), q0o = linalg->getNewOverlappedVector(0);
      vector_RCP q = linalg->getNewVector(0), q0 = linalg->getNewVector(0);
      assembler->updatePhysicsSet(0);  // the mass apply uses the current set's offsets
      qo->putScalar(0.0);
      assembler->applyMassMatrixFree(0, Ef, qo);
      int loss_set = assembler->averaged_loss_set;
      assembler->averaged_loss_set = -1;
      q0o->putScalar(0.0);
      assembler->applyMassMatrixFree(0, Ef, q0o);
      assembler->averaged_loss_set = loss_set;
      if (have_over) {
        q->putScalar(0.0);
        q0->putScalar(0.0);
        linalg->exportVectorFromOverlapped(0, q, qo);
        linalg->exportVectorFromOverlapped(0, q0, q0o);
      }
      else {
        q->assign(*qo);
        q0->assign(*q0o);
      }
      q->update(-1.0, *q0, 1.0);
      this->explicitLinearResidual(0, Ef, zero_B_over, resE);
      resE->scale(-0.5*deltat);
      this->zeroExplicitFixedDOFs(0, q);
      this->zeroExplicitFixedDOFs(0, resE);
      Teuchos::Array<ScalarT> nrm(1);
      q->norm2(nrm);
      lossMassNorm = nrm[0];
      resE->norm2(nrm);
      lossNorm = nrm[0];
      q->update(-1.0, *resE, 1.0);
      q->norm2(nrm);
      lossDiff = nrm[0];
    }
    // Initial half step (second-order split): stored B^0 = B(0) + (dt/2) M_B^{-1} r_B(E^0, B(0)) and stored
    // E^0 = E(0), with E(0) and B(0) rebuilt from the initial conditions as transientSolver gets them
    // (skipped on restart: setInitial then returns the restart vectors, which the forward has stepped in place)
    ScalarT halfErr = 0.0, halfNorm = 0.0, initErrE = 0.0;
    bool checkHalf = explicit_split_second_order && !use_restart;
    if (checkHalf) {
      bool adj = is_adjoint;
      is_adjoint = false;
      vector<vector_RCP> init = this->setInitial();
      is_adjoint = adj;
      if (usestrongDBCs) {
        for (size_t set=0; set<2; ++set) {
          assembler->updatePhysicsSet(set);
          this->setDirichlet(set, init[set]);
        }
      }
      vector_RCP E0 = linalg->getNewOverlappedVector(0), B0 = linalg->getNewOverlappedVector(1);
      extractState(0, E0, 0);
      extractState(1, B0, 0);
      vector_RCP r = linalg->getNewVector(1), du = linalg->getNewVector(1);
      this->explicitLinearResidual(1, E0, init[1], r, false);
      this->applyExplicitMassInverse(1, r, du);
      vector_RCP e = linalg->getNewVector(0), e0 = linalg->getNewVector(0);
      vector_RCP b = linalg->getNewVector(1), b0 = linalg->getNewVector(1);
      if (have_over) {
        linalg->exportVectorFromOverlappedReplace(0, e, E0);
        linalg->exportVectorFromOverlappedReplace(0, e0, init[0]);
        linalg->exportVectorFromOverlappedReplace(1, b, B0);
        linalg->exportVectorFromOverlappedReplace(1, b0, init[1]);
      }
      else {
        e->assign(*E0);
        e0->assign(*(init[0]));
        b->assign(*B0);
        b0->assign(*(init[1]));
      }
      Teuchos::Array<ScalarT> nrm(1);
      e->update(-1.0, *e0, 1.0);
      e->norm2(nrm);
      initErrE = nrm[0];
      b->update(-1.0, *b0, 1.0);
      b->norm2(nrm);
      halfNorm = nrm[0];
      b->update(-0.5, *du, 1.0);
      b->norm2(nrm);
      halfErr = nrm[0];
    }
    // Forward step and objective at n = N/2
    ScalarT stepErr[2] = {0.0, 0.0}, stepNorm[2] = {0.0, 0.0}, objCheck[2] = {0.0, 0.0};
    {
      size_t n = numFwdSteps/2;
      vector_RCP En = linalg->getNewOverlappedVector(0), Bn = linalg->getNewOverlappedVector(1);
      vector_RCP Enp = linalg->getNewOverlappedVector(0), Bnp = linalg->getNewOverlappedVector(1);
      extractState(0, En, n);
      extractState(1, Bn, n);
      extractState(0, Enp, n+1);
      extractState(1, Bnp, n+1);
      current_time = soln_source[0]->getSpecificTime(store_index, n);
      assembler->updateStage(0, current_time, deltat);
      {
        vector_RCP gE = linalg->getNewVector(0), gB = linalg->getNewVector(1);
        vector_RCP Eo = linalg->getNewVector(0), Bo = linalg->getNewVector(1);
        gE->putScalar(0.0);
        gB->putScalar(0.0);
        // The record at t_n pairs E^n with B^{n-1} with the second-order split (n > 0)
        vector_RCP Bn_obj = Bn;
        if (explicit_split_second_order && n > 0) {
          Bn_obj = linalg->getNewOverlappedVector(1);
          extractState(1, Bn_obj, n-1);
        }
        postproc->addEnergyObjectiveGradState(0, En, deltat*eps, gE);
        postproc->addEnergyObjectiveGradState(1, Bn_obj, deltat/mu, gB);
        if (have_over) {
          linalg->exportVectorFromOverlappedReplace(0, Eo, En);
          linalg->exportVectorFromOverlappedReplace(1, Bo, Bn_obj);
        }
        else {
          Eo->assign(*En);
          Bo->assign(*Bn_obj);
        }
        objCheck[0] = dotp(gE, Eo) + dotp(gB, Bo);
        // The record at t_n also holds the regularization of slot n-1 (quadratic: <R'(p),p> = 2R(p))
        if (params->num_discretized_params > 0 && n > 0) {
          params->updateDynamicParams(n-1);
          vector_RCP p_slot = params->getDiscretizedParamsOver();
          vector_RCP gp = linalg->getNewParamVector(), p_owned = linalg->getNewParamVector();
          gp->putScalar(0.0);
          postproc->addRegularizationGradParam(p_slot, deltat, gp);
          linalg->exportParamVectorFromOverlappedReplace(p_owned, p_slot);
          objCheck[0] += dotp(gp, p_owned);
        }
        ScalarT lval = 0.0, gval = 0.0;
        for (size_t r=0; r<postproc->objectives.size(); ++r) {
          if (postproc->objectives[r].objective_values.size() > n) {
            lval += postproc->objectives[r].objective_values[n];
          }
        }
        Teuchos::reduceAll(*Comm, Teuchos::REDUCE_SUM, 1, &lval, &gval);
        objCheck[1] = 2.0*deltat*gval;
      }
      for (size_t set=0; set<2; ++set) {
        vector_RCP r = linalg->getNewVector(set), du = linalg->getNewVector(set);
        vector_RCP diff = linalg->getNewVector(set), tmp = linalg->getNewVector(set);
        if (set == 0) {
          params->updateDynamicParams(n);
          vector_RCP p_n;
          if (params->num_discretized_params > 0) {
            p_n = params->getDiscretizedParamsOver();
          }
          this->explicitLinearResidual(0, En, Bn, r, false, p_n);
        }
        else {
          this->explicitLinearResidual(1, Enp, zero_B_over, r, false);
        }
        this->applyExplicitMassInverse(set, r, du);
        vector_RCP a = (set == 0) ? Enp : Bnp, b = (set == 0) ? En : Bn;
        if (have_over) {
          linalg->exportVectorFromOverlappedReplace(set, diff, a);
          linalg->exportVectorFromOverlappedReplace(set, tmp, b);
        }
        else {
          diff->assign(*a);
          tmp->assign(*b);
        }
        diff->update(-1.0, *tmp, 1.0);
        Teuchos::Array<ScalarT> nrm(1);
        diff->norm2(nrm);
        stepNorm[set] = nrm[0];
        diff->update(-1.0, *du, 1.0);
        diff->norm2(nrm);
        stepErr[set] = nrm[0];
      }
    }
    if (Comm->getRank() == 0) {
      auto rel = [](ScalarT a, ScalarT b) { return std::abs(a-b)/std::max(std::abs(a)+std::abs(b), 1.0e-300); };
      cout.precision(10);
      cout << endl << "[EXPLICIT-ADJOINT-CHECK] forward E step : |dE - dt M^-1 r_E| = " << stepErr[0] << "  |dE| = " << stepNorm[0] << endl;
      cout << "[EXPLICIT-ADJOINT-CHECK] forward B step : |dB - dt M^-1 r_B| = " << stepErr[1] << "  |dB| = " << stepNorm[1] << endl;
      if (checkHalf) {
        cout << "[EXPLICIT-ADJOINT-CHECK] half step      : |B^0 - B(0) - (dt/2) M_B^-1 r_B(E^0)| = " << halfErr
             << "  |B^0 - B(0)| = " << halfNorm << "  |E^0 - E(0)| = " << initErrE << endl;
      }
      cout << "[EXPLICIT-ADJOINT-CHECK] objective grad : " << objCheck[0] << "  " << objCheck[1] << "  rel diff " << rel(objCheck[0],objCheck[1]) << endl;
      cout << "[EXPLICIT-ADJOINT-CHECK] CFL number     : " << lam << "  (stable iff <= 4)"
           << (checkLoss ? "  (with M~_E)" : "") << endl;
      if (checkLoss) {
        cout << "[EXPLICIT-ADJOINT-CHECK] averaged loss: |(M~-M)E^N| = " << lossMassNorm << "  |(dt/2) r_E(E^N,0)| = "
             << lossNorm << "  rel diff " << lossDiff/std::max(lossNorm, 1.0e-300) << "  (D vs S_res, not round-off)" << endl;
      }
      cout << "[EXPLICIT-ADJOINT-CHECK] C = K^T      : " << lhsC << "  " << rhsC << "  rel diff " << rel(lhsC,rhsC) << endl;
      cout << "[EXPLICIT-ADJOINT-CHECK] S symmetric  : " << lhsS << "  " << rhsS << "  rel diff " << rel(lhsS,rhsS) << endl;
      cout << "[EXPLICIT-ADJOINT-CHECK] F^T          : " << lhsF << "  " << rhsF << "  rel diff " << rel(lhsF,rhsF) << endl;
      cout << "[EXPLICIT-ADJOINT-CHECK] M_E^-1 symm. : " << lhsM[0] << "  " << rhsM[0] << "  rel diff " << rel(lhsM[0],rhsM[0]) << endl;
      cout << "[EXPLICIT-ADJOINT-CHECK] M_B^-1 symm. : " << lhsM[1] << "  " << rhsM[1] << "  rel diff " << rel(lhsM[1],rhsM[1]) << endl << endl;
    }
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
      bool adj = is_adjoint;
      is_adjoint = false;
      current_time = initial_time;
      for (size_t set=0; set<setnames.size(); ++set) {
        rc.carried.push_back(linalg->getNewOverlappedVector(set));
        rc.carried[set]->putScalar(0.0);
      }
      this->setForwardStartState(rc.carried);
      is_adjoint = adj;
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
  // stay in r^lin and give a wrong derivative. Rows of fixed DOFs are left out: the mass solve drops them.
  // The 1-norm, unlike the max norm, also turns a NaN entry into a failure.
  const bool check_gate = !explicit_gate_checked;
  vector_RCP zero_E_gate;
  if (check_gate) {
    zero_E_gate = linalg->getNewOverlappedVector(0);
    zero_E_gate->putScalar(0.0);
  }
  auto checkGate = [&](const ScalarT & t) {
    for (size_t set=0; set<2; ++set) {
      vector_RCP r0 = linalg->getNewVector(set);
      this->explicitLinearResidual(set, zero_E_gate, zero_B_over, r0);
      this->zeroExplicitFixedDOFs(set, r0);
      Teuchos::Array<typename Teuchos::ScalarTraits<ScalarT>::magnitudeType> nrm(1);
      r0->norm1(nrm);
      std::stringstream msg;
      msg << "Error: with src_gate = 0 the residual of physics set " << setnames[set]
          << " at zero state and control is not zero (sum of |r| = " << nrm[0] << ", step from t = " << t
          << "). A term that depends on none of the states and the control (a source, nonzero boundary data)"
          << " is not multiplied by src_gate; the explicit adjoint would keep it and give a wrong derivative.";
      TEUCHOS_TEST_FOR_EXCEPTION(!(nrm[0] == 0.0), std::runtime_error, msg.str());
    }
  };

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
      checkGate(current_time);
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
    rhsB->assign(*Bbar);
    this->applyExplicitMassInverse(1, rhsB, muB);
    toOverlapped(1, muB_over, muB);

    // Ebar^n = dJ/dE^n + Ebar^{n+1} + r_E^lin(mu_E^{n+1}, -mu eps mu_B^n)
    Ebar->putScalar(0.0);
    postproc->addEnergyObjectiveGradState(0, E_n, wE(n)*eps, Ebar);
    Ebar->update(1.0, *Ebar_next, 1.0);
    muB_over->scale(-mu*eps);
    this->explicitLinearResidual(0, muE_next_over, muB_over, resE);
    Ebar->update(1.0, *resE, 1.0);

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
    checkGate(current_time);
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

  // Optional tangent test of the whole sweep: for random dp_k, propagate the linearized forward
  //   dE^{n+1} = dE^n + dt M_E^{-1} (r_E^lin(dE^n, dB^n) + r_E^lin(0, 0; dp_n)),  dB^{n+1} = dB^n + dt M_B^{-1} r_B(dE^{n+1})
  // and compare dJ = sum_n <dJ/dE^n, dE^n> + <dJ/dB^n, dB^n> with sum_k <g_k, dp_k>
  if (!incremental && explicit_cfg.operator_check && params->num_discretized_params > 0) {
    auto dotp = [](vector_RCP & a, vector_RCP & b) {
      Teuchos::Array<ScalarT> d(1);
      a->dot(*b, d);
      return d[0];
    };
    auto disc_grad = gradient.getField();
    vector_RCP dE = linalg->getNewVector(0), dB = linalg->getNewVector(1);
    vector_RCP dE_over = linalg->getNewOverlappedVector(0), dB_over = linalg->getNewOverlappedVector(1);
    vector_RCP zero_E_over = linalg->getNewOverlappedVector(0);
    vector_RCP du = linalg->getNewVector(0), dub = linalg->getNewVector(1), tmpE = linalg->getNewVector(0);
    vector_RCP gE = linalg->getNewVector(0), gB = linalg->getNewVector(1), dB_prev = linalg->getNewVector(1);
    vector_RCP dp = linalg->getNewParamVector(), dp_over = linalg->getNewOverlappedParamVector();
    dE->putScalar(0.0);
    dB->putScalar(0.0);
    dE_over->putScalar(0.0);
    dB_over->putScalar(0.0);
    zero_E_over->putScalar(0.0);
    ScalarT dJ = 0.0, gdp = 0.0, dJabs = 0.0, gdpabs = 0.0;
    for (size_t n=0; n<numFwdSteps; ++n) {
      dp->randomize();
      dp_over->putScalar(0.0);
      dp_over->doImport(*dp, *(linalg->param_importer), Tpetra::INSERT);
      vector_RCP gk = gradient.haveDynamicField() ? disc_grad[n]->getVector() : disc_grad[0]->getVector();
      vector_RCP dpc = params->toControl(dp);
      ScalarT gterm = dotp(gk, dpc);
      gdp += gterm;
      gdpabs += std::abs(gterm);

      // Regularization of slot n: dJ += dt <R'(p_n), dp_n>
      {
        params->updateDynamicParams(n);
        vector_RCP p_slot = params->getDiscretizedParamsOver();
        vector_RCP gp = linalg->getNewParamVector();
        gp->putScalar(0.0);
        postproc->addRegularizationGradParam(p_slot, deltat, gp);
        ScalarT rterm = dotp(gp, dp);
        dJ += rterm;
        dJabs += std::abs(rterm);
      }

      current_time = soln_source[0]->getSpecificTime(store_index, n);
      assembler->updateStage(0, current_time, deltat);
      this->explicitLinearResidual(0, dE_over, dB_over, resE);
      this->explicitLinearResidual(0, zero_E_over, zero_B_over, tmpE, true, dp_over);
      resE->update(1.0, *tmpE, 1.0);
      this->applyExplicitMassInverse(0, resE, du);
      dE->update(1.0, *du, 1.0);
      toOverlapped(0, dE_over, dE);
      this->explicitLinearResidual(1, dE_over, zero_B_over, resB);
      this->applyExplicitMassInverse(1, resB, dub);
      dB_prev->assign(*dB);
      dB->update(1.0, *dub, 1.0);
      toOverlapped(1, dB_over, dB);

      // The record at t_{n+1}: E^{n+1} with B^{n+1}, or with B^n (tangent dB^n) with the second-order split
      extractState(0, E_n, n+1);
      extractState(1, B_n, explicit_split_second_order ? n : n+1);
      gE->putScalar(0.0);
      gB->putScalar(0.0);
      postproc->addEnergyObjectiveGradState(0, E_n, wE(n+1)*eps, gE);
      postproc->addEnergyObjectiveGradState(1, B_n, deltat/mu, gB);
      ScalarT jterm = dotp(gE, dE) + dotp(gB, explicit_split_second_order ? dB_prev : dB);
      dJ += jterm;
      dJabs += std::abs(jterm);
    }
    if (Comm->getRank() == 0) {
      cout.precision(10);
      cout << endl << "[EXPLICIT-ADJOINT-CHECK] tangent test: dJ = " << dJ << "  sum_k <g_k,dp_k> = " << gdp
           << "  rel diff " << std::abs(dJ-gdp)/std::max(std::abs(dJ)+std::abs(gdp),1.0e-300)
           << "  (sum|terms|: " << dJabs << ", " << gdpabs << ")" << endl << endl;
    }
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
  bool adj = is_adjoint;
  is_adjoint = false;
  current_time = t_prev;
  deltat = dt;
  params->updateDynamicParams(j-1);
  assembler->updateTimeStep(j-1);
  int status = 0;
  for (size_t set=0; set<u.size(); ++set) {
    status += this->takeForwardStep(set, u, explicit_recompute.step_prev[set], j-1);
  }
  is_adjoint = adj;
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
