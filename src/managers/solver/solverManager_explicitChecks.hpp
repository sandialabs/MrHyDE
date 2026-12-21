/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for 
 large-scale multiphysics and multiscale systems.
************************************************************************/

// ========================================================================================
// Optional checks ('explicit adjoint operator check: true' in Solver) of what the sweep relies on,
// run with the gradient only (the forward states and objective values belong to the first-order sweep).
// With random vectors x, y, d (and a, b in either set):
//   C = K^T:      -<r_B(x), y> = mu eps <x, r_E^lin(0, y)>
//   S symmetric:  <r_E^lin(x1, 0), x2> = <x1, r_E^lin(x2, 0)>
//   F^T:          <-(1/eps) F^T x, d> = <x, r_E^lin(0, 0; d)>
//   M symmetric:  <dt M^{-1} a, b> = <a, dt M^{-1} b>
//   curl transp.: <C_h x, y> = <x, C_h^T y> ('exact B update', where every M_B^{-1} r_B(x) below reads -C_h x)
//   mass check:   |P(wt a - M x)|_{D^-1} <= eps |wt P a|_{D^-1}, x the Chebyshev apply of a (Chebyshev sets only)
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
// ========================================================================================

template<class Node>
void SolverManager<Node>::checkExplicitAdjointOperators(const size_t numFwdSteps, vector_RCP & resE, vector_RCP & resB,
                                                        vector_RCP & zero_B_over) {

  ScalarT eps = explicit_cfg.eps;
  ScalarT mu = explicit_cfg.mu;
  auto & soln_source = postproc->is_incremental_adjoint ? postproc->incr_soln : postproc->soln;
  int store_index = 0;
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

  // Random states are zero on fixed DOFs, like the forward states (rows of fixed DOFs are not
  // assembled consistently, see applyExplicitMassInverse)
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
      if (explicit_cfg.curl_update) {
        this->applyExplicitCurl(xo, y, deltat*butcher_b[1](0));
      }
      else {
        this->explicitLinearResidual(1, xo, zero_B_over, resB);
        this->applyExplicitMassInverse(1, resB, y);
      }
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

  // Sum over owned free DOFs of v_i^2/diagMass_i, over all ranks (fixed rows hold a stale diagonal)
  auto invDiagNorm2 = [&](const size_t & set, vector_RCP & v) {
    typedef typename Node::execution_space LA_exec;
    auto v_v = v->template getLocalView<LA_device>(Tpetra::Access::ReadOnly);
    auto dm = diagMass[set]->template getLocalView<LA_device>(Tpetra::Access::ReadOnly);
    auto fixed = explicitFixedDOF[set];
    ScalarT loc = 0.0, glob = 0.0;
    parallel_reduce("explicit mass check", RangePolicy<LA_exec>(0,v_v.extent(0)),
                    MRHYDE_LAMBDA (const int k, ScalarT & s) {
      s += fixed(k) ? 0.0 : v_v(k,0)*v_v(k,0)/dm(k,0);
    }, loc);
    Teuchos::reduceAll(*Comm, Teuchos::REDUCE_SUM, 1, &loc, &glob);
    return glob;
  };
  vector<ScalarT> relMass(2, -1.0);
  vector<ScalarT> lhsM(2), rhsM(2);
  for (size_t set=0; set<(explicit_cfg.curl_update ? 1 : 2); ++set) {
    vector_RCP a = (set == 0) ? x1 : y1, b = (set == 0) ? x2 : y2;
    vector_RCP r = linalg->getNewVector(set), xa = linalg->getNewVector(set), xb = linalg->getNewVector(set);
    r->assign(*a);
    this->applyExplicitMassInverse(set, r, xa);
    r->assign(*b);
    this->applyExplicitMassInverse(set, r, xb);
    lhsM[set] = dotp(xa, b);
    rhsM[set] = dotp(a, xb);
    if (explicitMassInv[set].mode == ExplicitMassInverse::Mode::Chebyshev) {
      ScalarT wt = deltat*butcher_b[set](0);
      vector_RCP q = linalg->getNewVector(set);
      assembler->updatePhysicsSet(set);
      if (assembler->matrix_free) {
        vector_RCP xo = linalg->getNewOverlappedVector(set), qo = linalg->getNewOverlappedVector(set);
        toOverlapped(set, xo, xa);
        qo->putScalar(0.0);
        assembler->applyMassMatrixFree(set, xo, qo);
        if (have_over) {
          q->putScalar(0.0);
          linalg->exportVectorFromOverlapped(set, q, qo);
        }
        else {
          q->assign(*qo);
        }
      }
      else {
        explicitMass[set]->apply(*xa, *q);
      }
      r->assign(*a);
      r->scale(wt);
      this->zeroExplicitFixedDOFs(set, r);
      // The residual on fixed rows is not part of the map (it differs between the two paths)
      q->update(1.0, *r, -1.0);
      this->zeroExplicitFixedDOFs(set, q);
      relMass[set] = std::sqrt(invDiagNorm2(set, q)/invDiagNorm2(set, r));
    }
  }
  // The forward's local apply of C_h against the adjoint's transposed apply
  ScalarT lhsCt = 0.0, rhsCt = 0.0;
  if (explicit_cfg.curl_update) {
    vector_RCP cx = linalg->getNewVector(1), cty = linalg->getNewVector(0);
    this->applyExplicitCurl(x1o, cx, -1.0);
    explicitCurl->apply(*y2, *cty, Teuchos::TRANS);
    lhsCt = dotp(cx, y2);
    rhsCt = dotp(x1, cty);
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
    vector<vector_RCP> init;
    {
      SweepScope forward(*this);
      init = this->setInitial();
    }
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
    if (explicit_cfg.curl_update) {
      this->applyExplicitCurl(E0, du, deltat*butcher_b[1](0));
    }
    else {
      this->explicitLinearResidual(1, E0, init[1], r, false);
      this->applyExplicitMassInverse(1, r, du);
    }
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
      else if (explicit_cfg.curl_update) {
        this->applyExplicitCurl(Enp, du, deltat*butcher_b[1](0));
      }
      else {
        this->explicitLinearResidual(1, Enp, zero_B_over, r, false);
      }
      if (set == 0 || !explicit_cfg.curl_update) {
        this->applyExplicitMassInverse(set, r, du);
      }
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
    const bool curl = explicit_cfg.curl_update;
    cout << "[EXPLICIT-ADJOINT-CHECK] forward B step : " << (curl ? "|dB + dt C_h E| = " : "|dB - dt M^-1 r_B| = ")
         << stepErr[1] << "  |dB| = " << stepNorm[1] << endl;
    if (checkHalf) {
      cout << "[EXPLICIT-ADJOINT-CHECK] half step      : "
           << (curl ? "|B^0 - B(0) + (dt/2) C_h E^0| = " : "|B^0 - B(0) - (dt/2) M_B^-1 r_B(E^0)| = ") << halfErr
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
    if (curl) {
      cout << "[EXPLICIT-ADJOINT-CHECK] curl transp. : " << lhsCt << "  " << rhsCt << "  rel diff " << rel(lhsCt,rhsCt) << endl;
    }
    else {
      cout << "[EXPLICIT-ADJOINT-CHECK] M_B^-1 symm. : " << lhsM[1] << "  " << rhsM[1] << "  rel diff " << rel(lhsM[1],rhsM[1]) << endl;
    }
    for (size_t set=0; set<2; ++set) {
      if (relMass[set] >= 0.0) {
        cout << "[EXPLICIT-MASS-CHECK] set " << setnames[set] << ": |P(wt a - M x)|_D^-1 / |wt P a|_D^-1 = "
             << relMass[set] << "  bound " << explicitMassInv[set].eps << endl;
      }
    }
    cout << endl;
  }
}

// ========================================================================================
// Optional tangent test of the whole sweep: for random dp_k, propagate the linearized forward
//   dE^{n+1} = dE^n + dt M_E^{-1} (r_E^lin(dE^n, dB^n) + r_E^lin(0, 0; dp_n)),  dB^{n+1} = dB^n + dt M_B^{-1} r_B(dE^{n+1})
// and compare dJ = sum_n <dJ/dE^n, dE^n> + <dJ/dB^n, dB^n> with sum_k <g_k, dp_k>
// ========================================================================================

template<class Node>
void SolverManager<Node>::checkExplicitAdjointTangent(MrHyDE_OptVector & gradient, const size_t numFwdSteps,
                                                      vector_RCP & resE, vector_RCP & resB, vector_RCP & zero_B_over) {

  ScalarT eps = explicit_cfg.eps;
  ScalarT mu = explicit_cfg.mu;
  auto & soln_source = postproc->is_incremental_adjoint ? postproc->incr_soln : postproc->soln;
  int store_index = 0;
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
  auto wE = [&](const size_t & m) -> ScalarT {
    return (explicit_split_second_order && m == numFwdSteps) ? 0.5*deltat : deltat;
  };
  vector_RCP E_n, B_n;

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
    if (explicit_cfg.curl_update) {
      this->applyExplicitCurl(dE_over, dub, deltat*butcher_b[1](0));
    }
    else {
      this->explicitLinearResidual(1, dE_over, zero_B_over, resB);
      this->applyExplicitMassInverse(1, resB, dub);
    }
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

// Values in [-1, 1) from a hash of the global id, so the probes draw nothing from the random pool
template<class V>
void hashFill(V & v, const uint64_t salt) {
  auto map = v->getMap();
  auto vals = v->getLocalViewHost(Tpetra::Access::OverwriteAll);
  for (size_t i=0; i<vals.extent(0); ++i) {
    uint64_t h = static_cast<uint64_t>(map->getGlobalElement(i)) + salt*0x9E3779B97F4A7C15ULL;
    h = (h ^ (h >> 30))*0xBF58476D1CE4E5B9ULL;
    h = (h ^ (h >> 27))*0x94D049BB133111EBULL;
    vals(i,0) = static_cast<ScalarT>((h ^ (h >> 31)) >> 11)/4503599627370496.0 - 1.0;
  }
}

// ========================================================================================
// Probe of 'exact B update' at its first use: the full B residual at a random (E, B) against
// M_B C_h E, with the B mass the mass solve would use
// ========================================================================================

template<class Node>
void SolverManager<Node>::checkExplicitCurl() {
  explicit_curl_checked = true;
  const bool have_over = linalg->getHaveOverlapped();
  vector_RCP E = linalg->getNewVector(0), Eo = linalg->getNewOverlappedVector(0);
  vector_RCP B = linalg->getNewVector(1), Bo = linalg->getNewOverlappedVector(1);
  vector_RCP r = linalg->getNewVector(1), ce = linalg->getNewVector(1), d = linalg->getNewVector(1);
  hashFill(E, 1);
  hashFill(B, 2);
  {
    // B at signed powers of two: the workset's dB/dt = B/dt - B/dt, fused into an FMA by the compiler, is then exactly 0
    auto vals = B->getLocalViewHost(Tpetra::Access::ReadWrite);
    for (size_t i=0; i<vals.extent(0); ++i) {
      int ex;
      std::frexp(vals(i,0), &ex);
      vals(i,0) = std::ldexp(std::copysign(0.5, vals(i,0)), ex);
    }
  }
  if (have_over) {
    linalg->importVectorToOverlapped(0, Eo, E);
    linalg->importVectorToOverlapped(1, Bo, B);
  }
  else {
    Eo->assign(*E);
    Bo->assign(*B);
  }
  this->explicitLinearResidual(1, Eo, Bo, r, false);
  explicitCurl->localApply(*Eo, *ce, Teuchos::NO_TRANS, 1.0, 0.0);
  if (assembler->matrix_free) {
    vector_RCP ceo = linalg->getNewOverlappedVector(1), dov = linalg->getNewOverlappedVector(1);
    if (have_over) {
      linalg->importVectorToOverlapped(1, ceo, ce);
    }
    else {
      ceo->assign(*ce);
    }
    assembler->updatePhysicsSet(1);
    dov->putScalar(0.0);
    assembler->applyMassMatrixFree(1, ceo, dov);
    if (have_over) {
      linalg->exportVectorFromOverlapped(1, d, dov);
    }
    else {
      d->assign(*dov);
    }
  }
  else {
    explicitMass[1]->apply(*ce, *d);
  }
  d->update(1.0, *r, 1.0);
  Teuchos::Array<typename Teuchos::ScalarTraits<ScalarT>::magnitudeType> nr(1), nd(1);
  r->norm2(nr);
  d->norm2(nd);
  const ScalarT rel = nd[0]/std::max(nr[0], 1.0e-300);
  const auto nnz = explicitCurl->getGlobalNumEntries();
  const auto nB = explicitCurl->getGlobalNumRows();
  const auto nE = explicitCurl->getDomainMap()->getGlobalNumElements();
  std::ostringstream val;
  val << std::scientific << std::setprecision(3) << rel;
  if (Comm->getRank() == 0 && (verbosity >= 5 || explicit_cfg.operator_check)) {
    cout << "[EXPLICIT-CURL] exact B update: C_h has " << nnz << " entries for " << nB << " B and " << nE
         << " E DOFs; |r_B + M_B C_h E| / |r_B| = " << val.str() << " at a random (E, B)" << endl;
  }
  TEUCHOS_TEST_FOR_EXCEPTION(!(rel <= 1.0e-12), std::runtime_error,
    "Error: 'Solver: exact B update' needs M_B C_h E = -r_B(E, B), but at a random (E, B) |r_B + M_B C_h E| / |r_B| = " +
    val.str() + " > 1e-12: the B residual is not (dB/dt + curl E, V), or the B mass is not its consistent mass with "
    "unit 'Mass weights' (with 'sparse mass format: true', entries below 'sparse mass TOL' times the largest entry are "
    "dropped from it, and on non-rectangular hexes they are not zero: lower 'sparse mass TOL' or set 'sparse mass "
    "format: false').");
}

// ========================================================================================
// Probe of the forms the explicit adjoint differentiates, at hash-filled E, B and control
// ========================================================================================

template<class Node>
void SolverManager<Node>::checkExplicitForms() {
  const bool adjoint = explicit_cfg.adjoint;
  const bool print = Comm->getRank() == 0 && (verbosity >= 5 || explicit_cfg.operator_check);
  const ScalarT eps = adjoint ? explicit_cfg.eps : this->explicitSplitConstant("permittivity");
  const bool have_over = linalg->getHaveOverlapped();
  vector_RCP E = linalg->getNewVector(0), Eo = linalg->getNewOverlappedVector(0);
  vector_RCP B = linalg->getNewVector(1), Bo = linalg->getNewOverlappedVector(1);
  hashFill(E, 1);
  hashFill(B, 2);
  this->zeroExplicitFixedDOFs(0, E);
  if (have_over) {
    linalg->importVectorToOverlapped(0, Eo, E);
    linalg->importVectorToOverlapped(1, Bo, B);
  }
  else {
    Eo->assign(*E);
    Bo->assign(*B);
  }
  vector_RCP d, d_over;
  if (adjoint) {
    d = linalg->getNewParamVector();
    d_over = linalg->getNewOverlappedParamVector();
    hashFill(d, 3);
    d_over->putScalar(0.0);
    d_over->doImport(*d, *(linalg->param_importer), Tpetra::INSERT);
  }
  string fail = postproc->checkExplicitForms(Eo, Bo, d_over, eps, explicit_cfg.mu, adjoint, print);
  if (adjoint) {
    // <-(1/eps) F^T x, d> = <x, r_E^lin(0, 0; d)>: the sweep's control blocks see all of F
    assembler->updateStage(0, current_time, deltat);
    vector_RCP s = linalg->getNewParamVector(), r = linalg->getNewVector(0), r0 = linalg->getNewVector(0);
    vector_RCP zero_E = linalg->getNewOverlappedVector(0), zero_B = linalg->getNewOverlappedVector(1);
    zero_E->putScalar(0.0);
    zero_B->putScalar(0.0);
    postproc->computeControlTranspose(Eo, -1.0/eps, explicit_cfg.control_block, s);
    this->explicitLinearResidual(0, zero_E, zero_B, r, true, d_over);
    // A term left out of src_gate stays in both, so the src_gate check of the sweep reports it
    this->explicitLinearResidual(0, zero_E, zero_B, r0, true);
    r->update(-1.0, *r0, 1.0);
    Teuchos::Array<ScalarT> a(1), b(1);
    Teuchos::Array<typename Teuchos::ScalarTraits<ScalarT>::magnitudeType> ns(1), nd(1), nx(1), nr(1);
    s->dot(*d, a);
    E->dot(*r, b);
    s->norm2(ns);
    d->norm2(nd);
    E->norm2(nx);
    r->norm2(nr);
    const ScalarT rel = std::abs(a[0] - b[0])/std::max(ns[0]*nd[0] + nx[0]*nr[0], 1.0e-300);
    std::ostringstream val;
    val << std::scientific << std::setprecision(1) << rel;
    if (print) {
      cout << "[EXPLICIT-FORMS] control transpose: rel diff " << val.str() << endl;
    }
    if (!(rel <= 1.0e-12)) {
      const string pname = params->discretized_param_names[0];
      fail += "\n  'current x/y/z' = curl(" + pname + ")[x/y/z] written in 'current x/y/z' itself on every control "
              "block, but at a random (E, " + pname + ") the control transpose and the residual differ by " + val.str() +
              " relative, must be <= 1e-12";
    }
  }
  TEUCHOS_TEST_FOR_EXCEPTION(!fail.empty(), std::runtime_error,
    "Error: with 'fully explicit: true', a gradient or Hessian-vector product uses the adjoint of the 3D Maxwell "
    "E/B split, which requires:" + fail);
}

// ========================================================================================
// src_gate check of explicitSplitAdjoint at one step time (see the declaration)
// ========================================================================================

template<class Node>
void SolverManager<Node>::checkExplicitSourceGate(const ScalarT & t, vector_RCP & zero_E_gate, vector_RCP & zero_B_over) {
  for (size_t set=0; set<2; ++set) {
    vector_RCP r0 = linalg->getNewVector(set);
    this->explicitLinearResidual(set, zero_E_gate, zero_B_over, r0);
    // Rows of fixed DOFs are left out: the mass solve drops them
    this->zeroExplicitFixedDOFs(set, r0);
    Teuchos::Array<typename Teuchos::ScalarTraits<ScalarT>::magnitudeType> nrm(1);
    // The 1-norm, unlike the max norm, also turns a NaN entry into a failure
    r0->norm1(nrm);
    std::stringstream msg;
    msg << "Error: with src_gate = 0 the residual of physics set " << setnames[set]
        << " at zero state and control is not zero (sum of |r| = " << nrm[0] << ", step from t = " << t
        << "). A term that depends on none of the states and the control (a source, nonzero boundary data)"
        << " is not multiplied by src_gate; the explicit adjoint would keep it and give a wrong derivative.";
    TEUCHOS_TEST_FOR_EXCEPTION(!(nrm[0] == 0.0), std::runtime_error, msg.str());
  }
}
