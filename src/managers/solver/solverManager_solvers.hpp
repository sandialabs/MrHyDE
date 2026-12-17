/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for 
 large-scale multiphysics and multiscale systems.
 
 Questions? Contact Tim Wildey (tmwilde@sandia.gov) 
************************************************************************/

// ========================================================================================
// ========================================================================================

template<class Node>
void SolverManager<Node>::steadySolver(vector<vector_RCP> & sol) {
  
  debugger->print("**** Starting SolverManager::steadySolver ...");
  
  for (int ss=0; ss<subcycles; ++ss) {
    for (size_t set=0; set<setnames.size(); ++set) {
      if (initial_type == "previous set") {
        this->setInitial(sol, set);
      }
      assembler->updatePhysicsSet(set);
      vector<vector_RCP> zero_soln;
      if (usestrongDBCs) {
        this->setDirichlet(set, sol[set]);
      }
      params->updateDynamicParams(0);
      this->nonlinearSolver(set, 0, sol, zero_soln, zero_soln,
                            zero_soln, zero_soln, zero_soln);
    }
  }
  postproc->record(sol, current_time, 0, deltat);
  
  debugger->print("**** Finished SolverManager::steadySolver");

}

// ========================================================================================
/* advance one physics set by a single forward time step */
// ========================================================================================

template<class Node>
int SolverManager<Node>::takeForwardStep(const size_t & set,
                                         vector<vector_RCP> & sol,
                                         vector<vector_RCP> & sol_prev,
                                         const int & stepProg) {

  int status = 0;
  vector<vector_RCP> zero_vec(sol.size());

  // this needs to come first now, so that updatePhysicsSet can pick out the
  // time integration info
  if (BDForder[set] > 1 && stepProg == startupSteps[set]) {
    // Only overwrite the current set
    this->setBackwardDifference(BDForder,set);
    this->setButcherTableau(ButcherTab,set);
  }

  assembler->updatePhysicsSet(set);

  // if num_stages = 1, the sol_stage = sol
  vector<vector_RCP> sol_stage;
  if (maxnumstages[set] == 1) {
    sol_stage.push_back(sol[set]);
  }
  else {
    for (int stage=0; stage<maxnumstages[set]; ++stage) {
      sol_stage.push_back(linalg->getNewOverlappedVector(set));
      sol_stage[stage]->assign(*(sol[set]));
    }
  }

  // Increment the previous step solutions (shift history and moves u into first spot)
  for (size_t step=1; step<sol_prev.size(); ++step) {
    size_t ind = sol_prev.size()-step;
    sol_prev[ind]->assign(*(sol_prev[ind-1]));
  }
  sol_prev[0]->assign(*(sol[set]));

  // Allow the groups to change subgrid model
  vector<vector<int> > sgmodels = assembler->identifySubgridModels();
  multiscale_manager->update(sgmodels);

  for (int stage=0; stage<numstages[set]; stage++) {
    // Updates the current time and sets the stage number in wksets
    assembler->updateStage(stage, current_time, deltat);

    if (usestrongDBCs) {
      this->setDirichlet(set, sol_stage[stage]);
    }

    if (fully_explicit) {
      status += this->explicitSolver(set, stage, sol, sol_stage, sol_prev,
                                     zero_vec, zero_vec, zero_vec);
    }
    else {
      status += this->nonlinearSolver(set, stage, sol, sol_stage, sol_prev,
                                      zero_vec, zero_vec, zero_vec);
    }

    // u_{n+1} = u_n + \sum_stage ( u_stage - u_n )

    // if num_stages = 1, then we might be able to skip this
    if (maxnumstages[set] > 1) {
      sol[set]->update(1.0, *(sol_stage[stage]), 1.0);
      sol[set]->update(-1.0, *(sol_prev[0]), 1.0);
    }
    multiscale_manager->completeStage();
  }

  return status;
}

// ========================================================================================
/* solve a transient problem */
// ========================================================================================

template<class Node>
void SolverManager<Node>::transientSolver(vector<vector_RCP> & initial, 
                                          MrHyDE_OptVector & gradient,
                                          ScalarT & start_time, ScalarT & end_time) {
  
  Teuchos::TimeMonitor localtimer(*transientsolvertimer);
  
  debugger->print(1, "******** Starting SolverManager::transientSolver ...");
  
  vector<vector_RCP> zero_vec(initial.size());
  
  current_time = start_time;
  if (!is_adjoint) { // forward solve - adaptive time stepping
    is_final_time = false;
    vector<vector_RCP> sol = initial;

    // Second-order E/B split: B^n (set 1) is stored half a step ahead of E^n, so the output and
    // errors use Bhat^n = (B^{n-1} + B^n)/2, with Bhat^0 = B(0). The stored states stay as
    // computed (the adjoint replays them). The stored B^0 starts with a half step,
    // B(0) + (dt/2) M_B^{-1} r_B(E(0)), so that it approximates B(t_{1/2}) (setForwardStartState).
    // The objective at t_n (n >= 1) pairs E^n ~ E(t_n) with B^{n-1} ~ B(t_{n-1/2}), so the
    // rectangle sum of reportObjective is a midpoint rule on B. On E it becomes the trapezoid
    // rule with the end terms (dt/2) S_E(E^0) - (dt/2) S_E(E^N) (addEnergyEndTerm).
    bool align_B = fully_explicit && explicit_split_second_order;
    vector<vector_RCP> sol_out = sol;
    this->setForwardStartState(sol);
    Teuchos::RCP<TrajectoryStore<Node> > trajectory = this->checkpointedTrajectory(postproc->is_incremental);
    if (!trajectory.is_null()) {
      trajectory->begin(this->countTimeSteps(current_time, end_time), sol);
    }
    if (align_B) { // initial[1] still holds B(0), with its Dirichlet values
      sol_out[1] = linalg->getNewOverlappedVector(1);
      sol_out[1]->assign(*(initial[1]));
    }
    // The checkpointed explicit adjoint restarts from this copy rather than calling setInitial again:
    // the sweep steps sol in place, and a second L2 projection of the initial data can differ in the
    // last bits (and shifts the iterative solver's history for later projections)
    if (use_checkpointing && fully_explicit && !postproc->is_incremental) {
      forward_start_state.clear();
      for (size_t set=0; set<sol.size(); ++set) {
        forward_start_state.push_back(linalg->getNewOverlappedVector(set));
        forward_start_state[set]->assign(*(sol[set]));
      }
    }
    
    postproc->record(sol,current_time,0,deltat,sol_out);
    if (!trajectory.is_null()) {
      trajectory->record(0, sol, current_time, deltat);
    }

    // E-only end terms of the objective: S_E = 0.5 eps int_obs |E|^2 (the EM-energy objective)
    bool end_terms = align_B && postproc->compute_objective && !postproc->is_incremental;
    ScalarT eps_end = end_terms ? this->explicitSplitConstant("permittivity") : 1.0;
    // Before the first step, so a deck the adjoint cannot differentiate stops before its forward run
    if (fully_explicit && (explicit_cfg.adjoint || end_terms) && !postproc->explicit_forms_checked) {
      this->checkExplicitForms();
    }
    if (end_terms) {
      postproc->addEnergyEndTerm(0, sol[0], 0.5*deltat*eps_end);
    }
    
    vector<vector<vector_RCP> > sol_prev;
    for (size_t set=0; set<sol.size(); ++set) {
      vector<vector_RCP> c_prev;
      for (int step=0; step<maxnumsteps[set]; ++step) {
        c_prev.push_back(linalg->getNewOverlappedVector(set));
      }
      sol_prev.push_back(c_prev);
    }
           
    int stepProg = 0;
    int numCuts = 0;
    int maxCuts = maxTimeStepCuts; // TMW: make this a user-defined input
    double timetol = end_time*1.0e-6; // just need to get close enough to final time
    
    while (current_time < (end_time-timetol) && numCuts<=maxCuts) {
      int status = 0;
      if (Comm->getRank() == 0 && verbosity > 0) {
        cout << endl << endl << "*******************************************************" << endl;
        cout << endl << "**** Beginning Time Step " << stepProg+1 << endl;
        cout << "**** Current time is " << current_time << endl << endl;
        cout << "*******************************************************" << endl << endl << endl;
      }
      params->updateDynamicParams(stepProg);
      assembler->updateTimeStep(stepProg);
      
      //for (int ss=0; ss<subcycles; ++ss) {
        for (size_t set=0; set<sol.size(); ++set) {
          status += this->takeForwardStep(set, sol, sol_prev[set], stepProg);
        }
      //}
      
      if (status == 0) { // NL solver converged
        current_time += deltat;
        stepProg += 1;
        multiscale_manager->completeTimeStep();
        if (align_B) { // sol_prev[1][0] holds B^{n-1}
          sol_out[1]->update(0.5, *(sol_prev[1][0]), 0.5, *(sol[1]), 0.0);
          vector<vector_RCP> sol_obj = {sol[0], sol_prev[1][0]};
          postproc->record(sol,current_time,stepProg,deltat,sol_out,sol_obj);
        }
        else {
          postproc->record(sol,current_time,stepProg,deltat,sol_out);
        }
        if (!trajectory.is_null()) {
          trajectory->record(stepProg, sol, current_time, deltat);
        }
        
      }
      else { // something went wrong, cut time step and try again
        TEUCHOS_TEST_FOR_EXCEPTION(align_B, std::runtime_error,
                                   "Error: explicit split second order requires a fixed time step (no time step cuts).");
        TEUCHOS_TEST_FOR_EXCEPTION(!trajectory.is_null(), std::runtime_error,
                                   "Error: checkpointed adjoints require a fixed time step (no time step cuts).");
        deltat *= 0.5;
        numCuts += 1;
        for (size_t set=0; set<sol.size(); ++set) {
          assembler->revertSoln(set);
          sol[set]->assign(*(sol_prev[set][0]));
        }
        if (Comm->getRank() == 0 && verbosity > 0) {
          cout << endl << endl << "*******************************************************" << endl;
          cout << endl << "**** Cutting time step to " << deltat << endl;
          cout << "**** Current time is " << current_time << endl << endl;
          cout << "*******************************************************" << endl << endl << endl;
        }

      }
    }
    forward_step_cut = (numCuts > 0);
    // If the final step doesn't fall when a write is requested, catch that here
    if (stepProg % postproc->write_frequency != 0 && postproc->write_solution) {
      postproc->writeSolution(sol_out, current_time);
    }
    if (end_terms) {
      postproc->addEnergyEndTerm(0, sol[0], -0.5*deltat*eps_end);
    }
  }
  else if (fully_explicit) { // adjoint of the fully explicit E/B split (no AD)
    current_time = final_time;
    is_final_time = true;
    this->explicitSplitAdjoint(gradient);
  }
  else { // adjoint solve - fixed time stepping based on forward solve

    current_time = final_time;
    is_final_time = true;
    
    vector<vector_RCP> sol, sol_prev, phi, phi_prev, sol_stage, phi_stage;
    for (size_t set=0; set<1; ++set) { // hard coded for now
      sol.push_back(linalg->getNewOverlappedVector(set));
      sol_prev.push_back(linalg->getNewOverlappedVector(set));
      phi.push_back(linalg->getNewOverlappedVector(set));
      phi_prev.push_back(linalg->getNewOverlappedVector(set));
      sol_stage.push_back(linalg->getNewOverlappedVector(set));
      phi_stage.push_back(linalg->getNewOverlappedVector(set));
    }
    // Transient adjoints require derivatives of Jacobians w.r.t. previous states
    // We store the Jacobian-vector products in a (Nstep x Nstep) matrix
    if (previous_adjoints.size() == 0) {
      for (size_t i=0; i<numsteps[0]; ++i) { // hard-coded for now
        vector<vector_RCP> ivecs;
        for (size_t set=0; set<setnames.size(); ++set) { // hard-coded for now
          vector_RCP tempvec = linalg->getNewVector(set);
          tempvec->putScalar(0.0);
          ivecs.push_back(tempvec);
        }
        previous_adjoints.push_back(ivecs);
      }
    }
    else {
      for (size_t i=0; i<numsteps[0]; ++i) { // hard-coded for now
        for (size_t set=0; set<setnames.size(); ++set) { // hard-coded for now
          previous_adjoints[i][set]->putScalar(0.0);
        }
      }
    }
    
    size_t set = 0, stage = 0;
    // Just getting the number of times from first physics set should be fine
    // TODO will this be affected by having physics sets with different timesteppers?
    int store_index = 0;
    auto & soln_source = postproc->is_incremental_adjoint ? postproc->incr_soln : postproc->soln;
    Teuchos::RCP<TrajectoryStore<Node> > trajectory = this->checkpointedTrajectory(postproc->is_incremental_adjoint);
    TrajectoryStepper<vector<vector_RCP> > stepper;
    size_t numFwdSteps = 0;
    if (trajectory.is_null()) {
      numFwdSteps = soln_source[set]->getTotalTimes(store_index)-1;
    }
    else {
      numFwdSteps = trajectory->numRecordedSteps();
      stepper = this->recomputeStepper(postproc->is_incremental_adjoint);
    }

    for (size_t timeiter = 0; timeiter<numFwdSteps; timeiter++) {
      size_t cindex = numFwdSteps-timeiter;
      phi_prev[set] = linalg->getNewOverlappedVector(set);
      phi_prev[set]->update(1.0,*(phi[0]),0.0);
      if (Comm->getRank() == 0 && verbosity > 0) {
        cout << endl << endl << "*******************************************************" << endl;
        cout << endl << "**** Beginning Adjoint Time Step " << timeiter << endl;
        cout << "**** Current time is " << current_time << endl << endl;
        cout << "*******************************************************" << endl << endl << endl;
      }

      // TMW: this is specific to implicit Euler
      // Needs to be generalized
      // Also, need to implement checkpoint/recovery
      ScalarT t_prev = 0.0;
      if (trajectory.is_null()) {
        bool fndu = soln_source[set]->extract(sol[set], cindex);
        if (!fndu) {
          TEUCHOS_TEST_FOR_EXCEPTION(true,std::runtime_error,"Error: MrHyDE was not able to find forward solution");
        }
        bool fndup = soln_source[set]->extract(sol_prev[set], cindex-1);
        if (!fndup) {
          TEUCHOS_TEST_FOR_EXCEPTION(true,std::runtime_error,"Error: MrHyDE was not able to find previous forward solution");
        }
        t_prev = soln_source[set]->getSpecificTime(store_index, cindex-1);
      }
      else {
        vector<vector_RCP> u_k, u_km1;
        trajectory->fetch(static_cast<int>(cindex), stepper, u_k, u_km1, t_prev);
        sol[set] = u_k[set];
        sol_prev[set] = u_km1[set];
      }
      //params->updateDynamicParams(cindex-1);
      params->updateDynamicParams(cindex-1);
      //assembler->performGather(set,u_prev[set],0,0);
      //assembler->resetPrevSoln(set);

      current_time = t_prev;
      postproc->setTimeIndex(cindex);
      assembler->updateStage(stage, current_time, deltat);
      
      sol_stage[set]->assign(*sol[set]);
      // if multistage, recover forward solution at each stage
      if (numstages[set] == 1) { // No need to re-solve in this case
        int status = this->nonlinearSolver(set, stage, sol, sol_stage, sol_prev, phi, phi_stage, phi_prev);
        if (status>0) {
          // throw error
        }
        phi[set]->update(1.0,*(phi_stage[0]),0.0);
        postproc->computeSensitivities(sol, sol_stage, sol_prev, phi, current_time, cindex, deltat, gradient);
      }
      else {
        // NEEDS TO BE REWRITTEN
      }
      
      is_final_time = false;
      
    }
    if (!trajectory.is_null() && numFwdSteps > 0 && Comm->getRank() == 0 && ckpt_settings.report) {
      size_t stored_states = 0;
      for (const auto & times : soln_source[set]->extractAllTimes()) {
        stored_states += times.size();
      }
      cout << trajectory->summary(stored_states) << endl;
    }
    
  }
  
  debugger->print(1, "******** Finished SolverManager::transientSolver");
  
}

// ========================================================================================
// ========================================================================================

template<class Node>
int SolverManager<Node>::nonlinearSolver(const size_t & set, const size_t & stage,
                                         vector<vector_RCP> & sol, // [set]
                                         vector<vector_RCP> & sol_stage, // [stage]
                                         vector<vector_RCP> & sol_prev, // [step]
                                         vector<vector_RCP> & phi, // [set]
                                         vector<vector_RCP> & phi_stage, // [stage]
                                         vector<vector_RCP> & phi_prev) { // [step]
   // Goal is to update sol_stage[stage]
   // Assembler will need to gather sol for other physics sets and other step/stage solutions for current set

  Teuchos::TimeMonitor localtimer(*nonlinearsolvertimer);

  debugger->print(1, "******** Starting SolverManager::nonlinearSolver ...");

  int status = 0;
  int NLiter = 0;
  Teuchos::Array<typename Teuchos::ScalarTraits<ScalarT>::magnitudeType> resnorm_first(1);
  Teuchos::Array<typename Teuchos::ScalarTraits<ScalarT>::magnitudeType> resnorm_scaled(1);
  Teuchos::Array<typename Teuchos::ScalarTraits<ScalarT>::magnitudeType> resnorm(1);
  resnorm_first[0] = 10*NLtol;
  resnorm_scaled[0] = resnorm_first[0];
  resnorm[0] = resnorm_first[0];
  
  int maxiter = maxNLiter;
  if (is_adjoint) {
    maxiter = 1;//2;
  }
    
  bool proceed = true;
  ScalarT alpha = 1.0;
  
  vector_RCP current_res, current_res_over, current_du, current_du_over;
  if (store_vectors) {
    current_res = res[set];
    current_res_over = res_over[set];
    current_du = du[set];
    current_du_over = du_over[set];
  }
  else {
    current_res = linalg->getNewVector(set);
    current_res_over = linalg->getNewOverlappedVector(set);
    current_du = linalg->getNewVector(set);
    current_du_over = linalg->getNewOverlappedVector(set);
  }
  
  while (proceed) {
    
    multiscale_manager->reset();
    multiscale_manager->macro_nl_iter = NLiter;

    gNLiter = NLiter;
  
    bool build_jacobian = !linalg->getJacobianReuse(set);
    matrix_RCP J, J_over;

    J = linalg->getNewMatrix(set);
    if (build_jacobian) {
      J_over = linalg->getNewOverlappedMatrix(set);
      linalg->fillComplete(J_over);
      J_over->resumeFill();
      J_over->setAllToScalar(0.0);
    }
    
    // *********************** COMPUTE THE JACOBIAN AND THE RESIDUAL **************************
    
    current_res_over->putScalar(0.0);

    store_adjPrev = false; //false;
    if ( is_adjoint && (NLiter == 1)) {
      store_adjPrev = true;
    }

    bool use_autotune = true;
    if (assembler->groupData[0]->multiscale) {
      use_autotune = false;
    }

    auto paramvec = params->getDiscretizedParamsOver();
    auto paramdot = params->getDiscretizedParamsDotOver();
    
    // This is where the residual is computed for the forward problem
    // Jacobian is computed only if the residual is large enough to merit a linear solve
    // Adjoint residual is computed below
    if (!is_adjoint) {
      if (!use_autotune) {
        assembler->assembleJacRes(set, stage, sol, sol_stage, sol_prev, phi, phi_stage, phi_prev, build_jacobian, false, false, false, 0,
                                  current_res_over, J_over, isTransient, current_time, is_adjoint, store_adjPrev,
                                  params->num_active_params, paramvec, paramdot, is_final_time, deltat);
      }
      else {
        assembler->assembleRes(set, stage, sol, sol_stage, sol_prev, phi, phi_stage, phi_prev,
                               paramvec, paramdot, current_res_over, J_over, isTransient, current_time, deltat);
      }
      linalg->exportVectorFromOverlapped(set, current_res, current_res_over);
    }
    
    // *********************** CHECK THE NORM OF THE RESIDUAL **************************
    
    {
      Teuchos::TimeMonitor localtimer(*normLAtimer);
      current_res->normInf(resnorm);
    }
    
    bool solve = true;
    if (NLiter == 0) {
      resnorm_first[0] = resnorm[0];
      resnorm_scaled[0] = 1.0;
    }
    else {
      resnorm_scaled[0] = resnorm[0]/resnorm_first[0];
    }
    
    //KokkosTools::print(current_res);
    // hard code these for adjoint solves since residual is computed below and only one iteration is needed
    if (is_adjoint) {
      resnorm[0] = 1.0;
      resnorm_scaled[0] = 1.0;
    }
    
    if (Comm->getRank() == 0 && verbosity > 1) {
      cout << endl << "*********************************************************" << endl;
      cout << "***** Iteration: " << NLiter << endl;
      cout << "***** Norm of nonlinear residual: " << resnorm[0] << endl;
      cout << "***** Scaled Norm of nonlinear residual: " << resnorm_scaled[0] << endl;
      cout << "*********************************************************" << endl;
    }
    
    if (!is_adjoint && allowBacktracking && resnorm_scaled[0] > 1.1) {
      solve = false;
      alpha *= 0.5;
      Teuchos::TimeMonitor localtimer(*updateLAtimer);
      if (sol_stage.size() > 0) {
        sol_stage[stage]->update(-1.0*alpha, *(current_du_over), 1.0);
      }
      else {
        sol[set]->update(-1.0*alpha, *(current_du_over), 1.0);
      }
      if (Comm->getRank() == 0 && verbosity > 1) {
        cout << "***** Backtracking: new learning rate = " << alpha << endl;
      }
    }
    else {
      if (useRelativeTOL) {
        if (resnorm_scaled[0]<NLtol) {
          solve = false;
          proceed = false;
        }
        else if (resnorm[0]<1.0e-100) { // Not sure why this is hard coded
          solve = false;
          proceed = false;
        }
      }
      else if (useAbsoluteTOL && resnorm[0]<NLabstol) {
        solve = false;
        proceed = false;
      }
    }
    if (is_adjoint) { // Always perform one linear solve
      solve = true; // force a solve
      proceed = false; // but only one
    }
    
    // *********************** SOLVE THE LINEAR SYSTEM FOR THE UPDATE **************************
    
    if (solve) {
      
      if (build_jacobian) {
        if (use_autotune) { // If false, J was already computed when the residual was computed - just saves an extra assembly
          auto paramvec = params->getDiscretizedParamsOver();
          auto paramdot = params->getDiscretizedParamsDotOver();
          assembler->assembleJacRes(set, stage, sol, sol_stage, sol_prev, phi, phi_stage, phi_prev, build_jacobian, false, false, false, 0,
                                    current_res_over, J_over, isTransient, current_time, is_adjoint, store_adjPrev,
                                    params->num_active_params, paramvec, paramdot, is_final_time, deltat);
        }
        linalg->fillComplete(J_over);
        J->resumeFill();
        linalg->exportMatrixFromOverlapped(set, J, J_over);
        linalg->fillComplete(J);
      }
            
      //KokkosTools::print(J);
      // This is where the adjoint residual is computed
      if (is_adjoint) {
        Teuchos::TimeMonitor localtimer(*transientadjointrhstimer);
        // First, the derivative of the objective w.r.t. the state
        ScalarT cdt = 0.0;
        if (isTransient) {
          cdt = deltat;
        }
        postproc->computeObjectiveGradState(set, sol[set], current_time+cdt, deltat, current_res);
        
        // We use a true adjoint residual, so we need to Jacobian^T times the current approximation
        
        auto mvprod = linalg->getNewVector(set);
        auto phi_owned = linalg->getNewVector(set);
        linalg->exportVectorFromOverlappedReplace(set, phi_owned, phi_stage[set]);
        J->apply(*phi_owned,*mvprod);
        current_res->update(-1.0, *mvprod, 1.0);
        
        
        // For transient problems, need to update adjoint residual with previous adjoint solutions (multi-step)
        // This is actually a little complicated
        // The jacobians need to be evaluated at the right time and using the right forward solution
        // The Jacobian-vector products we need on this time step should already be computed
        if (isTransient) {
          
          // use the stored Jacobian vector (Jv) products from previous time steps
          for (size_t istep=0; istep<previous_adjoints.size(); ++istep) {
            current_res->update(-1.0, *(previous_adjoints[istep][istep]), 1.0);
          }
          
          // Increment the Jv products
          size_t numSteps = sol_prev.size();
          for (size_t istep=0; istep<numSteps-1; ++istep) {
            for (size_t kstep=0; kstep<numSteps; ++kstep) {
              previous_adjoints[kstep][numSteps-istep] = previous_adjoints[kstep][numSteps-istep-1];
            }
          }
          
          // The next set of Jacobian vector products are calculated below once phi is updated
          
        }
        {
          Teuchos::TimeMonitor localtimer(*normLAtimer);
          current_res->normInf(resnorm);
        }
        
      }
      
      //******************************************************
      // Actual linear solve
      //******************************************************
      
      current_du->putScalar(0.0);
      current_du_over->putScalar(0.0);
      if (set < linalg->context.size() && !linalg->context[set].is_null()) {
        linalg->context[set]->jacobian_rebuilt_this_step = build_jacobian;
        linalg->context[set]->operator_dt = deltat / BDF_wts[set](0);
        linalg->context[set]->stage_alpha_u =
          (isTransient && butcher_b[set](stage) != 0.0)
            ? butcher_A[set](stage, stage) / butcher_b[set](stage) : 1.0;
      }
      linalg->linearSolver(set, J, current_res, current_du);
      
      // doesn't always write to file - only if requested
      if (is_adjoint) {
        linalg->writeToFile(J, current_res, current_du, "adjoint_jacobian.mm",
                            "adjoint_residual.mm","adjoint_solution.mm");
      }
      else {
        linalg->writeToFile(J, current_res, current_du);
      }
      linalg->importVectorToOverlapped(set, current_du_over, current_du);
      
      alpha = 1.0; // what is the point of alpha?
      if (is_adjoint) {
        Teuchos::TimeMonitor localtimer(*updateLAtimer);
        if (phi_stage.size() > 0) {
          phi_stage[stage]->update(alpha, *(current_du_over), 1.0);
        }
        else {
          phi[set]->update(alpha, *(current_du_over), 1.0);
        }
        
        if (isTransient) {
          // Fill in prev_mass_adjoints[:][0] - need to create new vectors since these are RCPs
          bool build_prev_jacobian = !linalg->getPrevJacobianReuse(set);
          
          vector<matrix_RCP> Jprev = linalg->getNewPreviousMatrix(set, phi_prev.size());
          
          if (build_prev_jacobian) {
            
            for (size_t step=0; step<phi_prev.size(); ++step) {
              auto paramvec = params->getDiscretizedParamsOver();
              auto paramdot = params->getDiscretizedParamsDotOver();
              matrix_RCP currJ = Jprev[step];
              matrix_RCP currJ_over = linalg->getNewOverlappedMatrix(set);
              linalg->fillComplete(currJ_over);
              currJ_over->resumeFill();
              currJ->setAllToScalar(0.0);
              currJ_over->setAllToScalar(0.0);
              auto dummy_res_over = linalg->getNewOverlappedVector(set);
              assembler->assembleJacRes(set, stage, sol, sol_stage, sol_prev, phi, phi_stage, phi_prev, true, false, false, true, step,
                                        dummy_res_over, currJ_over, isTransient, current_time, is_adjoint, store_adjPrev,
                                        params->num_active_params, paramvec, paramdot, is_final_time, deltat);
              linalg->fillComplete(currJ_over);
              currJ->resumeFill();
              linalg->exportMatrixFromOverlapped(set, currJ, currJ_over);
              linalg->fillComplete(currJ);
            }
          }
          
          for (size_t step=0; step<phi_prev.size(); ++step) {
          
            auto mvprod = linalg->getNewVector(set);
            auto phip_owned = linalg->getNewVector(set);
            
            if (step == 0) {
              if (phi_stage.size() > 0) {
                linalg->exportVectorFromOverlappedReplace(set, phip_owned, phi_stage[stage]);
              }
              else {
                linalg->exportVectorFromOverlappedReplace(set, phip_owned, phi[set]);
              }
            }
            else {
              linalg->exportVectorFromOverlappedReplace(set, phip_owned, phi_prev[step-1]);
            }
            
            Jprev[step]->apply(*phip_owned,*mvprod);
            previous_adjoints[0][0]->update(1.0, *mvprod, 0.0);
            
          }
        }
      }
      else {
        Teuchos::TimeMonitor localtimer(*updateLAtimer);
        if (sol_stage.size() > 0) {
          sol_stage[stage]->update(alpha, *(current_du_over), 1.0);
        }
        else {
          sol[set]->update(alpha, *(current_du_over), 1.0);
        }
        
      }
    }
    NLiter++; // increment number of nonlinear iterations
    
    if (is_adjoint) {
      //proceed = false;
    }
    else if (NLiter >= maxiter) {
      proceed = false;
    }
  } // while loop
  
  if (verbosity>1) {
    Teuchos::Array<typename Teuchos::ScalarTraits<ScalarT>::magnitudeType> normu(1);
    if (sol_stage.size() > 0) {
      sol_stage[stage]->norm2(normu);
    }
    else {
      sol[set]->norm2(normu);
    }
    if (Comm->getRank() == 0) {
      cout << "Norm of solution: " << normu[0] << "    (overlapped vector so results may differ on multiple procs)" << endl;
    }
  }
  if (Comm->getRank() == 0) {
    if (!is_adjoint) {
      if ( (NLiter>maxNLiter) && verbosity > 1) {
        status = 1;
        cout << endl << endl << "********************" << endl;
        cout << endl << "SOLVER FAILED TO CONVERGE CONVERGED in " << NLiter
        << " iterations with residual norm " << resnorm[0] << endl;
        cout << "********************" << endl;
      }
    }
  }
  
  // Only rank 0 sets status, and every rank must cut the time step together
  if (!is_adjoint) {
    int gstatus = 0;
    Teuchos::reduceAll(*Comm, Teuchos::REDUCE_MAX, 1, &status, &gstatus);
    status = gstatus;
  }
  
  debugger->print(1, "******** Finished SolverManager::nonlinearSolver");
  
  return status;
}

// ========================================================================================
// ========================================================================================

template<class Node>
int SolverManager<Node>::explicitSolver(const size_t & set, const size_t & stage,
                                        vector<vector_RCP> & sol, // [set]
                                        vector<vector_RCP> & sol_stage, // [stage]
                                        vector<vector_RCP> & sol_prev, // [step]
                                        vector<vector_RCP> & phi, // [set]
                                        vector<vector_RCP> & phi_stage, // [stage]
                                        vector<vector_RCP> & phi_prev) { // [step]
  
  
  // Goal is just to update sol_stage[stage]
  // Other solutions are just used in assembler for gather operations

  Teuchos::TimeMonitor localtimer(*explicitsolvertimer);
  
  debugger->print(1, "******** Starting SolverManager::explicitSolver ...");
  
  int status = 0;

  // Built here rather than in setupExplicitMass(), since it needs finalized functions
  if (averaged_loss && (int)set == averaged_loss_set) {
    if (!averaged_loss_ready) {
      this->setupAveragedLoss(set);
    }
    TEUCHOS_TEST_FOR_EXCEPTION(deltat != averaged_loss_dt, std::runtime_error,
                               "Error: averaged loss does not support a changing time step");
  }

  assembler->updatePhysicsSet(set);
  
  if (usestrongDBCs) {
    this->setDirichlet(set,sol_stage[stage]);
  }
  
  vector_RCP current_res, current_res_over;
  if (store_vectors) {
    current_res = res[set];
    current_res_over = res_over[set];
  }
  else {
    current_res = linalg->getNewVector(set);
    if (linalg->getHaveOverlapped()) {
      current_res_over = linalg->getNewOverlappedVector(set);
    }
    else {
      current_res_over = current_res;
    }
  }

  // 'exact B update': du = -dt b C_h E^{n+1} replaces B's residual and mass solve
  const bool curl = explicit_cfg.curl_update && set == 1;

  // *********************** COMPUTE THE RESIDUAL **************************

  if (!curl) {
    current_res_over->putScalar(0.0);
    matrix_RCP J_over;

    auto paramvec = params->getDiscretizedParamsOver();
    auto paramdot = params->getDiscretizedParamsDotOver();
    assembler->assembleRes(set, stage, sol, sol_stage, sol_prev, phi, phi_stage, phi_prev,
                           paramvec, paramdot, current_res_over, J_over, isTransient, current_time, deltat);

    if (linalg->getHaveOverlapped()) {
      linalg->exportVectorFromOverlapped(set, current_res, current_res_over);
    }
  }

  //KokkosTools::print(current_res);
  
  // *********************** SOLVE THE LINEAR SYSTEM **************************
  
  vector_RCP current_du;
  if (store_vectors) {
    current_du = du[set];
  }
  else {
    current_du = linalg->getNewVector(set);
  }

  bool update = true;
  if (curl) {
    this->applyExplicitCurl(sol[0], current_du, deltat*butcher_b[set](stage));
  }
  else {
    update = this->applyExplicitMassInverse(set, current_res, current_du, stage);
  }
  if (update) {

    if (explicitMassInv[set].mode != ExplicitMassInverse::Mode::Lumped) {
      vector_RCP current_du_over;
      if (store_vectors) {
        current_du_over = du_over[set];
      }
      else if (linalg->getHaveOverlapped()) {
        current_du_over = linalg->getNewOverlappedVector(set);
      }
      else {
        current_du_over = current_du;
      }
      if (linalg->getHaveOverlapped()) {
        linalg->importVectorToOverlapped(set, current_du_over, current_du);
      }
      
      sol_stage[stage]->update(1.0, *(current_du_over), 1.0);
      
    }
    else {
      vector_RCP current_sol;
      if (linalg->getHaveOverlapped()) {
        current_sol = linalg->getNewVector(set);
        linalg->exportVectorFromOverlappedReplace(set, current_sol, sol_stage[stage]);
      }
      else {
        current_sol = sol_stage[stage];
      }

      current_sol->update(1.0, *(current_du), 1.0);

      if (linalg->getHaveOverlapped()) {
        linalg->importVectorToOverlapped(set, sol_stage[stage], current_sol);
      }
    }
    
  }
  
  if (verbosity>=10) {
    Teuchos::Array<typename Teuchos::ScalarTraits<ScalarT>::magnitudeType> unorm(1);
    sol_stage[stage]->norm2(unorm);
    if (Comm->getRank() == 0) {
      cout << endl << "*********************************************************" << endl;
      cout << "***** Explicit integrator: L2 norm of (overlapped/ghosted) solution: " << unorm[0] << endl;
      cout << "*********************************************************" << endl;
    }
  }
  
  debugger->print(1, "******** Finished SolverManager::explicitSolver");

  return status;
}

// ========================================================================================
// Specialized PCG
// ========================================================================================

template<class Node>
void SolverManager<Node>::PCG(const size_t & set, matrix_RCP & J, vector_RCP & b, vector_RCP & x,
                              vector_RCP & M, const ScalarT & tol, const int & maxiter) {
  
  Teuchos::TimeMonitor localtimer(*PCGtimer);
  
  typedef typename Node::execution_space LA_exec;
  
  Teuchos::Array<typename Teuchos::ScalarTraits<ScalarT>::magnitudeType> dotprod(1);
  
  ScalarT rho = 1.0, rho1 = 0.0, alpha = 0.0, beta = 1.0, pq = 0.0;
  ScalarT one = 1.0, zero = 0.0;
  
  vector_RCP p, q, r, z;
  if (store_vectors) {
    p = p_pcg[set];
    q = q_pcg[set];
    r = r_pcg[set];
    z = z_pcg[set];
  }
  else {
    p = linalg->getNewVector(set);
    q = linalg->getNewVector(set);
    r = linalg->getNewVector(set);
    z = linalg->getNewVector(set);
  }
  
  p->putScalar(zero);
  q->putScalar(zero);
  r->putScalar(zero);
  z->putScalar(zero);
  
  int iter=0;
  Teuchos::Array<typename Teuchos::ScalarTraits<ScalarT>::magnitudeType> rnorm(1);
  {
    Teuchos::TimeMonitor localtimer(*PCGApplyOptimer);
    J->apply(*x,*q);
  }
  
  r->assign(*b);
  r->update(-one,*q,one);
  
  r->norm2(rnorm);
  ScalarT r0 = rnorm[0];
  
  auto M_view = M->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  auto r_view = r->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  auto z_view = z->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  
  while (iter<maxiter && rnorm[0]/r0>tol) {
    
    {
      Teuchos::TimeMonitor localtimer(*PCGApplyPrectimer);
      parallel_for("PCG apply prec",
                   RangePolicy<LA_exec>(0,z_view.extent(0)),
                   MRHYDE_LAMBDA (const int k ) {
        z_view(k,0) = r_view(k,0)/M_view(k,0);
      });
    }
    
    rho1 = rho;
    r->dot(*z, dotprod);
    rho = dotprod[0];
    if (iter == 0) {
      p->assign(*z);
    }
    else {
      beta = rho/rho1;
      p->update(one,*z,beta);
    }
    
    {
      Teuchos::TimeMonitor localtimer(*PCGApplyOptimer);
      J->apply(*p,*q);
    }
    
    p->dot(*q,dotprod);
    pq = dotprod[0];
    alpha = rho/pq;
    
    x->update(alpha,*p,one);
    r->update(-one*alpha,*q,one);
    r->norm2(rnorm);
    
    iter++;
  }
  if (verbosity >= 10 && Comm->getRank() == 0) {
    cout << " ******* PCG Convergence Information: " << endl;
    cout << " *******     Iter: " << iter << "   " << "rnorm = " << rnorm[0]/r0 << endl;
  }
}

// ========================================================================================
// Specialized matrix-free PCG
// ========================================================================================

template<class Node>
void SolverManager<Node>::matrixFreePCG(const size_t & set, vector_RCP & b, vector_RCP & x,
                                        vector_RCP & M, const ScalarT & tol, const int & maxiter) {
  
  Teuchos::TimeMonitor localtimer(*PCGtimer);
  
  typedef typename Node::execution_space LA_exec;
  
  Teuchos::Array<typename Teuchos::ScalarTraits<ScalarT>::magnitudeType> dotprod(1);
  
  ScalarT rho = 1.0, rho1 = 0.0, alpha = 0.0, beta = 1.0, pq = 0.0;
  ScalarT one = 1.0, zero = 0.0;
  
  vector_RCP p, q, r, z, p_over, q_over;
  if (store_vectors) {
    p = p_pcg[set];
    q = q_pcg[set];
    r = r_pcg[set];
    z = z_pcg[set];
    p_over = p_pcg_over[set];
    q_over = q_pcg_over[set];
  }
  else {
    p = linalg->getNewVector(set);
    q = linalg->getNewVector(set);
    r = linalg->getNewVector(set);
    z = linalg->getNewVector(set);
    if (linalg->getHaveOverlapped()) {
      p_over = linalg->getNewOverlappedVector(set);
      q_over = linalg->getNewOverlappedVector(set);
    }
    else {
      p_over = p;
      q_over = q;
    }
  }
   
  p->putScalar(zero);
  q->putScalar(zero);
  r->putScalar(zero);
  z->putScalar(zero);
  
  if (linalg->getHaveOverlapped()) {
    p_over->putScalar(zero);
    q_over->putScalar(zero);
  }

  int iter=0;
  Teuchos::Array<typename Teuchos::ScalarTraits<ScalarT>::magnitudeType> rnorm(1);
  
  {
    Teuchos::TimeMonitor localtimer(*PCGApplyOptimer);
    if (linalg->getHaveOverlapped()) {
      linalg->importVectorToOverlapped(set, p_over, x);
    }
    else {
      p_over->assign(*x);
    }
    assembler->applyMassMatrixFree(set, p_over, q_over);
    if (linalg->getHaveOverlapped()) {
      linalg->exportVectorFromOverlapped(set, q, q_over);
    }
  }
  
  r->assign(*b);
  r->update(-one,*q,one);
  
  // Fixed DOFs: zero r and M*p there, so the iteration only sees M_II and x keeps its fixed values
  auto fixed = explicitFixedDOF[set];
  auto r_view = r->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  auto q_view = q->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  parallel_for("PCG mask res",
               RangePolicy<LA_exec>(0,r_view.extent(0)),
               MRHYDE_LAMBDA (const int k ) {
    if (fixed(k)) {
      r_view(k,0) = 0.0;
    }
  });
  
  r->norm2(rnorm);
  ScalarT r0 = rnorm[0];
  
  auto M_view = M->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  auto z_view = z->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  
  while (iter<maxiter && rnorm[0]/r0>tol) {
    
    {
      Teuchos::TimeMonitor localtimer(*PCGApplyPrectimer);
      parallel_for("PCG apply prec",
                   RangePolicy<LA_exec>(0,z_view.extent(0)),
                   MRHYDE_LAMBDA (const int k ) {
        z_view(k,0) = r_view(k,0)/M_view(k,0);
      });
    }
    
    rho1 = rho;
    r->dot(*z, dotprod);
    rho = dotprod[0];
    if (iter == 0) {
      p->assign(*z);
    }
    else {
      beta = rho/rho1;
      p->update(one,*z,beta);
    }
    
    {
      Teuchos::TimeMonitor localtimer(*PCGApplyOptimer);
      if (linalg->getHaveOverlapped()) {
        linalg->importVectorToOverlapped(set, p_over, p);
      }
      q_over->putScalar(zero);
      assembler->applyMassMatrixFree(set, p_over, q_over);
      if (linalg->getHaveOverlapped()) {
        linalg->exportVectorFromOverlapped(set, q, q_over);
      }
      parallel_for("PCG mask Mp",
                   RangePolicy<LA_exec>(0,q_view.extent(0)),
                   MRHYDE_LAMBDA (const int k ) {
        if (fixed(k)) {
          q_view(k,0) = 0.0;
        }
      });
    }
    
    p->dot(*q,dotprod);
    pq = dotprod[0];
    alpha = rho/pq;
    
    x->update(alpha,*p,one);
    r->update(-one*alpha,*q,one);
    r->norm2(rnorm);
    
    iter++;
  }
  if (verbosity >= 10 && Comm->getRank() == 0) {
    cout << " ******* PCG Convergence Information: " << endl;
    cout << " *******     Iter: " << iter << "   " << "rnorm = " << rnorm[0]/r0 << endl;
  }
}

// ========================================================================================
// x = wt*P q(D^-1 M) D^-1 P rhs: Chebyshev semi-iteration on [lo, hi] from x = 0, so a fixed linear map; rhs is overwritten
// ========================================================================================

template<class Node>
void SolverManager<Node>::chebyshevMassInverse(const size_t & set, const ExplicitMassInverse & minv,
                                               const ScalarT & wt, vector_RCP & rhs, vector_RCP & x) {
  typedef typename Node::execution_space LA_exec;
  const ScalarT theta = 0.5*(minv.hi + minv.lo), delta = 0.5*(minv.hi - minv.lo);
  auto fixed = explicitFixedDOF[set];
  {
    auto r_v = rhs->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
    auto x_v = x->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
    auto dm = diagMass[set]->template getLocalView<LA_device>(Tpetra::Access::ReadOnly);
    // The masked 1/D keeps x and every search direction zero on fixed DOFs, so M acts as its free block
    parallel_for("explicit Chebyshev start", RangePolicy<LA_exec>(0,r_v.extent(0)), MRHYDE_LAMBDA (const int k) {
      r_v(k,0) *= wt;
      x_v(k,0) = fixed(k) ? 0.0 : r_v(k,0)/(theta*dm(k,0));
    });
  }
  if (minv.degree == 1) {
    return;
  }
  vector<vector_RCP> & work = explicitChebWork[set];
  vector_RCP d = work[0], q = work[1];
  vector_RCP d_over = work.size() > 2 ? work[2] : d, q_over = work.size() > 2 ? work[3] : q;
  d->assign(*x);
  ScalarT rho = delta/theta;
  for (int j=1; j<minv.degree; ++j) {
    if (assembler->matrix_free) {
      if (linalg->getHaveOverlapped()) {
        linalg->importVectorToOverlapped(set, d_over, d);
      }
      q_over->putScalar(0.0);
      assembler->applyMassMatrixFree(set, d_over, q_over);
      if (linalg->getHaveOverlapped()) {
        linalg->exportVectorFromOverlapped(set, q, q_over);
      }
    }
    else {
      explicitMass[set]->apply(*d, *q);
    }
    const ScalarT rho_new = 1.0/(2.0*theta/delta - rho), c1 = rho_new*rho, c2 = 2.0*rho_new/delta;
    rho = rho_new;
    {
      auto r_v = rhs->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
      auto d_v = d->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
      auto x_v = x->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
      auto q_v = q->template getLocalView<LA_device>(Tpetra::Access::ReadOnly);
      auto dm = diagMass[set]->template getLocalView<LA_device>(Tpetra::Access::ReadOnly);
      parallel_for("explicit Chebyshev step", RangePolicy<LA_exec>(0,r_v.extent(0)), MRHYDE_LAMBDA (const int k) {
        r_v(k,0) -= q_v(k,0);
        d_v(k,0) = c1*d_v(k,0) + (fixed(k) ? 0.0 : c2*r_v(k,0)/dm(k,0));
        x_v(k,0) += d_v(k,0);
      });
    }
  }
}
