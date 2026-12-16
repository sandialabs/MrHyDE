/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for
 large-scale multiphysics and multiscale systems.

 Questions? Contact Tim Wildey (tmwilde@sandia.gov)
 ************************************************************************/

// ========================================================================================
// Rank-0 section banner.
// ========================================================================================

static void printSectionBanner(int rank, const std::string & title) {
  if (rank != 0) return;
  static const std::string rule(65, '=');
  std::cout << "\n" << rule << "\n"
            << "  " << title << "\n"
            << rule << std::endl;
}

// ========================================================================================
// Best rel err over ROL FD table rows [h, analytic, FD, abs_err].
// ========================================================================================

static std::pair<double,double>
computeBestRelErr(const std::vector<std::vector<ScalarT>> & fd_table) {
  double best_rel = std::numeric_limits<double>::infinity();
  double best_h   = 0.0;
  if (fd_table.empty()) return {0.0, 0.0};
  for (const auto & row : fd_table) {
    if (row.size() < 4) continue;
    double h       = row[0];
    double a       = row[1];
    double abs_err = row[3];
    double denom   = std::max(std::abs(a), 1.0e-300);
    double rel     = std::abs(abs_err) / denom;
    if (rel < best_rel) { best_rel = rel; best_h = h; }
  }
  if (!std::isfinite(best_rel)) best_rel = 0.0;
  return {best_rel, best_h};
}

// ========================================================================================
// Run checkGradient with optional point redirect + curvature-trap hint.
// If "FD Check Random Seed" is set, randomize x for the check only, then restore.
// Summary tag, e.g. GRAD-CHECK.
// ========================================================================================

template<typename CheckFn>
static void runFDGradientCheck(Teuchos::ParameterList & ROLsettings,
                               Teuchos::RCP<ROL::Vector<ScalarT>> x,
                               int rank,
                               const char * tag,
                               CheckFn && checkFn) {
  Teuchos::RCP<ROL::Vector<ScalarT>> x_save = Teuchos::null;
  if (ROLsettings.sublist("General").isParameter("FD Check Random Seed")) {
    int seed = ROLsettings.sublist("General").get<int>("FD Check Random Seed", 1);
    ScalarT scale = ROLsettings.sublist("General").get<double>("FD Check Random Scale", 1.0);
    x_save = x->clone();
    x_save->set(*x);
    srand(seed);
    x->randomize(-scale, scale);
    if (rank == 0) {
      cout << std::scientific << std::setprecision(2);
      cout << "[FDCHECK-REDIRECT] FD check redirected to random parameter "
           << "vector (seed=" << seed << ", scale=" << scale
           << "). Optimizer initial iterate is unchanged.\n";
    }
  }

  auto fd_table = checkFn();

  // Best rel err across tested h; hint if check fails (best_rel > 1).
  if (rank == 0 && !fd_table.empty()) {
    auto [best_rel, best_h] = computeBestRelErr(fd_table);
    cout << std::scientific << std::setprecision(2);
    cout << "[" << tag << "] best rel_err = " << best_rel
         << "   at h = " << best_h << "\n";
    if (best_rel > 1.0) {
      cout << "[FDCHECK-HINT] best rel_err > 1.\n"
           << "  Likely causes and fixes:\n"
           << "    1) Degenerate start point: g.d is at the noise floor, so FD sees\n"
           << "       curvature and noise, not the gradient.\n"
           << "       Fix: 'FD Check Random Seed: 42' under Analysis:ROL2:General:\n"
           << "       (does not change the optimizer's initial iterate).\n"
           << "    2) A dominant regularizer weight makes the check validate the reg\n"
           << "       path, not the state-adjoint objective path.\n"
           << "       Fix: zero every Regularization functions weight. If the\n"
           << "       remaining signal is below FD noise, raise 'FD Check Random\n"
           << "       Scale' (default 1.0).\n";
    }
  }

  if (!Teuchos::is_null(x_save)) {
    x->set(*x_save);
  }
}

// ========================================================================================
// FD-check direction. seed_offset keeps checkHessSym directions distinct.
// ========================================================================================

static void seedDirection(Teuchos::ParameterList & ROLsettings,
                          Teuchos::RCP<ROL::Vector<ScalarT>> & dir,
                          int seed_offset) {
  auto & general = ROLsettings.sublist("General");
  if (general.get("FD Check Use Ones Vector", false)) {
    dir->setScalar(1.0);
    return;
  }
  if (general.isParameter("FD Check Seed")) {
    int seed = general.get<int>("FD Check Seed", 1);
    srand(seed + seed_offset);
  }
  else {
    srand(time(NULL));
  }
  dir->randomize();
  if (general.isParameter("FD Scale")) {
    ScalarT scale = general.get<double>("FD Scale", 1.0);
    dir->scale(scale);
  }
}

// ========================================================================================
// Finite-difference order for checkGradient and checkHessVec (ROL accepts 1-4).
// Order 1 is the one-sided difference, whose error is curvature*h + roundoff/h; on a
// quadratic objective order 2 (central) cancels the curvature term. Order k costs k
// evaluations per step instead of 1: value solves for the gradient check, gradient
// solves for the Hessian-vector check.
// ========================================================================================

static int readFDCheckOrder(Teuchos::ParameterList & ROLsettings) {
  int order = ROLsettings.sublist("General").get<int>("FD Check Order", 1);
  TEUCHOS_TEST_FOR_EXCEPTION(order < 1 || order > 4, std::invalid_argument,
                             "Error: 'FD Check Order' must be 1, 2, 3 or 4 (2 is the central "
                             "difference), got " + std::to_string(order) + ".");
  return order;
}

static void printFDCheckOrder(int rank, int order) {
  if (rank != 0 || order == 1) return;
  std::cout << "[FDCHECK-ORDER] finite-difference order " << order
            << (order == 2 ? " (central difference)" : "") << std::endl;
}

// ========================================================================================
// Algebraic HessVec checks for LQ problems (H*0, bilinearity, Rayleigh).
// ========================================================================================

static void runAlgebraicHvChecks(Teuchos::ParameterList & ROLsettings,
                                 Teuchos::RCP<ROL::Vector<ScalarT>> x,
                                 Teuchos::RCP<ROL::Objective<ScalarT>> obj,
                                 int rank) {
  Teuchos::RCP<ROL::Vector<ScalarT>> v1 = x->clone();
  Teuchos::RCP<ROL::Vector<ScalarT>> v2 = x->clone();
  seedDirection(ROLsettings, v1, 2);
  seedDirection(ROLsettings, v2, 3);

  Teuchos::RCP<ROL::Vector<ScalarT>> Hv1 = x->clone();
  Teuchos::RCP<ROL::Vector<ScalarT>> Hv2 = x->clone();
  Teuchos::RCP<ROL::Vector<ScalarT>> zero_v = x->clone();
  Teuchos::RCP<ROL::Vector<ScalarT>> Hz    = x->clone();
  ScalarT tol = 1.0e-14;

  // [HV-ZERO] H*0 must be exactly zero.
  zero_v->zero();
  Hz->zero();
  obj->hessVec(*Hz, *zero_v, *x, tol);
  ScalarT hv0 = Hz->norm();

  Hv1->zero();
  Hv2->zero();
  obj->hessVec(*Hv1, *v1, *x, tol);
  obj->hessVec(*Hv2, *v2, *x, tol);

  // [HV-BILINEARITY] H(a*v1 + b*v2) - (a*Hv1 + b*Hv2) must be zero (exact identity on LQ).
  const ScalarT a = 1.7;
  const ScalarT b = -0.3;
  Teuchos::RCP<ROL::Vector<ScalarT>> vc = x->clone();
  Teuchos::RCP<ROL::Vector<ScalarT>> Hvc = x->clone();
  vc->zero();
  vc->axpy(a, *v1);
  vc->axpy(b, *v2);
  Hvc->zero();
  obj->hessVec(*Hvc, *vc, *x, tol);
  Teuchos::RCP<ROL::Vector<ScalarT>> ref = x->clone();
  ref->zero();
  ref->axpy(a, *Hv1);
  ref->axpy(b, *Hv2);
  ScalarT ref_norm = ref->norm();
  ref->axpy(-1.0, *Hvc);
  ScalarT bilin_abs = ref->norm();
  ScalarT bilin_rel = (ref_norm > 0.0 ? bilin_abs / ref_norm : bilin_abs);

  // [HV-RAYLEIGH] <v_i, H v_i> must be nonneg on convex LQ.
  // Check for accidental sign flip in the second-order adjoint RHS.
  ScalarT ray1 = v1->apply(*Hv1);
  ScalarT ray2 = v2->apply(*Hv2);

  if (rank == 0) {
    std::cout << "[HV-ZERO] || H*0 || = " << hv0 << std::endl;
    std::cout << "[HV-BILINEARITY] || H(a*v1+b*v2) - (a*Hv1 + b*Hv2) || = " << bilin_abs
              << "   relative = " << bilin_rel << std::endl;
    std::cout << "[HV-RAYLEIGH] <v1, H v1> = " << ray1
              << "   <v2, H v2> = " << ray2 << std::endl;
  }
}

// ========================================================================================
// Rank 0, verbosity 5: which Hessian MrHyDE_Objective::hessVec applies.
// ========================================================================================

static void reportHessianPath(Teuchos::ParameterList & ROLsettings, const bool exact, const int verbosity,
                              const int rank) {
  if (rank != 0 || verbosity < 5) {
    return;
  }
  const bool secant = ROLsettings.isSublist("General") && ROLsettings.sublist("General").isSublist("Secant") &&
                      ROLsettings.sublist("General").sublist("Secant").isParameter("Use as Hessian") &&
                      ROLsettings.sublist("General").sublist("Secant").get<bool>("Use as Hessian");
  cout << "[HESSIAN] " << (exact ? "exact: tangent sweeps with src_gate = 0"
                                 : "finite differences of the gradient (no src_gate parameter)")
       << (secant ? " (secant model; hessVec unused)" : "") << endl;
}

// ========================================================================================
// Shared FD / hessVec / secant checks for ROLSolve and ROL2Solve.
// ========================================================================================

static void runOptCheckBlock(Teuchos::ParameterList & ROLsettings,
                             Teuchos::RCP<ROL::Vector<ScalarT>> x,
                             Teuchos::RCP<ROL::Objective<ScalarT>> obj,
                             int rank) {
  const int fd_order = readFDCheckOrder(ROLsettings);

  Teuchos::RCP<ROL::Vector<ScalarT>> d = x->clone();
  seedDirection(ROLsettings, d, 0);

  printSectionBanner(rank, "Gradient check");
  printFDCheckOrder(rank, fd_order);
  runFDGradientCheck(ROLsettings, x, rank, "GRAD-CHECK", [&]() {
    return obj->checkGradient(*x, *d, (rank == 0), std::cout,
                              ROL_NUM_CHECKDERIV_STEPS, fd_order);
  });

  auto & general = ROLsettings.sublist("General");

  // ROL's "apply and dual" line catches a metric that reaches dot() but not dual().
  if (general.get("Do vector check", false)) {
    printSectionBanner(rank, "Vector space check");
    // checkVector works from the vector it is called on, so a deck whose initial
    // iterate is zero makes every line of it vacuously zero. Seed all three.
    Teuchos::RCP<ROL::Vector<ScalarT>> vx = x->clone(), vy = x->clone(), vz = x->clone();
    seedDirection(ROLsettings, vx, 1);
    seedDirection(ROLsettings, vy, 2);
    seedDirection(ROLsettings, vz, 3);
    std::vector<ScalarT> vcheck = vx->checkVector(*vy, *vz, (rank == 0), std::cout);
    ScalarT worst = 0.0;
    for (size_t i=0; i<vcheck.size(); ++i) { worst = std::max(worst, std::abs(vcheck[i])); }
    const ScalarT scale = std::max(vx->norm(), std::max(vy->norm(), vz->norm()));
    if (rank == 0) {
      std::cout << "[VECTOR-CHECK] worst consistency error = " << worst
                << "   relative to max ||x|| = " << (scale > 0.0 ? worst/scale : worst) << std::endl;
    }
  }

  if (general.get("Do exact hessvec check", false)) {
    printSectionBanner(rank, "Hessian-vector check");
    printFDCheckOrder(rank, fd_order);
    runFDGradientCheck(ROLsettings, x, rank, "HESSVEC-CHECK", [&]() {
      return obj->checkHessVec(*x, *d, (rank == 0), std::cout,
                               ROL_NUM_CHECKDERIV_STEPS, fd_order);
    });

    printSectionBanner(rank, "Hessian symmetry check");
    Teuchos::RCP<ROL::Vector<ScalarT>> d2 = x->clone();
    seedDirection(ROLsettings, d2, 1);
    obj->checkHessSym(*x, *d, *d2, (rank == 0));
  }

  if (general.get("Do algebraic hessvec check", false)) {
    printSectionBanner(rank, "Algebraic Hessian-vector checks");
    runAlgebraicHvChecks(ROLsettings, x, obj, rank);
  }

  if (general.get("Do secant identity check", false)) {
    printSectionBanner(rank, "Secant identity check");
    // For LQ / affine grad: Hv = grad(x+v) - grad(x) at unit step.
    Teuchos::RCP<ROL::Vector<ScalarT>> gx  = x->clone();
    Teuchos::RCP<ROL::Vector<ScalarT>> gxv = x->clone();
    Teuchos::RCP<ROL::Vector<ScalarT>> xv  = x->clone();
    Teuchos::RCP<ROL::Vector<ScalarT>> hv  = x->clone();
    ScalarT gtol = 1.0e-14;

    obj->gradient(*gx, *x, gtol);
    xv->set(*x);
    xv->axpy(1.0, *d);
    obj->gradient(*gxv, *xv, gtol);
    obj->hessVec(*hv, *d, *x, gtol);

    gxv->axpy(-1.0, *gx);
    ScalarT ref = gxv->norm();
    gxv->axpy(-1.0, *hv);
    ScalarT err = gxv->norm();
    if (rank == 0) {
      std::cout << "[SECANT-IDENTITY] || Hv - (grad(x+v) - grad(x)) || = " << err
                << "   relative = " << (ref > 0 ? err/ref : err) << std::endl;
    }
  }
}

// ========================================================================================
// ========================================================================================

void AnalysisManager::run()
{

  debugger_->print("**** Starting AnalysisManager::run ...");

  std::string analysis_type = settings_->sublist("Analysis").get<string>("analysis type", "forward");
  this->run(analysis_type);

  debugger_->print("**** Finished analysis::run");
}

// ========================================================================================
// ========================================================================================

void AnalysisManager::run(std::string &analysis_type) {

  // There are several cases where one may want to modify the parameters from file
  bool params_from_file = settings_->sublist("Analysis").get<bool>("read parameters from file", false);
  if (params_from_file) {
    MrHyDE_OptVector fileparams = this->recoverParametersFromFile();
    params_->updateParams(fileparams);
  }
  
  if (analysis_type == "forward") {
    this->forwardSolve();
  }
  else if (analysis_type == "adjoint") {
    
    // Just running an adjoint means we need to read in, recover, or compute the forward state and parameters (see above)
        
    string fwdrecovery = settings_->sublist("Analysis").get<string>("forward state recovery type", "file");
    if (fwdrecovery == "file") {
      string statefilebase = settings_->sublist("Analysis").get<string>("state recovery file", "state");
      solver_->recoverForwardStateFromFile(statefilebase);
    }
    else if (fwdrecovery == "checkpointing") {
      // The checkpointed adjoint recomputes states from its own checkpoints, but
      // the objective still has to be evaluated along the trajectory once, so run
      // a forward pass.  Storage is off, so nothing is kept.
      this->forwardSolve();
    }
    else if (fwdrecovery == "recompute") {
      this->forwardSolve();
    }
    else {
      // throw an error
      TEUCHOS_TEST_FOR_EXCEPTION(true, std::runtime_error, "Error: unrecognized forward state recovery type: " + fwdrecovery);
    }
    
    
    MrHyDE_OptVector sens = this->adjointSolve();
    bool writesens = settings_->sublist("Analysis").get<bool>("write gradient to file", false);
    if (writesens) {
      string filebase = settings_->sublist("Analysis").get<string>("gradient storage file", "grad");
      this->writeOptVectorToFile(sens, filebase, false);
    }
  }
  else if (analysis_type == "forward+adjoint") {
    this->forwardSolve();
    MrHyDE_OptVector sens = this->adjointSolve();
    bool writesens = settings_->sublist("Analysis").get<bool>("write gradient to file", false);
    if (writesens) {
      string filebase = settings_->sublist("Analysis").get<string>("gradient storage file", "grad");
      this->writeOptVectorToFile(sens, filebase, false);
    }
  }
  else if (analysis_type == "dry run") {
    cout << " **** MrHyDE has completed the dry run with verbosity: " << verbosity_ << endl;
  }
  else if (analysis_type == "UQ") {
    vector<Teuchos::Array<ScalarT>> response_values = this->UQSolve();
  }
  else if (analysis_type == "ROL") {
    this->ROLSolve();
  }
  else if (analysis_type == "ROL2") {
    this->ROL2Solve();
  }
  else if (analysis_type == "hessian") {
    this->hessianSolve();
  }
  else if (analysis_type == "ROLStoch") {
    this->ROLStochSolve();
  }
#if defined(MrHyDE_ENABLE_HDSA)
  else if (analysis_type == "HDSA") {
    this->HDSASolve();
  }
  else if (analysis_type == "readExo+forward") {
    this->readExoForwardSolve();
  }
#endif
  else if (analysis_type == "DCI") {
    this->DCISolve();
  }
  else if (analysis_type == "Scalable DCI") {
    this->ScalableDCISolve();
  }
  else if (analysis_type == "Scalable Bayes") {
    this->ScalableBayesSolve();
  }
  else if (analysis_type == "restart") {
    this->restartSolve();
  }
  else {
    std::cout << "Unknown analysis option: " << analysis_type << std::endl;
    std::cout << "Valid and tested options: dry run, forward, adjoint, forward+adjoint, UQ, ROL, ROL2, hessian, DCI" << std::endl;
  }
  
  // There are several cases where one may want to write the parameters to file
  // Writing the state to file is handled by the postprocess manager
  bool params_to_file = settings_->sublist("Analysis").get<bool>("write parameters to file", false);
  if (params_to_file) {
    string filebase = settings_->sublist("Analysis").get<string>("parameter storage file", "params");
    MrHyDE_OptVector current_params = params_->getCurrentVector();
    this->writeOptVectorToFile(current_params, filebase);
  }
  
}

// ========================================================================================
// ========================================================================================

void AnalysisManager::forwardSolve() {
  ScalarT objfun = 0.0;
  solver_->forwardModel(objfun);
  postproc_->report();
}

// ========================================================================================
// ========================================================================================

MrHyDE_OptVector AnalysisManager::adjointSolve()
{

  MrHyDE_OptVector xtmp = params_->getCurrentVector();
  auto grad = xtmp.clone();
  MrHyDE_OptVector sens =
      Teuchos::dyn_cast<MrHyDE_OptVector>(const_cast<ROL::Vector<ScalarT> &>(*grad));
  sens.zero();
  solver_->adjointModel(sens);
  return sens;
}

// ========================================================================================
// ========================================================================================

vector<Teuchos::Array<ScalarT>> AnalysisManager::UQSolve()
{

  vector<Teuchos::Array<ScalarT>> response_values;

  // Build the uq manager
  Teuchos::ParameterList uqsettings_ = settings_->sublist("Analysis").sublist("UQ");
  vector<string> param_types = params_->stochastic_distribution;
  vector<ScalarT> param_means = params_->getStochasticParams("mean");
  vector<ScalarT> param_vars = params_->getStochasticParams("variance");
  vector<ScalarT> param_mins = params_->getStochasticParams("min");
  vector<ScalarT> param_maxs = params_->getStochasticParams("max");
  UQManager uq(comm_, uqsettings_, param_types, param_means, param_vars, param_mins, param_maxs);

  // Collect some settings_
  int numstochparams_ = param_types.size();
  int numsamples = uqsettings_.get<int>("samples", 100);
  int maxsamples = uqsettings_.get<int>("max samples", numsamples); // needed for generating subsets of samples
  int seed = uqsettings_.get<int>("seed", 1234);
  bool regenerate_rotations = uqsettings_.get<bool>("regenerate grain rotations", false);
  bool regenerate_grains = uqsettings_.get<bool>("regenerate grains", false);
  bool write_sol_text = uqsettings_.get<bool>("write solutions to text file", false);
  bool write_samples = uqsettings_.get<bool>("write samples", false);
  bool only_write_final = uqsettings_.get<bool>("only write final time", false);
  bool compute_adjoint = uqsettings_.get<bool>("compute adjoint", false);
  bool write_adjoint_text = uqsettings_.get<bool>("write adjoint to text file", false);
  int output_freq = uqsettings_.get<int>("output frequency", 1);

  bool finite_difference = uqsettings_.get<bool>("compute finite difference", false);
  int fd_component = uqsettings_.get<int>("finite difference component", 0);
  double fd_delta = uqsettings_.get<double>("finite difference delta", 1.0e-5);

  // Generate the samples (wastes memory if requires large number of samples in high-dim space)
  Kokkos::View<ScalarT **, HostDevice> samplepts = uq.generateSamples(maxsamples, seed);
  // Adjust the number of samples (if necessary)
  numsamples = std::min(numsamples, static_cast<int>(samplepts.extent(0)));
  Kokkos::View<int *, HostDevice> sampleints = uq.generateIntegerSamples(maxsamples, seed);

  // Write the samples to file (if requested)
  if (write_samples && comm_->getRank() == 0)
  {
    string sample_file = uqsettings_.get<string>("samples input file", "sample_inputs.dat");
    std::ofstream sampOUT(sample_file.c_str());
    sampOUT.precision(12);
    for (size_type i = 0; i < samplepts.extent(0); ++i)
    {
      for (size_type v = 0; v < samplepts.extent(1); ++v)
      {
        sampOUT << samplepts(i, v) << "  ";
      }
      sampOUT << endl;
    }
    sampOUT.close();
  }

  if (write_sol_text)
  {
    postproc_->save_solution = true;
  }

  if (comm_->getRank() == 0)
  {
    cout << "Running Monte Carlo sampling ..." << endl;
  }
  for (int j = 0; j < numsamples; j++)
  {

    ////////////////////////////////////////////////////////
    // Generate a new realization
    // Update stochastic parameters
    if (numstochparams_ > 0)
    {
      vector<ScalarT> currparams_;
      if (comm_->getRank() == 0)
      {
        cout << "New params: ";
      }
      for (int i = 0; i < numstochparams_; i++)
      {
        if (finite_difference && fd_component == i)
        {
          currparams_.push_back(samplepts(j, i) + fd_delta);
        }
        else
        {
          currparams_.push_back(samplepts(j, i));
        }
        if (comm_->getRank() == 0)
        {
          cout << samplepts(j, i) << " ";
        }
      }
      if (comm_->getRank() == 0)
      {
        cout << endl;
      }
      params_->updateParams(currparams_, 2);
    }
    // Update random microstructure
    if (regenerate_grains)
    {
      auto seeds = solver_->mesh->generateNewMicrostructure(sampleints(j));
      solver_->assembler->importNewMicrostructure(sampleints(j), seeds);
    }
    else if (regenerate_rotations)
    {
      this->updateRotationData(sampleints(j));
    }

    // Update the append string in postproc_essor for labelling
    std::stringstream ss;
    ss << "_" << j;
    postproc_->append = ss.str();

    ////////////////////////////////////////////////////////
    // Evaluate the new realization

    this->forwardSolve();
    Teuchos::Array<ScalarT> newresp = postproc_->collectResponses();

    response_values.push_back(newresp);

    ////////////////////////////////////////////////////////

    // The following output is for a specific use case.
    // Should not be used in general (unless you want TB of data)
    if (write_sol_text)
    {
      std::stringstream sfile;
      sfile << "solution." << j << "." << comm_->getRank() << ".dat";
      string filename = sfile.str();
      vector<vector<vector_RCP>> soln = postproc_->soln[0]->extractAllData();
      this->writeSolutionToText(filename, soln, only_write_final);
    }
    if (compute_adjoint)
    {

      postproc_->save_adjoint_solution = true;
      MrHyDE_OptVector sens = this->adjointSolve();

      if (write_adjoint_text)
      {
        std::stringstream sfile;
        sfile << "adjoint." << j << "." << comm_->getRank() << ".dat";
        string filename = sfile.str();
        vector<vector<vector_RCP>> soln = postproc_->adj_soln[0]->extractAllData();
        this->writeSolutionToText(filename, soln);
      }
    }

    // Update the user on the progress
    if (comm_->getRank() == 0 && j % output_freq == 0)
    {
      cout << "Finished evaluating sample number: " << j + 1 << " out of " << numsamples << endl;
    }
  } // end sample loop

  if (comm_->getRank() == 0)
  {

    string sname = uqsettings_.get<string>("samples output file", "sample_outputs.dat");
    std::ofstream respOUT(sname.c_str());
    respOUT.precision(12);
    for (size_t r = 0; r < response_values.size(); r++)
    {
      for (long int s = 0; s < response_values[r].size(); s++)
      {
        respOUT << response_values[r][s] << "  ";
      }
      respOUT << endl;
    }
    respOUT.close();
  }

  if (settings_->sublist("postprocess").get("write solution", true))
  {
    // postproc_->writeSolution(avgsoln, "output_avg");
  }
  // Compute the statistics (mean, variance, probability levels, etc.)
  // uq.computeStatistics(response_values);

  return response_values;
}

// ========================================================================================
// ========================================================================================

void AnalysisManager::ROLSolve()
{

  typedef ScalarT RealT;
  Teuchos::TimeMonitor localtimer(*roltimer);

  Teuchos::RCP<ROL::Objective_MILO<RealT>> obj;
  Teuchos::ParameterList ROLsettings;

  if (settings_->sublist("Analysis").isSublist("ROL"))
    ROLsettings = settings_->sublist("Analysis").sublist("ROL");
  else
    TEUCHOS_TEST_FOR_EXCEPTION(true, std::runtime_error, "Error: MrHyDE could not find the ROL sublist in the input file!  Abort!");

  // New ROL input syntax
  bool use_linesearch = settings_->sublist("Analysis").get("Use Line Search", false);

  ROLsettings.sublist("General").sublist("Secant").set("Type", "Limited-Memory BFGS");
  ROLsettings.sublist("Step").sublist("Descent Method").set("Type", "Newton Krylov");
  ROLsettings.sublist("Step").sublist("Trust Region").set("Subproblem solve", "Truncated CG");

  RealT gtol = ROLsettings.sublist("Status Test").get("Gradient Tolerance", 1e-6);
  RealT stol = ROLsettings.sublist("Status Test").get("Step Tolerance", 1.e-12);
  int maxit = ROLsettings.sublist("Status Test").get("Iteration Limit", 100);

  // Turn off visualization while optimizing
  bool postproc_plot = postproc_->write_solution;
  postproc_->write_solution = false;

  Teuchos::RCP<std::ostream> outStream;
  outStream = Teuchos::rcp(&std::cout, false);
  // Generate data and get objective
  obj = Teuchos::rcp(new ROL::Objective_MILO<RealT>(solver_, postproc_, params_));

  Teuchos::RCP<ROL::Step<RealT>> step;

  if (use_linesearch)
  {
    step = Teuchos::rcp(new ROL::LineSearchStep<RealT>(ROLsettings));
  }
  else
  {
    step = Teuchos::rcp(new ROL::TrustRegionStep<RealT>(ROLsettings));
  }

  Teuchos::RCP<ROL::StatusTest<RealT>> status = Teuchos::rcp(new ROL::StatusTest<RealT>(gtol, stol, maxit));

  ROL::Algorithm<RealT> algo(step, status, false);

  MrHyDE_OptVector xtmp = params_->getCurrentVector();

  Teuchos::RCP<ROL::Vector<ScalarT>> x = xtmp.clone();
  x->set(xtmp);

  // ScalarT roltol = 1e-8;
  //*outStream << "\nTesting objective!!\n";
  // obj->value(*x, roltol);
  //*outStream << "\nObjective evaluation works!!\n";

  // bound contraint
  Teuchos::RCP<ROL::Bounds<RealT>> con;
  bool bound_vars = ROLsettings.sublist("General").get("Bound Optimization Variables", false);

  if (bound_vars)
  {

    // read in bounds for parameters...
    vector<Teuchos::RCP<vector<ScalarT>>> activeBnds = params_->getActiveParamBounds();
    vector<vector_RCP> discBnds = params_->getDiscretizedParamBounds();

    Teuchos::RCP<ROL::Vector<ScalarT>> lo = Teuchos::rcp(new MrHyDE_OptVector(discBnds[0], activeBnds[0], comm_->getRank()));
    Teuchos::RCP<ROL::Vector<ScalarT>> up = Teuchos::rcp(new MrHyDE_OptVector(discBnds[1], activeBnds[1], comm_->getRank()));

    con = Teuchos::rcp(new ROL::Bounds<RealT>(lo, up));

    // create bound constraint
  }

  //////////////////////////////////////////////////////
  // Verification tests
  //////////////////////////////////////////////////////

  // Recovering a data-generating solution
  if (ROLsettings.sublist("General").get("Generate data", false))
  {
    // std::cout << "Generating data ... " << std::endl;
    ScalarT objfun = 0.0;
    if (params_->isParameter("datagen"))
    {
      vector<ScalarT> pval = {1.0};
      params_->setParam(pval, "datagen");
    }
    postproc_->response_type = "none";
    postproc_->compute_objective = false;
    solver_->forwardModel(objfun);
    // std::cout << "Storing data ... " << std::endl;

    for (size_t set = 0; set < postproc_->soln.size(); ++set)
    {
      vector<vector<ScalarT>> times = postproc_->soln[set]->extractAllTimes();
      vector<vector<Teuchos::RCP<LA_MultiVector>>> data = postproc_->soln[set]->extractAllData();

      for (size_t i = 0; i < times.size(); i++)
      {
        for (size_t j = 0; j < times[i].size(); j++)
        {
          postproc_->datagen_soln[set]->store(data[i][j], times[i][j], i);
        }
      }
    }

    // std::cout << "Finished storing data" << std::endl;
    if (params_->isParameter("datagen"))
    {
      vector<ScalarT> pval = {0.0};
      params_->setParam(pval, "datagen");
    }
    postproc_->response_type = "discrete";
    postproc_->compute_objective = true;
    // std::cout << "Finished generating data for inversion " << std::endl;
  }

  reportHessianPath(ROLsettings, params_->isParameter("src_gate"), verbosity_, comm_->getRank());

  // Comparing a gradient/Hessian with finite difference approximation
  if (ROLsettings.sublist("General").get("Do grad+hessvec check", true))
  {
    runOptCheckBlock(ROLsettings, x, obj, comm_->getRank());
  }

  // Teuchos::Time timer("Optimization Time", true);

  // Run algorithm.
  vector<std::string> output;
  if (bound_vars)
  {
    output = algo.run(*x, *obj, *con, (comm_->getRank() == 0)); // only processor of rank 0 print outs
  }
  else
  {
    output = algo.run(*x, *obj, (comm_->getRank() == 0)); // only processor of rank 0 prints out
  }

  ScalarT optTime = 0.0; // timer.stop();

  if (ROLsettings.sublist("General").get("Write Final Parameters", false))
  {
    string outname = ROLsettings.get("Output File Name", "ROL_out.txt");
    std::ofstream respOUT(outname);
    respOUT.precision(16);
    if (comm_->getRank() == 0)
    {

      for (unsigned i = 0; i < output.size(); i++)
      {
        std::cout << output[i];
        respOUT << output[i];
      }
      x->print(std::cout);
    }
    Kokkos::fence();
    x->print(respOUT);

    if (comm_->getRank() == 0)
    {
      if (verbosity_ > 5)
      {
        cout << "Optimization time: " << optTime << " seconds" << endl;
        respOUT << "\nOptimization time: " << optTime << " seconds" << endl;
      }
    }
    respOUT.close();
    string outname2 = "final_params_.dat";
    std::ofstream respOUT2(outname2);
    respOUT2.precision(16);
    x->print(respOUT2);
    respOUT2.close();
  }

  if (postproc_plot)
  {
    postproc_->write_solution = true;
    string outfile = "output_after_optimization.exo";
    postproc_->setNewExodusFile(outfile);
    ScalarT objfun = 0.0;
    solver_->forwardModel(objfun);
    if (ROLsettings.sublist("General").get("Disable source on final output", false))
    {
      vector<bool> newflags(1, false);
      solver_->physics->updateFlags(newflags);
      string outfile = "output_only_control.exo";
      postproc_->setNewExodusFile(outfile);
      solver_->forwardModel(objfun);
    }
  }
  
  if (settings_->sublist("Analysis").get("save parameters to file",false) ) {
    string filebase = settings_->sublist("Analysis").get("parameters file","params");
    MrHyDE_OptVector xtmp = params_->getCurrentVector();
    this->writeOptVectorToFile(xtmp, filebase);
  }
}

// ========================================================================================
// ========================================================================================

void AnalysisManager::ROL2Solve()
{

  typedef ScalarT RealT;

  Teuchos::TimeMonitor localtimer(*rol2timer);

  Teuchos::RCP<ROL::Objective_MILO<RealT>> obj;
  Teuchos::ParameterList ROLsettings;

  if (settings_->sublist("Analysis").isSublist("ROL2"))
    ROLsettings = settings_->sublist("Analysis").sublist("ROL2");
  else
    TEUCHOS_TEST_FOR_EXCEPTION(true, std::runtime_error, "Error: MrHyDE could not find the ROL2 sublist in the input file!  Abort!");

  // Turn off visualization while optimizing
  bool postproc_plot = postproc_->write_solution;
  postproc_->write_solution = false;

  // Output stream.
  ROL::Ptr<std::ostream> outStream;
  ROL::nullstream bhs; // outputs nothing
  if (comm_->getRank() == 0)
  {
    outStream = ROL::makePtrFromRef(std::cout);
  }
  else
  {
    outStream = ROL::makePtrFromRef(bhs);
  }

  // Generate data and get objective
  obj = Teuchos::rcp(new ROL::Objective_MILO<RealT>(solver_, postproc_, params_));

  int write_freq = settings_->sublist("Analysis").get<int>("parameter write frequency", 0);
  if (write_freq > 0 && settings_->sublist("Analysis").get<bool>("write parameters to file", false)) {
    TEUCHOS_TEST_FOR_EXCEPTION(!binaryParameterFiles(settings_->sublist("Analysis"), "parameter storage format")
                               || params_->num_active_params > 0,
                               std::runtime_error, "Error: 'parameter write frequency' needs 'parameter storage format: binary' "
                               "and no active scalar parameters; text and scalar files are rewritten in place, so a run stopped "
                               "during a write would leave parts of two controls.");
    string filebase = settings_->sublist("Analysis").get<string>("parameter storage file", "params");
    obj->setControlWriter(write_freq, [this, filebase](MrHyDE_OptVector & xk) { this->writeOptVectorToFile(xk, filebase); });
  }

  MrHyDE_OptVector xtmp = params_->getCurrentVector();

  Teuchos::RCP<ROL::Vector<ScalarT>> x = xtmp.clone();
  x->set(xtmp);

  // bound constraint
  Teuchos::RCP<ROL::BoundConstraint<RealT>> con;
  bool bound_vars = ROLsettings.sublist("General").get("Bound Optimization Variables", false);

  if (bound_vars)
  {

    // read in bounds for parameters...
    vector<Teuchos::RCP<vector<ScalarT>>> activeBnds = params_->getActiveParamBounds();
    vector<vector_RCP> discBnds = params_->getDiscretizedParamBounds();
    Teuchos::RCP<ROL::Vector<ScalarT>> lo = Teuchos::rcp(new MrHyDE_OptVector(discBnds[0], activeBnds[0], comm_->getRank()));
    Teuchos::RCP<ROL::Vector<ScalarT>> up = Teuchos::rcp(new MrHyDE_OptVector(discBnds[1], activeBnds[1], comm_->getRank()));

    // create bound constraint
    con = Teuchos::rcp(new ROL::Bounds<RealT>(lo, up));
  }

  //////////////////////////////////////////////////////
  // Verification tests
  //////////////////////////////////////////////////////

  // Recovering a data-generating solution
  if (ROLsettings.sublist("General").get("Generate data", false))
  {
    // std::cout << "Generating data ... " << std::endl;
    ScalarT objfun = 0.0;
    if (params_->isParameter("datagen"))
    {
      vector<ScalarT> pval = {1.0};
      params_->setParam(pval, "datagen");
    }
    postproc_->response_type = "none";
    postproc_->compute_objective = false;
    solver_->forwardModel(objfun);
    // std::cout << "Storing data ... " << std::endl;

    for (size_t set = 0; set < postproc_->soln.size(); ++set)
    {
      vector<vector<ScalarT>> times = postproc_->soln[set]->extractAllTimes();
      vector<vector<Teuchos::RCP<LA_MultiVector>>> data = postproc_->soln[set]->extractAllData();
      for (size_t i = 0; i < times.size(); i++)
      {
        for (size_t j = 0; j < times[i].size(); j++)
        {
          postproc_->datagen_soln[set]->store(data[i][j], times[i][j], i);
        }
      }
    }

    // std::cout << "Finished storing data" << std::endl;
    if (params_->isParameter("datagen"))
    {
      vector<ScalarT> pval = {0.0};
      params_->setParam(pval, "datagen");
    }
    postproc_->response_type = "discrete";
    postproc_->compute_objective = true;
    // std::cout << "Finished generating data for inversion " << std::endl;
  }

  reportHessianPath(ROLsettings, params_->isParameter("src_gate"), verbosity_, comm_->getRank());

  // diagnostic flags
  const bool do_mag_check = ROLsettings.sublist("General").get<bool>("Do magnitude check", false);
  const bool do_gh_check = ROLsettings.sublist("General").get("Do grad+hessvec check", true);

  // Magnitude check: one forward solve, then restore x if we redirected the probe.
  if (do_mag_check)
  {
    Teuchos::RCP<ROL::Vector<ScalarT>> x_save = Teuchos::null;
    if (ROLsettings.sublist("General").isParameter("FD Check Random Seed")) {
      int seed = ROLsettings.sublist("General").get<int>("FD Check Random Seed", 1);
      ScalarT scale = ROLsettings.sublist("General").get<double>("FD Check Random Scale", 1.0);
      x_save = x->clone();
      x_save->set(*x);
      srand(seed);
      x->randomize(-scale, scale);
      if (comm_->getRank() == 0) {
        cout << "\n[MAGNITUDE-CHECK] probe at seeded random ctrl (seed=" << seed
             << ", scale=" << scale << ").\n";
      }
    }
    else if (comm_->getRank() == 0) {
      cout << "\n[MAGNITUDE-CHECK] probe at the deck's initial iterate.\n";
    }
    RealT tol = 1.0e-14;
    obj->value(*x, tol);
    postproc_->reportUnweightedMagnitudes();
    if (!Teuchos::is_null(x_save)) {
      x->set(*x_save);
    }
  }

  // Comparing a gradient/Hessian with finite difference approximation
  if (do_gh_check)
  {
    runOptCheckBlock(ROLsettings, x, obj, comm_->getRank());
  }

  // Teuchos::Time timer("Optimization Time", true);

  // Construct ROL problem.
  // Passing g keeps ROL from building it as x->dual().clone(), which applies the Riesz map and fills x's dual buffer.
  Teuchos::RCP<ROL::Vector<ScalarT>> g = dynamic_cast<const MrHyDE_OptVector &>(*x).dualClone();
  ROL::Ptr<ROL::Problem<RealT>> rolProblem = ROL::makePtr<ROL::Problem<RealT>>(obj, x, g);
  // rolProblem->check(true, *outStream);
  if (bound_vars)
  {
    rolProblem->addBoundConstraint(con);
  }

  // Construct ROL solver.
  ROL::Solver<ScalarT> rolSolver(rolProblem, ROLsettings);

  // Run algorithm.
  rolSolver.solve(*outStream);

  // ROL's last trial point may have been rejected: load the final iterate before writing or plotting it.
  MrHyDE_OptVector xfinal = Teuchos::dyn_cast<MrHyDE_OptVector >(*x);
  params_->updateParams(xfinal);

  // ScalarT optTime = timer.stop();

  bool want_report = postproc_plot
                     || postproc_->compute_error
                     || postproc_->compute_response
                     || postproc_->compute_integrated_quantities
                     || postproc_->compute_flux_response;
  if (want_report) {
    postproc_->resetErrors(); // report() otherwise dumps all ROL forwards
    postproc_->write_solution = postproc_plot;
    if (postproc_plot) {
      string outfile = "output_after_optimization.exo";
      postproc_->setNewExodusFile(outfile);
    }
    ScalarT objfun = 0.0;
    solver_->forwardModel(objfun);
    if (postproc_plot
        && ROLsettings.sublist("General").get("Disable source on final output", false))
    {
      vector<bool> newflags(1, false);
      solver_->physics->updateFlags(newflags);
      string outfile = "output_only_control.exo";
      postproc_->setNewExodusFile(outfile);
      solver_->forwardModel(objfun);
    }
    postproc_->report();
  }

  if (settings_->sublist("Analysis").get("save parameters to file",false) ) {
    string filebase = settings_->sublist("Analysis").get("parameters file","params");
    MrHyDE_OptVector xtmp = params_->getCurrentVector();
    this->writeOptVectorToFile(xtmp, filebase);
  }
}

// ========================================================================================
// ========================================================================================

void AnalysisManager::ROLStochSolve()
{

  typedef ScalarT RealT;

  Teuchos::TimeMonitor localtimer(*rol2timer);

  Teuchos::ParameterList ROLsettings;
  if (settings_->sublist("Analysis").isSublist("ROL"))
    ROLsettings = settings_->sublist("Analysis").sublist("ROL");
  else
    TEUCHOS_TEST_FOR_EXCEPTION(true, std::runtime_error, "Error: MrHyDE could not find the ROL sublist in the input file!  Abort!");

  // Turn off visualization while optimizing
  bool postproc_plot = postproc_->write_solution;
  postproc_->write_solution = false;

  // Output stream.
  ROL::Ptr<std::ostream> outStream;
  ROL::nullstream bhs; // outputs nothing
  if (comm_->getRank() == 0)
  {
    outStream = ROL::makePtrFromRef(std::cout);
  }
  else
  {
    outStream = ROL::makePtrFromRef(bhs);
  }

  MrHyDE_OptVector xtmp = params_->getCurrentVector();

  Teuchos::RCP<ROL::Vector<ScalarT>> x = xtmp.clone();
  x->set(xtmp);

  /*************************************************************************/
  /***************** BUILD SAMPLER *****************************************/
  /*************************************************************************/

  std::vector<ROL::Ptr<ROL::Distribution<RealT>>> dist;
  Teuchos::ParameterList parameters = settings_->sublist("Parameters");
  Teuchos::ParameterList::ConstIterator pl_itr = parameters.begin();
  while (pl_itr != parameters.end())
  {
    Teuchos::ParameterList newparam = parameters.sublist(pl_itr->first);
    if (newparam.get<string>("usage") == "stochastic")
    {
      if (newparam.get<string>("type") != "scalar")
      {
        std::cout << "Error: the current stochastic optimization implementation only permits scalar inactive parameters to be sampled" << std::endl;
      }
      ROL::Ptr<ROL::Distribution<RealT>> tmp = ROL::DistributionFactory<RealT>(newparam);
      dist.push_back(tmp);
    }
    pl_itr++;
  }
  ROL::Ptr<ROL::BatchManager<RealT>> bman = ROL::makePtr<ROL::MrHyDETeuchosBatchManager<RealT, int>>(comm_);
  int nsamp = ROLsettings.sublist("SOL").get("Number of Samples", 100);
  ROL::Ptr<ROL::SampleGenerator<RealT>> sampler;
  if (ROLsettings.sublist("SOL").get("Sample Set File", "error") == "error")
  {
    std::cout << "I was unable to read the sample set or weights, so a new sampler is being created" << std::endl;
    sampler = ROL::makePtr<ROL::MonteCarloGenerator<RealT>>(nsamp, dist, bman);
  }
  else
  {
    int dim = dist.size();
    std::string sample_pt_file = ROLsettings.sublist("SOL").get("Sample Set File", "error");
    std::string sample_wt_file = ROLsettings.sublist("SOL").get("Sample Weight File", "error");
    sampler = ROL::makePtr<ROL::Sample_Set_Reader<RealT>>(nsamp, dim, bman, sample_pt_file, sample_wt_file);
  }

  Teuchos::RCP<ROL::Stochastic_Objective_MILO<RealT>> obj = Teuchos::rcp(new ROL::Stochastic_Objective_MILO<RealT>(solver_, postproc_, params_, sampler));
  if (ROLsettings.sublist("General").get("Do grad check", true))
  {
    Teuchos::RCP<ROL::Vector<ScalarT>> dx = x->clone();
    dx->randomize();
    printSectionBanner(comm_->getRank(), "Gradient check");
    runFDGradientCheck(ROLsettings, x, comm_->getRank(),
                       "GRAD-CHECK", [&]() {
      return obj->checkGradient(*x, *dx, true, *outStream);
    });
  }

  std::string init_iter_file = ROLsettings.sublist("General").get("Initial Iterate File", "error");
  if (init_iter_file != "error")
  {
    // This functionality is currently only supported for parameters stored as std::vectors

    RealT val = 0.0;
    // read in data
    std::ifstream in(init_iter_file);
    MrHyDE_OptVector &xs = dynamic_cast<MrHyDE_OptVector &>(*x);

    if (xs.haveScalar())
    {
      std::vector<ROL::Ptr<ROL::StdVector<ScalarT>>> x_data = xs.getParameter();
      ROL::Ptr<std::vector<ScalarT>> x_std = x_data[0]->getVector();
      // read the elements in the file into a vector
      if (in)
      {
        for (int i = 0; i < x->dimension(); i++)
        {
          in >> val;
          (*x_std)[i] = val;
        }
      }
      else
      {
        std::cout << "Error loading the data from " << init_iter_file << std::endl;
      }
    }
    else if (xs.haveField())
    {
      std::vector<ROL::Ptr<ROL::TpetraMultiVector<ScalarT>>> x_data = xs.getField();
      ROL::Ptr<Tpetra::MultiVector<ScalarT,LO,GO,SolverNode> > x_tpetra = x_data[0]->getVector();
      if (in)
      {
        for (int i = 0; i < x->dimension(); i++)
        {
          in >> val;
          x_tpetra->replaceGlobalValue(i,0,val);
        }
      }
      else
      {
        std::cout << "Error loading the data from " << init_iter_file << std::endl;
      }
    }
  }

  if (ROLsettings.sublist("General").get("Write Iteration History", false) && (comm_->getRank() == 0))
  {
    string outname = ROLsettings.get("Output File Name", "ROL_out.txt");
    freopen(outname.c_str(), "w", stdout);
  }
  Kokkos::fence();

  int N = sampler->numMySamples();
  std::vector<RealT> sample_weights = std::vector<RealT>(N, 0.0);
  if (!ROLsettings.sublist("SOL").get("Use Primal Dual", false))
  {
    ROL::Ptr<ROL::StochasticProblem<RealT>> rolProblem = ROL::makePtr<ROL::StochasticProblem<RealT>>(obj, x);
    rolProblem->makeObjectiveStochastic(ROLsettings, sampler);
    rolProblem->finalize(false, false, *outStream);
    ROL::Solver<ScalarT> rolSolver(rolProblem, ROLsettings);
    rolSolver.solve(*outStream);
    for (int i = 0; i < N; i++)
    {
      sample_weights[i] = sampler->getMyWeight(i);
    }
  }
  else
  {
#if defined(MrHyDE_ENABLE_PDRISK)
    ROL::Ptr<ROL::Problem<RealT>> rolProblem = ROL::makePtr<ROL::Problem<RealT>>(obj, x);
    ROL::Ptr<ROL::PrimalDualRisk<RealT>> pd_risk = ROL::makePtr<ROL::PrimalDualRisk<RealT>>(rolProblem, sampler, ROLsettings);
    pd_risk->run(*outStream);

    sample_weights = pd_risk->getMultipliers();
#endif
  }

  if (ROLsettings.sublist("General").get("Write Iteration History", false) && (comm_->getRank() == 0))
  {
    fclose(stdout);
  }
  Kokkos::fence();

  if (ROLsettings.sublist("General").get("Write Final Parameters", false))
  {
    string outname2 = "final_params_.dat";
    std::ofstream respOUT2(outname2);
    respOUT2.precision(16);
    x->print(respOUT2);
    respOUT2.close();
  }

  if (ROLsettings.sublist("SOL").get("Write Samples", false))
  {
    string outname3 = "sample_set.dat";
    std::ofstream respOUT3(outname3);
    respOUT3.precision(16);
    for (int i = 0; i < sampler->numMySamples(); i++)
    {
      std::vector<ScalarT> pt_i = sampler->getMyPoint(i);
      for (int k = 0; k < pt_i.size(); k++)
      {
        respOUT3 << pt_i[k] << " ";
      }
      respOUT3 << std::endl;
    }
    respOUT3.close();

    string outname4 = "sample_weights.dat";
    std::ofstream respOUT4(outname4);
    respOUT4.precision(16);
    for (int i = 0; i < sampler->numMySamples(); i++)
    {
      respOUT4 << sample_weights[i] << " ";
      respOUT4 << std::endl;
    }
    respOUT4.close();
  }

  if (postproc_plot)
  {
    postproc_->write_solution = true;
    std::vector<ScalarT> obj_vals = std::vector<ScalarT>(sampler->numMySamples(), 0.0);
    for (int i = 0; i < sampler->numMySamples(); i++)
    {
      std::vector<ScalarT> pt_i = sampler->getMyPoint(i);
      params_->updateParams(pt_i, "stochastic");
      string outfile = "output_after_optimization_sample_" + std::to_string(i) + ".exo";
      postproc_->setNewExodusFile(outfile);
      ScalarT objfun = 0.0;
      solver_->forwardModel(objfun);
      obj_vals[i] = objfun;
    }
    string outname5 = "sample_obj_vals.dat";
    std::ofstream respOUT5(outname5);
    respOUT5.precision(16);
    for (int i = 0; i < sampler->numMySamples(); i++)
    {
      respOUT5 << obj_vals[i] << " ";
      respOUT5 << std::endl;
    }
    respOUT5.close();
  }
}

// ========================================================================================
// ========================================================================================

#if defined(MrHyDE_ENABLE_HDSA)
void AnalysisManager::HDSASolve()
{
  HDSA::Ptr<Driver_MrHyDE<ScalarT>> hdsa_driver = HDSA::makePtr<Driver_MrHyDE<ScalarT>>(comm_, settings_, solver_, postproc_, params_); 
  hdsa_driver->HDSA_Solve();
}
#endif

// ========================================================================================
// ========================================================================================

void AnalysisManager::DCISolve()
{

  // This needs to be performed by all processors
  vector<Teuchos::Array<ScalarT>> response_values = this->UQSolve();

  // Only one rank is necessary for the rest
  if (comm_->getRank() == 0)
  {
    // Evaluate model or a surrogate at these samples
    size_t Nresp = response_values.size();
    size_t resp_dim = response_values[0].size();

    View_Sc2 predvals("predicted data", Nresp, resp_dim);
    for (size_t i = 0; i < Nresp; ++i)
    { // TMW: this is me being lazy - not careful about CPU vs GPU
      for (size_t j = 0; j < resp_dim; ++j)
      {
        predvals(i, j) = response_values[i][j];
      }
    }

    // Create an empty UQ manager (just for the tools)
    UQManager UQ;

    // Get the DCI sublist
    Teuchos::ParameterList dcisettings_ = settings_->sublist("Analysis").sublist("DCI");

    // Need to evaluate the observed density at response samples using either an analytic density or a KDE built from data2
    string obs_type = dcisettings_.get<string>("observed type", "Gaussian"); // other options: uniform or data

    View_Sc1 obsdens("observed density values", Nresp);

    if (obs_type == "Gaussian")
    { // assumes 1D
      ScalarT obs_mean = dcisettings_.get<ScalarT>("observed mean", 0.0);
      ScalarT obs_var = dcisettings_.get<ScalarT>("observed variance", 1.0);
      for (size_t i = 0; i < obsdens.extent(0); ++i)
      {
        ScalarT diff = predvals(i, 0) - obs_mean;
        obsdens(i) = 1.0 / (std::sqrt(2.0 * PI) * std::sqrt(obs_var)) * std::exp(-1.0 * diff * diff / (2.0 * obs_var));
      }
    }
    else if (obs_type == "uniform")
    { // assumes 1D
      ScalarT obs_min = dcisettings_.get<ScalarT>("observed min", 0.0);
      ScalarT obs_max = dcisettings_.get<ScalarT>("observed max", 1.0);
      ScalarT scale = 1.0 / (obs_max - obs_min);
      for (size_t i = 0; i < obsdens.extent(0); ++i)
      {
        if (predvals(i, 0) > obs_min && predvals(i, 0) < obs_max)
        {
          obsdens(i) = scale;
        }
        else
        {
          obsdens(i) = 0.0;
        }
      }
    }
    else if (obs_type == "data")
    {
      // load in data - should be given by a matrix of size Ndata x resp_dim
      string obs_file = dcisettings_.get<string>("observed file", "observed.dat");
      Data obsdata = Data("observed data", obs_file);

      // Data class is designed for unstructured data sets, but this is structured, so we can simplify
      std::vector<Kokkos::View<ScalarT **, HostDevice>> datavec = obsdata.getData();
      Kokkos::View<ScalarT **, HostDevice> datavals = datavec[0];

      // build KDE and evaluate at the response data points (this is where we need it)
      View_Sc1 tmpdens = UQ.KDE(datavals, predvals);
      obsdens = tmpdens; // change pointer rather than copying data
    }

    // Evaluate the predicted density
    View_Sc1 preddens = UQ.KDE(predvals, predvals);

    // Compute the ratio of observed/predicted
    View_Sc1 ratio("DCI ratio", Nresp);

    for (size_type i = 0; i < ratio.extent(0); ++i)
    {
      ratio(i) = obsdens(i) / preddens(i);
    }

    // Diagnostics
    ScalarT meanr = 0.0, KLdivr = 0.0;
    ScalarT Nrespsc = static_cast<ScalarT>(Nresp);
    for (size_type i = 0; i < ratio.extent(0); ++i)
    {
      meanr += ratio(i) / Nrespsc;
      KLdivr += ratio(i) * std::log(ratio(i) + 1.0e-13) / Nrespsc;
    }

    cout << "DCI diagnostics:" << endl;
    cout << "    Mean of ratio: " << meanr << endl;
    cout << "    Information gained: " << KLdivr << endl;

    // Rejection sampling
    bool reject = dcisettings_.get<bool>("rejection sampling", true);
    int seed = dcisettings_.get<int>("rejection seed", 123);
    Kokkos::View<bool *, HostDevice> accept = UQ.rejectionSampling(ratio, seed);

    if (reject)
    {
      // Print the accepted samples to file
      string sname = "accepted_data.dat";
      std::ofstream ACCOUT(sname.c_str());
      ACCOUT.precision(12);
      vector<ScalarT> meanacc(resp_dim, 0.0), varacc(resp_dim, 0.0);
      int Naccept = 0;
      for (size_t r = 0; r < ratio.extent(0); r++)
      {
        if (accept(r))
        {
          for (size_t j = 0; j < resp_dim; ++j)
          {
            ACCOUT << predvals(r, j) << " ";
            meanacc[j] += predvals(r, j);
          }
          ACCOUT << endl;
          Naccept++;
        }
      }
      ACCOUT.close();

      // Print out the acceptance rate
      ScalarT accrate = static_cast<ScalarT>(Naccept) / static_cast<ScalarT>(Nresp) * 100.0;
      cout << "    Acceptance rate: " << accrate << "%" << endl;

      // Compute the mean and variance of the accepted samples
      // Useful to compare against observed if it is Gaussian

      for (size_t j = 0; j < resp_dim; ++j)
      {
        meanacc[j] *= 1.0 / static_cast<ScalarT>(Naccept);
      }
      for (size_t r = 0; r < ratio.extent(0); r++)
      {
        if (accept(r))
        {
          for (size_t j = 0; j < resp_dim; ++j)
          {
            ScalarT diff = predvals(r, j) - meanacc[j];
            varacc[j] += diff * diff / static_cast<ScalarT>(Naccept - 1);
          }
        }
      }

      // Print the mean and variance
      cout << "    Mean of accepted responses: ";
      for (size_t j = 0; j < resp_dim; ++j)
      {
        cout << meanacc[j] << "  ";
      }
      cout << endl;

      cout << "    Variance of accepted responses: ";
      for (size_t j = 0; j < resp_dim; ++j)
      {
        cout << varacc[j] << "  ";
      }
      cout << endl;
    }

    // Print the DCI data to file
    string sname = "DCI_output.dat";
    std::ofstream DCIOUT(sname.c_str());
    DCIOUT.precision(12);
    for (size_t r = 0; r < ratio.extent(0); r++)
    {
      for (size_t i = 0; i < resp_dim; ++i)
      {
        DCIOUT << predvals(r, i) << " ";
      }
      DCIOUT << preddens(r) << " " << obsdens(r);
      if (reject)
      {
        DCIOUT << "  " << accept(r);
      }
      DCIOUT << endl;
    }
    DCIOUT.close();
  }
}

// ========================================================================================
// ========================================================================================

void AnalysisManager::ScalableDCISolve()
{
  // This differs significantly from the sampling-based DCI solver
  // We first find the Bayesian MAP point, and then the DCI MUD point
  // This is meant for problems where the input parameters are a discretized field

  // Need to check and make sure the user defines everything properly

  // Find the Bayesian MAP point

  // If linear, find the MUD point and low-rank update of covariance

  // If nonlinear, apply partial linearization method
}

// ========================================================================================
// ========================================================================================

void AnalysisManager::ScalableBayesSolve()
{

  // This is meant for problems where the input parameters are a discretized field

  // Need to check and make sure the user defines everything properly

  // Solve for MAP point

  // Construct low-rank update to the covariance matrix

  // Develop some sort of diagnostic to assess validity of Laplace approximation of posterior
}

// ========================================================================================
// ========================================================================================

void AnalysisManager::restartSolve()
{

  Teuchos::ParameterList rstsettings_ = settings_->sublist("Analysis").sublist("Restart");
  string state_file = rstsettings_.get<string>("state file name", "none");
  string param_file = rstsettings_.get<string>("parameter file name", "none");
  string adjoint_file = rstsettings_.get<string>("adjoint file name", "none");
  string disc_param_file = rstsettings_.get<string>("discretized parameter file name", "none");
  string scalar_param_file = rstsettings_.get<string>("scalar parameter file name", "none");
  string mode = rstsettings_.get<string>("mode", "forward");
  string data_type = rstsettings_.get<string>("file type", "text");
  double start_time = rstsettings_.get<double>("start time", 0.0);

  solver_->initial_time = start_time;
  solver_->current_time = start_time;

  ///////////////////////////////////////////////////////////
  // Recover the state
  ///////////////////////////////////////////////////////////

  vector<vector_RCP> forward_solution, adjoint_solution;
  vector_RCP disc_params_;
  vector<ScalarT> scalar_params_;
  if (state_file != "none")
  {
    forward_solution = solver_->getRestartSolution();
    this->recoverSolution(forward_solution[0], data_type, param_file, state_file);
  }

  if (adjoint_file != "none")
  {
    adjoint_solution = solver_->getRestartAdjointSolution();
    this->recoverSolution(adjoint_solution[0], data_type, param_file, adjoint_file);
  }

  if (disc_param_file != "none")
  {
    disc_params_ = params_->getDiscretizedParams();
    this->recoverSolution(disc_params_, data_type, param_file, disc_param_file);
    params_->updateParams(disc_params_);
  }
  if (scalar_param_file != "none")
  {
  }

  solver_->use_restart = true;

  ///////////////////////////////////////////////////////////
  // Run the requested mode
  ///////////////////////////////////////////////////////////

  if (mode == "forward")
  {
  }
  else if (mode == "ROL")
  {
  }
  else if (mode == "ROL2")
  {
  }
  else
  { // don't solver_ anything, but produce visualization
    std::cout << "Unknown restart mode: " << mode << std::endl;
  }
}

// ========================================================================================
// Throws, on every rank, the message of the lowest rank that failed; returns when no rank failed.
// ========================================================================================

static void throwFirstError(const Teuchos::Comm<int> & comm, const string & mine) {
  const int size = comm.getSize();
  int rank = mine.empty() ? size : comm.getRank();
  int first = size;
  Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, 1, &rank, &first);
  if (first == size) {
    return;
  }
  int len = comm.getRank() == first ? static_cast<int>(mine.size()) : 0;
  Teuchos::broadcast(comm, first, 1, &len);
  string text = comm.getRank() == first ? mine : string(len, ' ');
  Teuchos::broadcast(comm, first, len, &text[0]);
  TEUCHOS_TEST_FOR_EXCEPTION(true, std::runtime_error, text);
}

// ========================================================================================
// Steps held by the text files <prefix><t><ext>: fewer than num_steps only when files 0 to n-1 exist and no later one.
// ========================================================================================

static size_t textParameterSteps(const Teuchos::Comm<int> & comm, const string & prefix, const string & ext,
                                 const size_t num_steps) {
  long long count = static_cast<long long>(num_steps);
  if (comm.getRank() == 0 && num_steps > 1) {
    struct stat st;
    auto exists = [&](const size_t t) { return ::stat((prefix + std::to_string(t) + ext).c_str(), &st) == 0; };
    if (!exists(num_steps-1)) {
      size_t n = 0;
      while (exists(n)) {
        ++n;
      }
      size_t t = n + 1;
      while (t < num_steps && !exists(t)) {
        ++t;
      }
      if (n > 0 && t == num_steps) {
        count = static_cast<long long>(n);
      }
    }
  }
  Teuchos::broadcast(comm, 0, 1, &count);
  return static_cast<size_t>(count);
}

// ========================================================================================
// Rank 0, verbosity 5: how a file's control steps were spread over the run's time steps.
// ========================================================================================

static void reportParameterSteps(const Teuchos::Comm<int> & comm, const int verbosity, const string & name,
                                 const size_t file_steps, const size_t num_steps) {
  if (comm.getRank() == 0 && verbosity >= 5) {
    if (num_steps % file_steps == 0) {
      cout << name << ": " << file_steps << " control steps, each held over " << num_steps/file_steps
           << " time steps" << endl;
    }
    else {
      cout << name << ": " << file_steps << " control steps averaged onto " << num_steps << " time steps" << endl;
    }
  }
}

// ========================================================================================
// A file with fewer time steps than the run is spread over the run's steps by parameterStepWeights.
// ========================================================================================

MrHyDE_OptVector AnalysisManager::recoverParametersFromFile() {

  MrHyDE_OptVector currparams = params_->getCurrentVector();
  string paramfilebase = settings_->sublist("Analysis").get<string>("parameter recovery file", "params");
  // Assumes the parameters are actually stored in files names params.scalar.0.dat or params.field.0.mm where the number represents the time step for dynamic parameters
  
  // First, scalar parameters
  vector<Teuchos::RCP<vector<ScalarT> > > scalar_params;
  
  // Does the current vector have scalars?
  bool have_scalar = currparams.haveScalar();
  
  // Are they dynamic?
  bool have_dyn_scalar = currparams.haveDynamicScalar();
  
  // Read in from file if present
  if (have_scalar) {
    if (have_dyn_scalar) {
      std::vector<ROL::Ptr<ROL::StdVector<ScalarT> > > currscalar = currparams.getParameter();
      size_t numparams = currscalar.size();
      auto readStep = [&](const size_t t) {
        std::stringstream ss;
        ss << paramfilebase << ".scalar." << t << ".dat";
        
        std::ifstream fin(ss.str());
        if (!fin.good()) {
          TEUCHOS_TEST_FOR_EXCEPTION(!fin.good(),std::runtime_error,"Error: could not find the data file: " + ss.str());
        }
        
        Teuchos::RCP<std::vector<ScalarT> > values = Teuchos::rcp(new std::vector<ScalarT>());
        ScalarT number;
        while (fin >> number) {
          values->push_back(number);
        }
        fin.close();
        return values;
      };
      const size_t file_steps = textParameterSteps(*comm_, paramfilebase + ".scalar.", ".dat", numparams);
      if (file_steps == numparams) {
        for (size_t t=0; t<numparams; ++t) {
          scalar_params.push_back(readStep(t));
        }
      }
      else {
        reportParameterSteps(*comm_, verbosity_, paramfilebase + ".scalar", file_steps, numparams);
        const auto weights = parameterStepWeights(file_steps, numparams);
        std::map<size_t, std::vector<ScalarT> > held;
        for (size_t t=0; t<numparams; ++t) {
          for (const auto & w : weights[t]) {
            if (held.count(w.first) == 0) {
              held[w.first] = *readStep(w.first);
            }
          }
          held.erase(held.begin(), held.lower_bound(weights[t][0].first));
          Teuchos::RCP<std::vector<ScalarT> > values = Teuchos::rcp(new std::vector<ScalarT>());
          combineParameterSteps(weights[t], held, *values);
          scalar_params.push_back(values);
        }
      }
    }
    else {
      std::stringstream ss;
      ss << paramfilebase << ".scalar.0.dat";
      
      std::ifstream fin(ss.str());
      if (!fin.good()) {
        TEUCHOS_TEST_FOR_EXCEPTION(!fin.good(),std::runtime_error,"Error: could not find the data file: " + ss.str());
      }
      
      Teuchos::RCP<std::vector<ScalarT> > values = Teuchos::rcp(new std::vector<ScalarT>());
      ScalarT number;
      while (fin >> number) {
        values->push_back(number);
      }
      scalar_params.push_back(values);
      fin.close();
    }
  }
 
  
  // Next, field parameters
  std::vector<vector_RCP> field_params;
  
  // Does the current vector have fields?
  bool have_field = currparams.haveField();
  
  // Are they dynamic?
  bool have_dyn_field = currparams.haveDynamicField();
  
  const bool binary = have_field && binaryParameterFiles(settings_->sublist("Analysis"), "parameter recovery format");
  if (binary) {
    field_params = this->readParametersBinary(currparams, paramfilebase);
  }

  // Read in from file if present
  if (have_field && !binary) {
    if (have_dyn_field) {
      std::vector<ROL::Ptr<ROL::TpetraMultiVector<ScalarT> > > currfield = currparams.getField();
      size_t numparams = currfield.size();
      auto readStep = [&](const size_t t) {
        std::stringstream ss;
        ss << paramfilebase << ".field." << t << ".mm";
        return solver_->linalg->readParameterVectorFromFile(ss.str());
      };
      const size_t file_steps = textParameterSteps(*comm_, paramfilebase + ".field.", ".mm", numparams);
      if (file_steps == numparams) {
        for (size_t t=0; t<numparams; ++t) {
          field_params.push_back(params_->toControl(readStep(t)));
        }
      }
      else {
        reportParameterSteps(*comm_, verbosity_, paramfilebase + ".field", file_steps, numparams);
        const auto weights = parameterStepWeights(file_steps, numparams);
        std::map<size_t, vector_RCP> held;
        for (size_t t=0; t<numparams; ++t) {
          for (const auto & w : weights[t]) {
            if (held.count(w.first) == 0) {
              held[w.first] = readStep(w.first);
            }
          }
          held.erase(held.begin(), held.lower_bound(weights[t][0].first));
          // update with beta = 0 assigns, so a weight of 1 copies the file step exactly.
          vector_RCP step = Teuchos::rcp(new LA_MultiVector(params_->param_owned_map, 1));
          for (size_t k=0; k<weights[t].size(); ++k) {
            step->update(weights[t][k].second, *held[weights[t][k].first], k == 0 ? 0.0 : 1.0);
          }
          field_params.push_back(params_->toControl(step));
        }
      }
    }
    else {
      std::stringstream ss;
      ss << paramfilebase << ".field.0.mm";
      
      field_params.push_back(params_->toControl(solver_->linalg->readParameterVectorFromFile(ss.str())));
    }
  }
  
  MrHyDE_OptVector newparams(field_params, scalar_params, 1.0, params_->diagParamMass, params_->paramRiesz, comm_->getRank());
  return newparams;
  
}

// ========================================================================================
// ========================================================================================

void AnalysisManager::writeOptVectorToFile(MrHyDE_OptVector & vec, const string & filebase, const bool control) {
  // First, scalar parameters
  
  // Does the current vector have scalars?
  bool have_scalar = vec.haveScalar();
  
  // Are they dynamic?
  bool have_dyn_scalar = vec.haveDynamicScalar();
  
  // Scalar parameters are on every processor, so only rank=0 needs to write
  if (have_scalar && comm_->getRank() == 0) {
    std::vector<ROL::Ptr<ROL::StdVector<ScalarT> > > currscalar = vec.getParameter();
    if (have_dyn_scalar) {
      size_t numparams = currscalar.size();
      for (size_t t=0; t<numparams; ++t) {
        std::stringstream ss;
        ss << filebase << ".scalar." << t << ".dat";
        
        std::ofstream fout(ss.str());
        if (!fout.is_open()) {
          TEUCHOS_TEST_FOR_EXCEPTION(!fout.is_open(),std::runtime_error,"Error: could not open the data file: " + ss.str());
        }
        fout.precision(12);
        auto currvec = *(currscalar[t]->getVector());
        for (size_t i=0; i<currvec.size(); ++i) {
          fout << currvec[i] << endl;
        }
        fout.close();
      }
    }
    else {
      std::stringstream ss;
      ss << filebase << ".scalar.0.dat";
      
      std::ofstream fout(ss.str());
      if (!fout.is_open()) {
        TEUCHOS_TEST_FOR_EXCEPTION(!fout.is_open(),std::runtime_error,"Error: could not open the data file: " + ss.str());
      }
      fout.precision(12);
      auto currvec = *(currscalar[0]->getVector());
      for (size_t i=0; i<currvec.size(); ++i) {
        fout << currvec[i] << endl;
      }
      fout.close();
    }
  }
  
  // Does the current vector have fields?
  bool have_field = vec.haveField();
  
  // Are they dynamic?
  bool have_dyn_field = vec.haveDynamicField();
  
  if (have_field && binaryParameterFiles(settings_->sublist("Analysis"), "parameter storage format")) {
    this->writeParametersBinary(vec, filebase);
    return;
  }

  // Files hold every parameter row.
  auto writeControlToFile = [&](ROL::Ptr<ROL::TpetraMultiVector<ScalarT> > slab, string & name) {
    if (params_->control_map.is_null()) { solver_->linalg->writeROLVectorToFile(slab, name); return; }
    vector_RCP full = solver_->linalg->getNewParamVector();
    params_->fromControl(*slab->getVector(), *full, control);
    solver_->linalg->writeVectorToFile(full, name);
  };

  // Write to file - each processors only stores a piece of the field
  if (have_field) {
    std::vector<ROL::Ptr<ROL::TpetraMultiVector<ScalarT> > > currfield = vec.getField();
    if (have_dyn_field) {
      size_t numfields = currfield.size();
      for (size_t t=0; t<numfields; ++t) {
        std::stringstream ss;
        ss << filebase << ".field." << t << ".mm";
        string filename = ss.str();
        writeControlToFile(currfield[t], filename);
      }
    }
    else {
      std::stringstream ss;
      ss << filebase << ".field.0.mm";
      string filename = ss.str();
      writeControlToFile(currfield[0], filename);
      
    }
  }
  
}

// ========================================================================================
// Each rank removes its own file from dir, then rank 0 removes dir; a missing dir is not an error.
// ========================================================================================

static void removeParameterDirectory(const Teuchos::Comm<int> & comm, const string & dir) {
  const string mine = dir + "/r" + std::to_string(comm.getRank()) + ".bin";
  string msg;
  if (std::remove(mine.c_str()) != 0 && errno != ENOENT) {
    msg = "Error: could not remove '" + mine + "': " + std::strerror(errno);
  }
  throwFirstError(comm, msg);
  // Files left by a writer with more ranks have no owner here; rank 0 removes them one by one.
  if (comm.getRank() == 0 && ::rmdir(dir.c_str()) != 0 && errno != ENOENT) {
    if (DIR * d = ::opendir(dir.c_str())) {
      while (const struct dirent * e = ::readdir(d)) {
        const string entry = e->d_name;
        if (entry != "." && entry != "..") {
          std::remove((dir + "/" + entry).c_str());
        }
      }
      ::closedir(d);
    }
    if (::rmdir(dir.c_str()) != 0) {
      msg = "Error: could not remove the directory '" + dir + "': " + std::strerror(errno);
    }
  }
  throwFirstError(comm, msg);
}

// ========================================================================================
// Each rank writes the rows its slabs own, with their global ids; nothing moves between ranks.
// ========================================================================================

void AnalysisManager::writeParametersBinary(MrHyDE_OptVector & vec, const string & filebase) {
  Teuchos::TimeMonitor localtimer(*solver_->linalg->writefiletimer);
  const Teuchos::Comm<int> & comm = *comm_;
  // Written into a fresh directory that rank 0 renames into place: one rename instead of one per rank, which the file
  // system serializes on the shared directory. No half-written set has the real name; the set it replaces stays as .old.
  const string dir = filebase + ".field";
  const string tmp = dir + ".tmp";
  const string old = dir + ".old";
  const string name = tmp + "/r" + std::to_string(comm.getRank()) + ".bin";
  std::vector<ROL::Ptr<ROL::TpetraMultiVector<ScalarT> > > slabs = vec.getField();

  long long rank0[2] = {0, 0};
  if (comm.getRank() == 0) {
    struct stat st;
    rank0[0] = static_cast<long long>(newParameterDumpId());
    rank0[1] = ::stat(dir.c_str(), &st) == 0 ? 1 : 0;
  }
  Teuchos::broadcast(comm, 0, 2, rank0);
  const long long dump_id = rank0[0];
  const bool have_dir = rank0[1] != 0;

  // A .tmp left by an interrupted write goes first.
  removeParameterDirectory(comm, tmp);
  string msg;
  if (comm.getRank() == 0 && ::mkdir(tmp.c_str(), 0777) != 0) {
    msg = "Error: could not create the directory '" + tmp + "': " + std::strerror(errno);
  }
  throwFirstError(comm, msg);

  try {
    const Teuchos::ArrayView<const GO> gids = slabs[0]->getVector()->getMap()->getLocalElementList();
    const std::vector<int64_t> ids(gids.begin(), gids.end());
    ParameterFileHeader header;
    header.num_ranks = static_cast<uint64_t>(comm.getSize());
    header.rank = static_cast<uint64_t>(comm.getRank());
    header.global_rows = static_cast<uint64_t>(params_->param_owned_map->getGlobalNumElements());
    header.local_rows = ids.size();
    header.num_steps = slabs.size();
    header.layout_check = params_->layout_check;
    header.dump_id = static_cast<uint64_t>(dump_id);
    ParameterFileWriter file(name, header, ids);
    std::vector<double> values(ids.size());
    for (size_t t=0; t<slabs.size(); ++t) {
      Teuchos::ArrayRCP<const ScalarT> data = slabs[t]->getVector()->getData(0);
      if (static_cast<size_t>(data.size()) != values.size()) {
        throw std::runtime_error("time step " + std::to_string(t) + " has " + std::to_string(data.size())
                                 + " rows on this rank, time step 0 has " + std::to_string(values.size()));
      }
      std::copy(data.begin(), data.end(), values.begin());
      file.writeStep(t, values.data());
    }
    file.close();
  }
  catch (const std::exception & e) {
    msg = "Error: could not write the parameter file '" + name + "': " + e.what();
  }
  throwFirstError(comm, msg);
  if (have_dir) {
    removeParameterDirectory(comm, old);
  }
  if (comm.getRank() == 0) {
    if (have_dir && std::rename(dir.c_str(), old.c_str()) != 0) {
      msg = "Error: could not rename '" + dir + "' to '" + old + "': " + std::strerror(errno);
    }
    else if (std::rename(tmp.c_str(), dir.c_str()) != 0) {
      msg = "Error: could not rename '" + tmp + "' to '" + dir + "': " + std::strerror(errno);
    }
  }
  throwFirstError(comm, msg);
}

// ========================================================================================
// Rows the file does not hold keep the current slab's values, the initial field.
// ========================================================================================

vector<AnalysisManager::vector_RCP> AnalysisManager::readParametersBinary(MrHyDE_OptVector & current,
                                                                         const string & filebase) {
  Teuchos::TimeMonitor localtimer(*solver_->linalg->readfiletimer);
  const Teuchos::Comm<int> & comm = *comm_;
  int use_old = 0;
  if (comm.getRank() == 0) {
    struct stat st;
    use_old = ::stat((filebase + ".field").c_str(), &st) != 0 && ::stat((filebase + ".field.old").c_str(), &st) == 0;
  }
  Teuchos::broadcast(comm, 0, 1, &use_old);
  if (comm.getRank() == 0 && use_old && verbosity_ >= 5) {
    cout << filebase << ".field not found; reading " << filebase << ".field.old, the control written before it" << endl;
  }
  const string dir = filebase + (use_old ? ".field.old" : ".field");
  const string name = dir + "/r" + std::to_string(comm.getRank()) + ".bin";
  std::vector<ROL::Ptr<ROL::TpetraMultiVector<ScalarT> > > slabs = current.getField();
  const uint64_t num_steps = current.haveDynamicField() ? slabs.size() : 1;
  const uint64_t global_rows = static_cast<uint64_t>(params_->param_owned_map->getGlobalNumElements());

  std::unique_ptr<ParameterFileReader> file;
  string msg;
  try {
    file.reset(new ParameterFileReader(name));
  }
  catch (const std::exception & e) {
    msg = "Error: could not read the parameter file '" + name + "': " + e.what();
  }
  // Checked before the first reduction, so rank 0's header message wins over a file missing on a higher rank.
  if (file) {
    const ParameterFileHeader & head = file->header();
    if (head.num_ranks != static_cast<uint64_t>(comm.getSize())) {
      msg = "Error: parameter file '" + name + "' was written on " + std::to_string(head.num_ranks)
            + " ranks; this run has " + std::to_string(comm.getSize())
            + ". Binary parameter files must be read on the writer's rank count and mesh decomposition.";
    }
    else if (head.global_rows != global_rows || head.num_steps == 0 || head.num_steps > num_steps) {
      msg = "Error: parameter file '" + name + "' was written for " + std::to_string(head.global_rows)
            + " parameter rows and " + std::to_string(head.num_steps) + " time steps; this run has "
            + std::to_string(global_rows) + " rows and " + std::to_string(num_steps) + " time steps.";
    }
    else if (head.layout_check != params_->layout_check) {
      msg = "Error: parameter file '" + name + "' was written with a different mesh decomposition.";
    }
  }
  throwFirstError(comm, msg);
  const ParameterFileHeader & head = file->header();

  long long id = static_cast<long long>(head.dump_id), lowest = 0, highest = 0;
  Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, 1, &id, &lowest);
  Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &id, &highest);
  TEUCHOS_TEST_FOR_EXCEPTION(lowest != highest, std::runtime_error,
                             "Error: the files '" + dir + "/r*.bin' come from different runs.");

  std::vector<int64_t> ids;
  try {
    ids = file->ids();
  }
  catch (const std::exception & e) {
    msg = "Error: could not read the parameter file '" + name + "': " + e.what();
  }
  throwFirstError(comm, msg);

  // The ids are the writer's rows, whatever their partition; one export puts them on this run's parameter map.
  const Tpetra::global_size_t INVALID = Teuchos::OrdinalTraits<Tpetra::global_size_t>::invalid();
  const Teuchos::Array<GO> gids(ids.begin(), ids.end());
  const Teuchos::RCP<const LA_Map> file_map = Teuchos::rcp(new LA_Map(INVALID, gids(), 0,
                                                                      params_->param_owned_map->getComm()));
  const Tpetra::Export<LO,GO,SolverNode> to_full(file_map, params_->param_owned_map);
  // Damaged ids would otherwise drop or merge rows without a message.
  int missing = to_full.isLocallyComplete() ? 0 : 1, any_missing = 0;
  Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &missing, &any_missing);
  TEUCHOS_TEST_FOR_EXCEPTION(any_missing != 0 || !file_map->isOneToOne(), std::runtime_error,
                             "Error: the files '" + dir + "/r*.bin' hold row ids that do not match this run's parameter map.");

  if (head.num_steps < num_steps) {
    reportParameterSteps(comm, verbosity_, dir, head.num_steps, num_steps);
  }
  const auto weights = parameterStepWeights(head.num_steps, num_steps);
  std::map<size_t, std::vector<double> > held;
  vector<vector_RCP> field;
  std::vector<double> values(ids.size());
  for (size_t t=0; t<num_steps; ++t) {
    for (const auto & w : weights[t]) {
      if (held.count(w.first) == 0) {
        held[w.first].resize(ids.size());
        try {
          file->readStep(w.first, held[w.first].data());
        }
        catch (const std::exception & e) {
          msg = "Error: could not read the parameter file '" + name + "': " + e.what();
        }
        throwFirstError(comm, msg);
      }
    }
    held.erase(held.begin(), held.lower_bound(weights[t][0].first));
    combineParameterSteps(weights[t], held, values);

    LA_MultiVector from_file(file_map, 1, false);
    {
      Teuchos::ArrayRCP<ScalarT> data = from_file.getDataNonConst(0);
      std::copy(values.begin(), values.end(), data.begin());
    }
    vector_RCP full = Teuchos::rcp(new LA_MultiVector(params_->param_owned_map, 1));
    params_->fromControl(*slabs[t]->getVector(), *full, true);
    full->doExport(from_file, to_full, Tpetra::REPLACE);
    field.push_back(params_->toControl(full));
  }
  return field;
}
