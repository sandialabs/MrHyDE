/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for 
 large-scale multiphysics and multiscale systems.
 
 Questions? Contact Tim Wildey (tmwilde@sandia.gov)
************************************************************************/

// ========================================================================================
// ========================================================================================

namespace {
// A sublist naming both bases is asking for D0, whatever preconditioner uses it.
inline bool declaresAuxiliaryBases(const Teuchos::ParameterList & p) {
  return p.name() != "empty" && p.isParameter("hgrad basis name")
                             && p.isParameter("hcurl basis name");
}

inline bool anyBlockSettingsRequestsAuxiliary(const Teuchos::ParameterList & solverList) {
  for (Teuchos::ParameterList::ConstIterator it = solverList.begin(); it != solverList.end(); ++it) {
    const std::string key = solverList.name(it);
    if (key.compare(0, 6, "Block ") != 0) continue;
    if (!solverList.isSublist(key)) continue;
    const Teuchos::ParameterList & sub = solverList.sublist(key);
    if (sub.isParameter("use mass matrix") && sub.get<bool>("use mass matrix")) return true;
    if (sub.isParameter("hgrad basis name") && sub.isParameter("hcurl basis name")) return true;
  }
  return false;
}

// Build edge coordinates for MueLu distance-laplacian aggregation.
template<class ScalarT, class LO, class GO, class Node, class CoordMV>
Teuchos::RCP<CoordMV>
buildEdgeAveragedNodeCoords(const Teuchos::RCP<Tpetra::CrsMatrix<ScalarT,LO,GO,Node> > & D0_matrix,
                        const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > & edge_block_map,
                        const CoordMV & nodal_coords,
                        const int dimension) {
  using CoordScalar = typename CoordMV::scalar_type;
  using CrsMatrix = Tpetra::CrsMatrix<ScalarT,LO,GO,Node>;
  CoordMV col_coords(D0_matrix->getColMap(), dimension);
  col_coords.doImport(nodal_coords, Tpetra::Import<LO,GO,Node>(nodal_coords.getMap(), D0_matrix->getColMap()),
                      Tpetra::INSERT);
  auto cv = col_coords.getLocalViewHost(Tpetra::Access::ReadOnly);
  Teuchos::RCP<CoordMV> edge_coords = Teuchos::rcp(new CoordMV(edge_block_map, dimension));
  auto view = edge_coords->getLocalViewHost(Tpetra::Access::OverwriteAll);
  typedef typename CrsMatrix::nonconst_local_inds_host_view_type host_inds_t;
  typedef typename CrsMatrix::nonconst_values_host_view_type    host_vals_t;
  const LO n_rows = static_cast<LO>(edge_block_map->getLocalNumElements());
  for (LO lid = 0; lid < n_rows; ++lid) {
    size_t nent = D0_matrix->getNumEntriesInLocalRow(lid);
    if (nent == 0) continue;
    host_inds_t col_lids("d0_edge_col_lids", nent);
    host_vals_t row_vals("d0_edge_row_vals", nent);
    D0_matrix->getLocalRowCopy(lid, col_lids, row_vals, nent);
    std::vector<double> acc(dimension, 0.0);
    for (size_t j = 0; j < nent; ++j) {
      for (int d = 0; d < dimension; ++d) acc[d] += cv(col_lids(j), d);
    }
    const double inv = 1.0 / static_cast<double>(nent);
    for (int d = 0; d < dimension; ++d) {
      view(lid, d) = static_cast<CoordScalar>(acc[d] * inv);
    }
  }
  return edge_coords;
}

// Periodic images of a node differ by a period; keep the one with the smallest coordinate sum.
template<class GO>
void keepLowestImage(std::map<GO, std::vector<double> > & lowest, const GO gid,
                     const std::vector<double> & coord) {
  auto ins = lowest.emplace(gid, coord);
  if (!ins.second && std::accumulate(coord.begin(), coord.end(), 0.0) <
                     std::accumulate(ins.first->second.begin(), ins.first->second.end(), 0.0)) {
    ins.first->second = coord;
  }
}

// Owned coordinates from each node's lowest-sum image over every rank's elements, so all ranks agree.
template<class LO, class GO, class Node, class CoordMV>
void fillFromLowestImage(const std::map<GO, std::vector<double> > & lowest, CoordMV & coords) {
  using Map = Tpetra::Map<LO,GO,Node>;
  using KeyMV = Tpetra::MultiVector<double,LO,GO,Node>;
  const Teuchos::RCP<const Map> owned = coords.getMap();
  const Teuchos::RCP<const Teuchos::Comm<int> > comm = owned->getComm();
  std::vector<GO> gids;
  std::vector<double> sums;
  double localMax = std::numeric_limits<double>::lowest(), globalMax = localMax;
  for (const auto & kv : lowest) {
    gids.push_back(kv.first);
    sums.push_back(std::accumulate(kv.second.begin(), kv.second.end(), 0.0));
    localMax = std::max(localMax, sums.back());
  }
  Teuchos::reduceAll<int, double>(*comm, Teuchos::REDUCE_MAX, 1, &localMax, &globalMax);
  const Teuchos::RCP<const Map> touched = Teuchos::rcp(new Map(
    Teuchos::OrdinalTraits<Tpetra::global_size_t>::invalid(), gids, 0, comm));
  // ABSMAX keeps the largest key, so the smallest sum goes out as the largest positive key.
  KeyMV key(touched, 1), best(owned, 1), winner(touched, 1);
  {
    auto k = key.getLocalViewHost(Tpetra::Access::OverwriteAll);
    for (size_t i = 0; i < gids.size(); ++i) k(i, 0) = globalMax - sums[i] + 1.0;
  }
  Tpetra::Export<LO,GO,Node> toOwned(touched, owned);
  best.doExport(key, toOwned, Tpetra::ABSMAX);
  winner.doImport(best, toOwned, Tpetra::INSERT);
  std::vector<GO> canon;
  {
    auto k = key.getLocalViewHost(Tpetra::Access::ReadOnly);
    auto w = winner.getLocalViewHost(Tpetra::Access::ReadOnly);
    for (size_t i = 0; i < gids.size(); ++i) {
      if (k(i, 0) == w(i, 0)) canon.push_back(gids[i]);
    }
  }
  const Teuchos::RCP<const Map> canonMap = Teuchos::rcp(new Map(
    Teuchos::OrdinalTraits<Tpetra::global_size_t>::invalid(), canon, 0, comm));
  CoordMV src(canonMap, coords.getNumVectors());
  {
    auto s = src.getLocalViewHost(Tpetra::Access::OverwriteAll);
    for (size_t i = 0; i < canon.size(); ++i) {
      const std::vector<double> & c = lowest.at(canon[i]);
      for (size_t d = 0; d < c.size(); ++d) s(i, d) = c[d];
    }
  }
  coords.doExport(src, Tpetra::Export<LO,GO,Node>(canonMap, owned), Tpetra::REPLACE);
}
} // namespace

template<class Node>
void SolverManager<Node>::completeSetup() {

  debugger->print("**** Starting SolverManager::completeSetup()");
  
  /////////////////////////////////////////////////////////////////////////////
  // Create linear algebra interface
  /////////////////////////////////////////////////////////////////////////////
  
  linalg = Teuchos::rcp( new LinearAlgebraInterface<Node>(Comm, settings, disc, params) );
  
  if (store_vectors) {
    for (size_t set=0; set<setnames.size(); ++set) {
      res.push_back(linalg->getNewVector(set));
      res_over.push_back(linalg->getNewOverlappedVector(set));
      du_over.push_back(linalg->getNewOverlappedVector(set));
      du.push_back(linalg->getNewVector(set));
    }
  }

  this->setupFixedDOFs(settings);

  //---------------------------------------------------
  // Mass matrix (lumped and maybe full) for explicit
  //---------------------------------------------------
  
  if (fully_explicit) {
    this->setupExplicitMass();
    this->setupExplicitMassConstraints();
    this->setupExplicitSplit();
  }
  
  if (print_mass) {
    if (!fully_explicit) {
      this->setupExplicitMass();
    }
    
    string mass_filename = settings->sublist("Solver").get<string>("mass file name", "mass.mm");
    linalg->writeMatrixToFile(explicitMass[0], mass_filename);
    
    string lumped_mass_filename = settings->sublist("Solver").get<string>("lumped mass file name", "lumped_mass.mm");
    linalg->writeVectorToFile(diagMass[0], lumped_mass_filename);
    
    explicitMass.clear();
    diagMass.clear();
  }
  
  if (use_param_mass && params->num_discretized_params > 0) {
    this->setupDiscretizedParamMass();
  }

  auto needs_block_auxiliary = [this](const Teuchos::RCP<LinearSolverContext<Node> > & cntxt) -> bool {
    if (cntxt.is_null()) return false;
    const bool use_block_tri = (cntxt->prec_type == "block triangular");
    const bool use_block_diag = (cntxt->prec_type == "block diagonal");
    bool use_refmaxwell = false, use_refmaxwell_schur = false;
    for (size_t r = 0; r < cntxt->numSplits(); ++r) {
      const std::string t = block_prec::toUpperAsciiCopy(cntxt->splitPrecType(r));
      const bool aux = (t == "REFMAXWELL" || t == "MAXWELL1");
      if (r == 0) use_refmaxwell = use_refmaxwell || aux;
      else use_refmaxwell_schur = use_refmaxwell_schur || aux;
    }
    const bool needs_refmaxwell_auxiliary =
      (use_block_tri && (use_refmaxwell || use_refmaxwell_schur)) ||
      (use_block_diag && use_refmaxwell);
    if (needs_refmaxwell_auxiliary) return true;
    // The 'mass' Schur variant reads cntxt->block.mass_matrices, which only this setup fills.
    if (use_block_tri &&
        block_prec::parseSchurVariant(cntxt->schur.approximation_type) ==
          block_prec::SchurVariant::Mass) {
      return true;
    }
    // 'exact-curl' reads cntxt->block.curl, which only this setup builds.
    if (use_block_tri &&
        block_prec::parseSchurVariant(cntxt->schur.approximation_type) ==
          block_prec::SchurVariant::ExactCurl) {
      return true;
    }
    if (use_block_tri || use_block_diag) {
      for (size_t r = 0; r < cntxt->numSplits(); ++r) {
        if (declaresAuxiliaryBases(cntxt->splitSettings(r))) return true;
        // 'use mass matrix' sits a level below the container, out of reach of the
        // "Block " prefix scan below.
        const Teuchos::ParameterList & split = cntxt->splitSettings(r);
        if (split.isParameter("use mass matrix") && split.get<bool>("use mass matrix")) return true;
      }
    }
    // Block-diagonal mass swaps and coordinate aggregation also need auxiliary data.
    if (use_block_diag && settings != Teuchos::null) {
      return anyBlockSettingsRequestsAuxiliary(settings->sublist("Solver"));
    }
    return false;
  };

  // Share RefMaxwell auxiliary data across contexts for this set.
  for (size_t set = 0; set < setnames.size(); ++set) {
    Teuchos::RCP<LinearSolverContext<Node> > source_context = Teuchos::null;
    if (set < linalg->context.size() && needs_block_auxiliary(linalg->context[set])) {
      source_context = linalg->context[set];
    }
    else if (set < linalg->context_L2.size() && needs_block_auxiliary(linalg->context_L2[set])) {
      source_context = linalg->context_L2[set];
    }
    else if (set < linalg->context_BndryL2.size() && needs_block_auxiliary(linalg->context_BndryL2[set])) {
      source_context = linalg->context_BndryL2[set];
    }
    if (source_context.is_null()) continue;

    this->setupBlockTriangularAuxiliary(set, source_context);

    auto share_auxiliary_data = [&](auto & ctxVec) {
      if (set < ctxVec.size() && !ctxVec[set].is_null() && ctxVec[set] != source_context) {
        auto & dst = ctxVec[set]->refMaxwell;
        const auto & src = source_context->refMaxwell;
        dst.D0_matrix = src.D0_matrix;
        dst.M1_matrix = src.M1_matrix;
        dst.nodal_coords = src.nodal_coords;
        dst.nodal_lumped_mass = src.nodal_lumped_mass;
        dst.edge_nullspace = src.edge_nullspace;
        ctxVec[set]->block = source_context->block;
        ctxVec[set]->pMultigrid = source_context->pMultigrid;
      }
    };
    share_auxiliary_data(linalg->context);
    share_auxiliary_data(linalg->context_L2);
    share_auxiliary_data(linalg->context_BndryL2);
  }
  
  // Under checkpointing the adjoint drivers recompute the states and record() stores none, so refuse
  // whatever reads stored states. Deck data only: every rank throws or none does.
  if (use_checkpointing && !postproc.is_null() && this->adjointRequested()) {
    const Teuchos::ParameterList & apl = settings->sublist("Analysis");
    const string atype = apl.get<string>("analysis type");
    auto flag = [](const Teuchos::ParameterList & pl, const string & key) {
      return pl.isType<bool>(key) && pl.get<bool>(key);
    };
    string fail;
    if (solver_type == "steady-state") {
      fail += "\n  'Solver: solver: steady-state': the steady-state adjoint and Hessian read the stored states";
    }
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
    TEUCHOS_TEST_FOR_EXCEPTION(!fail.empty(), std::runtime_error,
      "Error: 'Analysis: forward state recovery type: checkpointing' stores no forward states, "
      "but these settings read them:" + fail);
    postproc->soln_checkpointed = true;
    postproc->incr_soln_checkpointed = true;
  }

  debugger->print("**** Finished SolverManager::completeSetup()");
  
}

// ========================================================================================
// ========================================================================================

template<class Node>
bool SolverManager<Node>::adjointRequested() const {
  // const access, so no default is written into the deck
  const Teuchos::ParameterList & deck = *settings;
  if (!deck.isSublist("Analysis")) {
    return false;
  }
  const Teuchos::ParameterList & apl = deck.sublist("Analysis");
  const string atype = apl.isType<string>("analysis type") ? apl.get<string>("analysis type") : string("forward");
  if (atype == "UQ" || atype == "DCI") {
    return apl.isSublist("UQ") && apl.sublist("UQ").isType<bool>("compute adjoint") &&
           apl.sublist("UQ").get<bool>("compute adjoint");
  }
  return atype == "adjoint" || atype == "forward+adjoint" || atype == "ROL" || atype == "ROL2" ||
         atype == "ROLStoch" || atype == "hessian" || atype == "HDSA";
}

// ========================================================================================
// ========================================================================================

// D0, M1, and nodal coords for RefMaxwell; stored in cntxt->refMaxwell and shared in completeSetup().
template<class Node>
void SolverManager<Node>::setupBlockTriangularAuxiliary(const size_t & set,
                                                       const Teuchos::RCP<LinearSolverContext<Node> > & cntxt) {
  TEUCHOS_TEST_FOR_EXCEPTION(cntxt.is_null(), std::runtime_error,
    "Missing linear solver context for set " + std::to_string(set));
  debugger->print("**** setupBlockTriangularAuxiliary: begin set " + std::to_string(set));

  matrix_RCP assembled_mass_matrix;
  std::vector<Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > > blockMaps;
  this->assembleAuxiliaryMass(set, cntxt, assembled_mass_matrix, blockMaps);
  if (block_prec::parseSchurVariant(cntxt->schur.approximation_type) ==
      block_prec::SchurVariant::ExactCurl) {
    this->buildAuxiliaryCurl(set, cntxt, blockMaps);
  }

  AuxiliaryBasisSpec bases;
  if (!this->resolveAuxiliaryBases(cntxt, bases)) {
    debugger->print("**** setupBlockTriangularAuxiliary: done (mass-only, set " + std::to_string(set) + ")");
    return;
  }

  size_t edgeBlock = 0;
  Teuchos::RCP<panzer::DOFManager> hgrad_dof, hcurl_dof;
  this->buildAuxiliaryGradient(set, cntxt, bases, assembled_mass_matrix, blockMaps,
                               edgeBlock, hgrad_dof, hcurl_dof);
  this->buildAuxiliaryNodalData(set, cntxt, bases, hgrad_dof, blockMaps, edgeBlock);
  if (bases.p_multigrid) {
    this->buildPMultigridCoarseData(set, cntxt, bases, hcurl_dof, edgeBlock, blockMaps[edgeBlock]);
  }

  debugger->print("**** setupBlockTriangularAuxiliary: end set " + std::to_string(set));
}

// ========================================================================================
// ========================================================================================

// Mass over the whole set, exported and cached one matrix per variable block.
template<class Node>
void SolverManager<Node>::assembleAuxiliaryMass(const size_t & set,
                                               const Teuchos::RCP<LinearSolverContext<Node> > & cntxt,
                                               matrix_RCP & assembled_mass_matrix,
                                               std::vector<Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > > & blockMaps) {
  // No per-variable assembly, so build the mass over the whole set and extract the
  // edge block below.
  matrix_RCP M1_over = linalg->getNewOverlappedMatrix(set);
  vector_RCP diagM1_over = linalg->getNewOverlappedVector(set);
  assembler->updatePhysicsSet(set);
  {
    Teuchos::ParameterList & solverList = settings->sublist("Solver");
    TEUCHOS_TEST_FOR_EXCEPTION(solverList.get<bool>("sparse mass format", false) ||
                               solverList.get<bool>("lump mass", false) ||
                               solverList.get<bool>("matrix free", false), std::runtime_error,
      "Auxiliary setup needs an assembled M1: disable sparse mass, lumping, matrix-free.");
  }
  // The check above rules out matrix-free, the only reader of stored element mass.
  assembler->getWeightedMass(set, M1_over, diagM1_over, /*use_unit_weights=*/ false, /*store_element_mass=*/ false);

  assembled_mass_matrix = linalg->getNewMatrix(set);
  linalg->exportMatrixFromOverlapped(set, assembled_mass_matrix, M1_over);
  linalg->fillComplete(assembled_mass_matrix);

  // One map per variable block (same as block_prec).
  blockMaps = linalg->buildBlockMaps(set);
  TEUCHOS_TEST_FOR_EXCEPTION(blockMaps.empty(), std::runtime_error,
    "Block-triangular auxiliary setup requires at least one block map.");

  // Cache block mass matrices for optional substitution.
  cntxt->block.mass_matrices.assign(blockMaps.size(), Teuchos::null);
  for (size_t b = 0; b < blockMaps.size(); ++b) {
    cntxt->block.mass_matrices[b] = linalg->extractDiagonalBlock(assembled_mass_matrix, blockMaps[b]);
  }
}

// ========================================================================================
// ========================================================================================

// False means no split asked for D0 or distance-laplacian coordinates, so the cached
// block mass matrices are all the auxiliary data needed.
template<class Node>
bool SolverManager<Node>::resolveAuxiliaryBases(const Teuchos::RCP<LinearSolverContext<Node> > & cntxt,
                                               AuxiliaryBasisSpec & bases) {
  bool blockSublistWantsD0 = false;
  for (size_t r = 0; r < cntxt->numSplits(); ++r) {
    blockSublistWantsD0 = blockSublistWantsD0 || declaresAuxiliaryBases(cntxt->splitSettings(r));
  }

  bool needs_distance_laplacian_coords = false;
  std::string dl_hgrad_basis, dl_hcurl_basis;
  int dl_hgrad_order = 1, dl_hcurl_order = 1;
  if (settings != Teuchos::null) {
    Teuchos::ParameterList & solverList = settings->sublist("Solver");
    for (Teuchos::ParameterList::ConstIterator it = solverList.begin(); it != solverList.end(); ++it) {
      const std::string key = solverList.name(it);
      if (key.compare(0, 6, "Block ") != 0) continue;
      if (!solverList.isSublist(key)) continue;
      const Teuchos::ParameterList & sub = solverList.sublist(key);
      if (sub.isParameter("hgrad basis name") && sub.isParameter("hcurl basis name")) {
        needs_distance_laplacian_coords = true;
        dl_hgrad_basis = sub.get<std::string>("hgrad basis name");
        dl_hcurl_basis = sub.get<std::string>("hcurl basis name");
        if (sub.isParameter("hgrad basis order"))
          dl_hgrad_order = sub.get<int>("hgrad basis order");
        if (sub.isParameter("hcurl basis order"))
          dl_hcurl_order = sub.get<int>("hcurl basis order");
        break;
      }
    }
  }

  if (!needs_distance_laplacian_coords && !blockSublistWantsD0) {
    return false;
  }

  // Basis settings live in a split sublist, or in the monolithic settings.
  auto hasBasis = [](const Teuchos::ParameterList * p) {
    return p->name() != "empty" && p->isParameter("hgrad basis name");
  };
  const Teuchos::ParameterList * refmaxwellSetupListPtr = nullptr;
  for (size_t r = 0; r < cntxt->numSplits(); ++r) {
    if (!hasBasis(&cntxt->splitSettings(r))) continue;
    const bool pmg = block_prec::toUpperAsciiCopy(cntxt->splitPrecType(r)) == "P-MULTIGRID";
    if (refmaxwellSetupListPtr == nullptr || (pmg && !bases.p_multigrid)) {
      refmaxwellSetupListPtr = &cntxt->splitSettings(r);
      bases.p_multigrid = pmg;
    }
  }
  if (refmaxwellSetupListPtr == nullptr && hasBasis(&cntxt->prec_sublist)) {
    refmaxwellSetupListPtr = &cntxt->prec_sublist;
  }
  std::string hgrad_basis, hcurl_basis;
  int hgrad_order = 1, hcurl_order = 1;
  if (refmaxwellSetupListPtr != nullptr && refmaxwellSetupListPtr->isParameter("hgrad basis name")) {
    TEUCHOS_TEST_FOR_EXCEPTION(!refmaxwellSetupListPtr->isParameter("hcurl basis name"), std::runtime_error,
      "Block-triangular auxiliary requires 'hcurl basis name' in the same list as 'hgrad basis name'.");
    const Teuchos::ParameterList & refmaxwellSetupList = *refmaxwellSetupListPtr;
    hgrad_basis = refmaxwellSetupList.template get<std::string>("hgrad basis name");
    hcurl_basis = refmaxwellSetupList.template get<std::string>("hcurl basis name");
    if (refmaxwellSetupList.isParameter("hgrad basis order"))
      hgrad_order = refmaxwellSetupList.template get<int>("hgrad basis order");
    if (refmaxwellSetupList.isParameter("hcurl basis order"))
      hcurl_order = refmaxwellSetupList.template get<int>("hcurl basis order");
    if (refmaxwellSetupList.isParameter("periodic edge nullspace"))
      bases.periodic_nullspace = refmaxwellSetupList.template get<bool>("periodic edge nullspace");
  } else if (needs_distance_laplacian_coords) {
    hgrad_basis = dl_hgrad_basis;
    hcurl_basis = dl_hcurl_basis;
    hgrad_order = dl_hgrad_order;
    hcurl_order = dl_hcurl_order;
  } else {
    TEUCHOS_TEST_FOR_EXCEPTION(true, std::runtime_error,
      "RefMaxwell auxiliary setup needs 'hgrad basis name' and 'hcurl basis name' in a split sublist.");
  }
  TEUCHOS_TEST_FOR_EXCEPTION(hgrad_order > 2, std::runtime_error,
    "RefMaxwell auxiliary setup supports 'hgrad basis order' 1 or 2, not " << hgrad_order
    << "; above 2 the nodal coordinates ignore edge and face orientation.");

  if ((hgrad_order != 1 || hcurl_order != 1) && !bases.p_multigrid && Comm->getRank() == 0) {
    std::cout << "WARNING: RefMaxwell/Maxwell1 auxiliary spaces assume order 1 "
              << "(hgrad basis order = " << hgrad_order
              << ", hcurl basis order = " << hcurl_order << ")."
              << std::endl;
  }

  bases.hgrad_name  = hgrad_basis;
  bases.hcurl_name  = hcurl_basis;
  bases.hgrad_order = hgrad_order;
  bases.hcurl_order = hcurl_order;
  return true;
}

// ========================================================================================
// ========================================================================================

// One-field Panzer DOF manager over every element block.
template<class Node>
Teuchos::RCP<panzer::DOFManager>
SolverManager<Node>::buildAuxDofManager(const Teuchos::RCP<panzer::ConnManager> & conn,
                                        const std::string & field,
                                        const std::vector<basis_RCP> & blockBases,
                                        const bool orientations) {
  Teuchos::RCP<panzer::DOFManager> dof = Teuchos::rcp(new panzer::DOFManager());
  dof->setConnManager(conn, *(Comm->getRawMpiComm()));
  dof->setOrientationsRequired(orientations);
  for (size_t b = 0; b < mesh->block_names.size(); ++b) {
    dof->addField(mesh->block_names[b], field,
                  Teuchos::rcp(new panzer::Intrepid2FieldPattern(blockBases[b])),
                  panzer::FieldType::CG);
  }
  dof->buildGlobalUnknowns();
  return dof;
}

// ========================================================================================
// ========================================================================================

// Auxiliary GID to the primary GID of the same element DOF; throws on any mismatch.
template<class Node>
std::unordered_map<GO,GO>
SolverManager<Node>::auxToPrimaryGids(const size_t & set,
                                      const Teuchos::RCP<panzer::DOFManager> & aux,
                                      const std::string & field,
                                      const size_t var,
                                      const std::string & label) {
  const int field_num = aux->getFieldNum(field);
  std::unordered_map<GO,GO> aux2prim;
  GO conflictGid = -1;
  // Fully explicit and matrix free on more than one rank, getGIDs reads a dropped view; the overlapped map holds the same GIDs by LID
  const bool from_map = fully_explicit && assembler->matrix_free && linalg->getHaveOverlapped();
  for (size_t b = 0; b < mesh->block_names.size(); ++b) {
    const std::string & block_name = mesh->block_names[b];
    TEUCHOS_TEST_FOR_EXCEPTION(var >= disc->offsets[set][b].size(), std::runtime_error,
      label << ": variable " << var << " is invalid for " << block_name << " ("
      << disc->offsets[set][b].size() << " variables).");
    const std::vector<int> & prim_off = disc->offsets[set][b][var];
    const std::vector<int> aux_off = aux->getGIDFieldOffsets(block_name, field_num);
    TEUCHOS_TEST_FOR_EXCEPTION(aux_off.size() != prim_off.size(), std::runtime_error,
      label << ": offset count mismatch for '" << field << "' on " << block_name
      << " (auxiliary=" << aux_off.size() << ", primary=" << prim_off.size() << ").");
    for (size_t e = 0; e < disc->my_elements[b].extent(0); ++e) {
      const LO local_elem_id = disc->my_elements[b](e);
      std::vector<GO> aux_gids;
      aux->getElementGIDs(local_elem_id, aux_gids, block_name);
      const std::vector<GO> prim_gids = from_map ? std::vector<GO>() : disc->getGIDs(set, b, local_elem_id);
      for (size_t j = 0; j < aux_off.size(); ++j) {
        const GO aux_gid = aux_gids[aux_off[j]];
        const GO prim_gid = from_map ? linalg->overlapped_map[set]->getGlobalElement(disc->dof_lids[set](local_elem_id, prim_off[j]))
                                     : prim_gids[prim_off[j]];
        auto ins = aux2prim.emplace(aux_gid, prim_gid);
        if (!ins.second && ins.first->second != prim_gid && conflictGid < 0) conflictGid = aux_gid;
      }
    }
  }
  GO worst = -1;
  Teuchos::reduceAll<int, GO>(*Comm, Teuchos::REDUCE_MAX, 1, &conflictGid, &worst);
  TEUCHOS_TEST_FOR_EXCEPTION(worst >= 0, std::runtime_error,
    label << ": auxiliary GID " << worst << " maps to two primary GIDs.");
  return aux2prim;
}

// ========================================================================================
// ========================================================================================

// Primary row to auxiliary row LID; every owned row must pair with an owned auxiliary row.
template<class Node>
Kokkos::View<LO*, typename Node::device_type>
SolverManager<Node>::primaryRowTable(const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > & primary_map,
                                     const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > & aux_map,
                                     const std::unordered_map<GO,GO> & aux2prim,
                                     const std::string & label) {
  GO unmappedGid = -1, nonOwnedGid = -1, noAuxRowGid = -1;
  std::unordered_map<GO,LO> prim2aux_lid;
  const LO n_aux_rows = static_cast<LO>(aux_map->getLocalNumElements());
  for (LO lid = 0; lid < n_aux_rows; ++lid) {
    const GO aux_gid = aux_map->getGlobalElement(lid);
    auto it = aux2prim.find(aux_gid);
    if (it == aux2prim.end()) {
      if (unmappedGid < 0) unmappedGid = aux_gid;
      continue;
    }
    if (nonOwnedGid < 0 && !primary_map->isNodeGlobalElement(it->second)) nonOwnedGid = it->second;
    prim2aux_lid[it->second] = lid;
  }
  const LO n_rows = static_cast<LO>(primary_map->getLocalNumElements());
  Kokkos::View<LO*, LA_device> table("aux_row_table", n_rows);
  auto tableHost = Kokkos::create_mirror_view(table);
  for (LO lid = 0; lid < n_rows; ++lid) {
    auto it = prim2aux_lid.find(primary_map->getGlobalElement(lid));
    if (it == prim2aux_lid.end() && noAuxRowGid < 0) noAuxRowGid = primary_map->getGlobalElement(lid);
    tableHost(lid) = (it == prim2aux_lid.end()) ? LO(-1) : it->second;
  }
  Kokkos::deep_copy(table, tableHost);
  GO bad[3] = {unmappedGid, nonOwnedGid, noAuxRowGid}, worst[3] = {-1, -1, -1};
  Teuchos::reduceAll<int, GO>(*(primary_map->getComm()), Teuchos::REDUCE_MAX, 3, bad, worst);
  TEUCHOS_TEST_FOR_EXCEPTION(worst[0] >= 0, std::runtime_error,
    label << ": no primary GID for auxiliary GID " << worst[0] << ".");
  TEUCHOS_TEST_FOR_EXCEPTION(worst[1] >= 0, std::runtime_error,
    label << ": primary GID " << worst[1] << " is not owned by the rank that owns its auxiliary row.");
  TEUCHOS_TEST_FOR_EXCEPTION(worst[2] >= 0, std::runtime_error,
    label << ": no auxiliary row for primary GID " << worst[2] << ".");
  return table;
}

// ========================================================================================
// ========================================================================================

// D0 on the primary edge numbering, and M1 restricted to the edge block.
template<class Node>
void SolverManager<Node>::buildAuxiliaryGradient(const size_t & set,
                                                const Teuchos::RCP<LinearSolverContext<Node> > & cntxt,
                                                const AuxiliaryBasisSpec & bases,
                                                const matrix_RCP & assembled_mass_matrix,
                                                const std::vector<Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > > & blockMaps,
                                                size_t & edgeBlock,
                                                Teuchos::RCP<panzer::DOFManager> & hgrad_dof,
                                                Teuchos::RCP<panzer::DOFManager> & hcurl_dof) {
  const std::string & hgrad_basis = bases.hgrad_name;
  const std::string & hcurl_basis = bases.hcurl_name;

  Teuchos::RCP<panzer::ConnManager> conn = mesh->getSTKConnManager();

  // Panzer DOF managers for auxiliary H(grad) and H(curl) on the mesh (used to build D0).
  std::vector<basis_RCP> hgrad_bases, hcurl_bases;
  for (std::string block_name : mesh->block_names) {
    topo_RCP cellTopo = mesh->getCellTopology(block_name);
    hgrad_bases.push_back(disc->getBasis(dimension, cellTopo, "HGRAD", bases.hgrad_order));
    hcurl_bases.push_back(disc->getBasis(dimension, cellTopo, "HCURL", bases.hcurl_order));
  }
  hgrad_dof = this->buildAuxDofManager(conn, hgrad_basis, hgrad_bases, false);
  hcurl_dof = this->buildAuxDofManager(conn, hcurl_basis, hcurl_bases, true);

  // D0 = gradient: nodal (Hgrad) -> edge (Hcurl), used for RefMaxwell's auxiliary space.
  // Panzer's buildInterpolation emits +-0.5, not the +-1 of an incidence matrix.
  Teuchos::RCP<Thyra::LinearOpBase<ScalarT> > D0_thyra =
    panzer::buildInterpolation(conn, hgrad_dof, hcurl_dof,
                               hgrad_basis, hcurl_basis,
                               Intrepid2::OPERATOR_GRAD,
                               1000, false, true, false);
  auto D0_tpetra = Thyra::TpetraOperatorVectorExtraction<ScalarT,LO,GO,Node>::getTpetraOperator(D0_thyra);
  cntxt->refMaxwell.D0_matrix = Teuchos::rcp_dynamic_cast<LA_CrsMatrix>(D0_tpetra, true);

  // Identify the edge block by basis type, reading element block 0's bases.
  const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > aux_edge_map = cntxt->refMaxwell.D0_matrix->getRangeMap();
  edgeBlock = 0;
  const auto & setBasis = useBasis[set][0];
  for (size_t v = 0; v < setBasis.size() && v < blockMaps.size(); ++v) {
    const LO bind = setBasis[v];
    if (bind >= 0 && static_cast<size_t>(bind) < disc->basis_types[0].size() &&
        disc->basis_types[0][bind].substr(0,5) == "HCURL") {
      edgeBlock = v;
      break;
    }
  }
  const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > edge_block_map = blockMaps[edgeBlock];
  const GO edge_block_rows = edge_block_map->getGlobalNumElements();
  const GO d0_rows = aux_edge_map->getGlobalNumElements();
  TEUCHOS_TEST_FOR_EXCEPTION(d0_rows != edge_block_rows, std::runtime_error,
    "D0 size mismatch with edge block: D0 rows=" + std::to_string(d0_rows) +
    ", edge-block rows=" + std::to_string(edge_block_rows));

  // Restrict full mass to edge block: M1 is the H(curl) mass on the edge block for RefMaxwell.
  cntxt->refMaxwell.M1_matrix = linalg->extractDiagonalBlock(assembled_mass_matrix, edge_block_map);

  const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > nodal_map = cntxt->refMaxwell.D0_matrix->getDomainMap();
  const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > d0_col_map = cntxt->refMaxwell.D0_matrix->getColMap();
  if (!aux_edge_map->isSameAs(*edge_block_map)) {
    // Rows move to the primary numbering; the nodal columns are untouched.
    block_prec::detail::RowsFromTable<Node> rows;
    rows.srcRow = this->primaryRowTable(edge_block_map, aux_edge_map,
      this->auxToPrimaryGids(set, hcurl_dof, hcurl_basis, edgeBlock, "D0 remap"), "D0 remap");
    cntxt->refMaxwell.D0_matrix = block_prec::detail::filterCopyCrs<Node>(
      *cntxt->refMaxwell.D0_matrix, edge_block_map, d0_col_map, nodal_map, edge_block_map,
      rows, block_prec::detail::KeepAllEntries());
  }
}

// ========================================================================================
// ========================================================================================

// Discrete curl C from the target's H(curl) to the pivot's H(div), both in primary numbering.
template<class Node>
void SolverManager<Node>::buildAuxiliaryCurl(const size_t & set,
                                            const Teuchos::RCP<LinearSolverContext<Node> > & cntxt,
                                            const std::vector<Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > > & blockMaps) {
  // Split 0 is the pivot and split 1 the target, one variable each.
  const std::vector<std::string> & names = varlist[set][0];
  const std::string family[2] = {"HDIV", "HCURL"};
  size_t var[2] = {names.size(), names.size()};
  for (size_t r = 0; r < 2; ++r) {
    const std::vector<std::string> held = block_prec::splitCommaList(cntxt->split(r).variables);
    if (held.size() != 1) continue;
    for (size_t v = 0; v < names.size() && v < blockMaps.size(); ++v) {
      const LO bind = useBasis[set][0][v];
      if (names[v] == held[0] && bind >= 0 &&
          disc->basis_types[0][bind].substr(0, family[r].size()) == family[r]) {
        var[r] = v;
      }
    }
  }
  TEUCHOS_TEST_FOR_EXCEPTION(var[0] == names.size() || var[1] == names.size(), std::runtime_error,
    "'exact-curl' needs two splits: an H(div) pivot and an H(curl) Schur target.");

  // The primary bases themselves, so the auxiliary spaces match both splits at any order.
  Teuchos::RCP<panzer::ConnManager> conn = mesh->getSTKConnManager();
  Teuchos::RCP<panzer::DOFManager> aux[2];
  std::unordered_map<GO,GO> aux2prim[2];
  for (size_t r = 0; r < 2; ++r) {
    std::vector<basis_RCP> blockBases;
    for (size_t b = 0; b < mesh->block_names.size(); ++b) {
      blockBases.push_back(disc->basis_pointers[b][useBasis[set][b][var[r]]]);
    }
    aux[r] = this->buildAuxDofManager(conn, names[var[r]], blockBases, true);
  }
  const auto C_aux = block_prec::thyraToTpetraCrs<Node>(
    panzer::buildInterpolation(conn, aux[1], aux[0], names[var[1]], names[var[0]],
                               Intrepid2::OPERATOR_CURL, 1000, false, true, false));
  for (size_t r = 0; r < 2; ++r) {
    aux2prim[r] = this->auxToPrimaryGids(set, aux[r], names[var[r]], var[r], "Curl remap");
  }

  // Rows to the pivot block, columns to the target.
  const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > & pivot_map = blockMaps[var[0]];
  const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > & target_map = blockMaps[var[1]];
  block_prec::detail::RowsFromTable<Node> rows;
  rows.srcRow = this->primaryRowTable(pivot_map, C_aux->getRowMap(), aux2prim[0], "Curl remap");

  const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > aux_cols = C_aux->getColMap();
  const LO n_cols = static_cast<LO>(aux_cols->getLocalNumElements());
  Kokkos::View<LO*, LA_device> outCol("curl_remap_col", n_cols);
  auto outColHost = Kokkos::create_mirror_view(outCol);
  std::vector<GO> col_gids;
  GO noPrimColGid = -1;
  for (LO c = 0; c < n_cols; ++c) {
    auto it = aux2prim[1].find(aux_cols->getGlobalElement(c));
    if (it == aux2prim[1].end() && noPrimColGid < 0) noPrimColGid = aux_cols->getGlobalElement(c);
    outColHost(c) = (it == aux2prim[1].end()) ? LO(-1) : static_cast<LO>(col_gids.size());
    if (it != aux2prim[1].end()) col_gids.push_back(it->second);
  }
  Kokkos::deep_copy(outCol, outColHost);
  GO worst = -1;
  Teuchos::reduceAll<int, GO>(*(pivot_map->getComm()), Teuchos::REDUCE_MAX, 1, &noPrimColGid, &worst);
  TEUCHOS_TEST_FOR_EXCEPTION(worst >= 0, std::runtime_error,
    "Curl remap: no primary GID for auxiliary column GID " << worst << ".");
  const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > col_map = Teuchos::rcp(new Tpetra::Map<LO,GO,Node>(
    Teuchos::OrdinalTraits<Tpetra::global_size_t>::invalid(), col_gids, 0, pivot_map->getComm()));

  block_prec::detail::ColumnsFromTable<Node> cols;
  cols.outCol = outCol;
  cntxt->block.curl = block_prec::detail::filterCopyCrs<Node>(
    *C_aux, pivot_map, col_map, target_map, pivot_map, rows, cols);
}

// ========================================================================================
// Discrete curl C_h of 'exact B update', Panzer's interpolation of curl E into the B basis. Its column
// map is the map of the overlapped E, so C_h E needs no communication (applyExplicitCurl).
// ========================================================================================

template<class Node>
void SolverManager<Node>::buildExplicitCurl() {
  Teuchos::TimeMonitor localtimer(*explicitcurlbuildtimer);
  const std::string names[2] = {"E", "B"};
  Teuchos::RCP<panzer::ConnManager> conn = mesh->getSTKConnManager();
  Teuchos::RCP<panzer::DOFManager> aux[2];
  std::unordered_map<GO,GO> aux2prim[2];
  for (size_t set = 0; set < 2; ++set) {
    std::vector<basis_RCP> blockBases;
    for (size_t b = 0; b < mesh->block_names.size(); ++b) {
      blockBases.push_back(disc->basis_pointers[b][useBasis[set][b][0]]);
    }
    aux[set] = this->buildAuxDofManager(conn, names[set], blockBases, true);
    aux2prim[set] = this->auxToPrimaryGids(set, aux[set], names[set], 0, "Exact B update");
  }
  const auto C_aux = block_prec::thyraToTpetraCrs<Node>(
    panzer::buildInterpolation(conn, aux[0], aux[1], names[0], names[1],
                               Intrepid2::OPERATOR_CURL, 1000, false, true, false));

  block_prec::detail::RowsFromTable<Node> rows;
  rows.srcRow = this->primaryRowTable(linalg->owned_map[1], C_aux->getRowMap(), aux2prim[1], "Exact B update");

  const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > col_map =
    linalg->getHaveOverlapped() ? linalg->overlapped_map[0] : linalg->owned_map[0];
  const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > aux_cols = C_aux->getColMap();
  const LO n_cols = static_cast<LO>(aux_cols->getLocalNumElements());
  Kokkos::View<LO*, LA_device> outCol("explicit_curl_col", n_cols);
  auto outColHost = Kokkos::create_mirror_view(outCol);
  GO noColGid = -1;
  for (LO c = 0; c < n_cols; ++c) {
    auto it = aux2prim[0].find(aux_cols->getGlobalElement(c));
    // getLocalElement gives -1 for a GID that is not on the map
    outColHost(c) = (it == aux2prim[0].end()) ? LO(-1) : col_map->getLocalElement(it->second);
    if (outColHost(c) < 0 && noColGid < 0) noColGid = aux_cols->getGlobalElement(c);
  }
  Kokkos::deep_copy(outCol, outColHost);
  GO worst = -1;
  Teuchos::reduceAll<int, GO>(*Comm, Teuchos::REDUCE_MAX, 1, &noColGid, &worst);
  TEUCHOS_TEST_FOR_EXCEPTION(worst >= 0, std::runtime_error,
    "Exact B update: auxiliary column GID " << worst << " has no E DOF on the overlapped E map.");

  block_prec::detail::ColumnsFromTable<Node> cols;
  cols.outCol = outCol;
  explicitCurl = block_prec::detail::filterCopyCrs<Node>(
    *C_aux, linalg->owned_map[1], col_map, linalg->owned_map[0], linalg->owned_map[1], rows, cols);
}

// ========================================================================================
// ========================================================================================

// Nodal coordinates, lumped nodal mass, and the edge coordinates MueLu aggregates on.
template<class Node>
void SolverManager<Node>::buildAuxiliaryNodalData(const size_t & set,
                                                 const Teuchos::RCP<LinearSolverContext<Node> > & cntxt,
                                                 const AuxiliaryBasisSpec & bases,
                                                 const Teuchos::RCP<panzer::DOFManager> & hgrad_dof,
                                                 const std::vector<Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > > & blockMaps,
                                                 const size_t edgeBlock) {
  const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > nodal_map = cntxt->refMaxwell.D0_matrix->getDomainMap();
  const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > edge_block_map = blockMaps[edgeBlock];
  this->computeAuxiliaryNodalData(hgrad_dof, bases.hgrad_name, bases.hgrad_order, nodal_map,
                                  cntxt->refMaxwell.nodal_coords, cntxt->refMaxwell.nodal_lumped_mass);

  if (cntxt->block.dof_coords.size() != blockMaps.size()) {
    cntxt->block.dof_coords.assign(blockMaps.size(), Teuchos::null);
  }
  auto edge_coords = buildEdgeAveragedNodeCoords<ScalarT,LO,GO,Node>(
    cntxt->refMaxwell.D0_matrix, edge_block_map, *cntxt->refMaxwell.nodal_coords, dimension);

  // A periodic node has one coordinate for both faces, so D0 times coords and the edge averages wrap there;
  // both come from each element's own nodes instead. No nullspace with the flag off or if an owned edge has no owned element.
  if (settings->sublist("Mesh").isSublist("Periodic BCs")) {
    EdgeNullspaceOutputs<Node> out;
    out.row_coords = edge_coords.getRawPtr();
    const EdgeNullspace<Node> ens = this->buildEdgeNullspace(cntxt->refMaxwell.D0_matrix, hgrad_dof,
      bases.hgrad_name, bases.hgrad_order,
      [&](const size_t b, const LO elem, std::vector<GO> & gids) {
        const std::vector<GO> all = disc->getGIDs(set, b, elem);
        gids.clear();
        for (const int off : disc->offsets[set][b][edgeBlock]) gids.push_back(all[off]);
      }, out);
    if (ens.unreached == 0 && bases.periodic_nullspace) cntxt->refMaxwell.edge_nullspace = ens.nullspace;
  }
  cntxt->block.dof_coords[edgeBlock] = edge_coords;
  debugger->print("**** setupBlockTriangularAuxiliary: populated block.dof_coords[edgeBlock=" +
                  std::to_string(edgeBlock) + "] length " +
                  std::to_string(edge_coords->getGlobalLength()));
}

// ========================================================================================
// ========================================================================================

// Element-local DOF coordinates stay unwrapped across a periodic face.
template<class Node>
template<class EdgeGids>
EdgeNullspace<Node>
SolverManager<Node>::buildEdgeNullspace(const matrix_RCP & D0,
                                        const Teuchos::RCP<panzer::DOFManager> & hgrad_dof,
                                        const std::string & hgrad_name,
                                        const int hgrad_order,
                                        const EdgeGids & edgeGids,
                                        const EdgeNullspaceOutputs<Node> & out) {
  typedef Intrepid2::CellTools<PHX::Device::execution_space> AuxCellTools;
  const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > rows = D0->getRowMap();
  const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > cols = D0->getColMap();
  const size_t n_rows = rows->getLocalNumElements();
  vector_RCP nullspace = Teuchos::rcp(new LA_MultiVector(rows, dimension));
  std::vector<bool> done(n_rows, false);
  std::vector<double> row_mean(out.row_coords != nullptr ? n_rows * dimension : 0, 0.0);
  std::vector<bool> have_mean(n_rows, false);
  {
    auto ns = nullspace->getLocalViewHost(Tpetra::Access::ReadWrite);
    auto lcl = D0->getLocalMatrixHost();
    std::vector<GO> elem_gids, dof_gids, edge_gids;
    for (size_t b = 0; b < mesh->block_names.size(); ++b) {
      const std::string & block_name = mesh->block_names[b];
      const size_t num_elem = disc->my_elements[b].extent(0);
      if (num_elem == 0) continue;
      vector<size_t> elem_ids(num_elem);
      for (size_t e = 0; e < num_elem; ++e) elem_ids[e] = disc->my_elements[b](e);
      DRV pts = mesh->getMyNodes(b, elem_ids);
      // Above order 1 the DOFs sit off the vertices, and Panzer orders a field's GIDs by entity, not by basis index.
      std::vector<int> offs;
      if (hgrad_order > 1) {
        const basis_RCP basis = disc->getBasis(dimension, mesh->cell_topo[b], "HGRAD", hgrad_order);
        DRV ref("hgrad dof pts", basis->getCardinality(), dimension);
        basis->getDofCoords(ref);
        DRV phys("hgrad phys dof pts", num_elem, basis->getCardinality(), dimension);
        AuxCellTools::mapToPhysicalFrame(phys, ref, pts, *(mesh->cell_topo[b]));
        pts = phys;
        offs = hgrad_dof->getGIDFieldOffsets(block_name, hgrad_dof->getFieldNum(hgrad_name));
      }
      auto pts_h = Kokkos::create_mirror_view(pts);
      Kokkos::deep_copy(pts_h, pts);
      for (size_t e = 0; e < num_elem; ++e) {
        const LO elem = disc->my_elements[b](e);
        hgrad_dof->getElementGIDs(elem, elem_gids, block_name);
        dof_gids.clear();
        if (offs.empty()) {
          dof_gids.assign(elem_gids.begin(),
                          elem_gids.begin() + std::min(static_cast<size_t>(pts_h.extent(1)), elem_gids.size()));
        }
        for (const int off : offs) dof_gids.push_back(elem_gids[off]);
        const size_t npts = dof_gids.size();
        edgeGids(b, elem, edge_gids);
        for (size_t n = 0; out.dof_coords != nullptr && n < npts; ++n) {
          std::vector<double> coord(dimension);
          for (int d = 0; d < dimension; ++d) coord[d] = pts_h(e, n, d);
          keepLowestImage(*out.dof_coords, dof_gids[n], coord);
        }
        for (const GO gid : edge_gids) {
          const LO lid = rows->getLocalElement(gid);
          if (lid == Teuchos::OrdinalTraits<LO>::invalid() || done[lid]) continue;
          const auto row = lcl.row(lid);
          std::vector<double> acc(dimension, 0.0);
          int found = 0;
          for (LO k = 0; k < row.length; ++k) {
            const GO ngid = cols->getGlobalElement(row.colidx(k));
            const size_t n = std::find(dof_gids.begin(), dof_gids.end(), ngid) - dof_gids.begin();
            if (n == npts) continue;
            for (int d = 0; d < dimension; ++d) {
              ns(lid, d) += row.value(k) * pts_h(e, n, d);
              acc[d] += pts_h(e, n, d);
            }
            ++found;
          }
          for (int d = 0; !row_mean.empty() && found > 0 && d < dimension; ++d) {
            row_mean[lid * dimension + d] = acc[d] * (1.0 / static_cast<double>(found));
          }
          have_mean[lid] = found > 0;
          done[lid] = true;
        }
      }
    }
  }
  if (out.row_coords != nullptr) {
    auto rc = out.row_coords->getLocalViewHost(Tpetra::Access::ReadWrite);
    for (size_t lid = 0; lid < n_rows; ++lid) {
      for (int d = 0; have_mean[lid] && d < dimension; ++d) rc(lid, d) = row_mean[lid * dimension + d];
    }
  }
  GO missing = std::count(done.begin(), done.end(), false);
  EdgeNullspace<Node> result;
  result.nullspace = nullspace;
  Teuchos::reduceAll<int, GO>(*(rows->getComm()), Teuchos::REDUCE_SUM, 1, &missing, &result.unreached);
  return result;
}

// ========================================================================================
// ========================================================================================

// Coordinates and lumped mass of the H(grad) DOFs on nodal_map.
template<class Node>
void SolverManager<Node>::computeAuxiliaryNodalData(const Teuchos::RCP<panzer::DOFManager> & hgrad_dof,
                                               const std::string & hgrad_name,
                                               const int hgrad_order,
                                               const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > & nodal_map,
                                               Teuchos::RCP<typename RefMaxwellData<Node>::LA_CoordMultiVector> & coords,
                                               Teuchos::RCP<LA_MultiVector> & lumped_mass) {
  // Nodal coordinates on D0 domain (Hgrad) for RefMaxwell nullspace / mesh info.
  coords = Teuchos::rcp(
    new Tpetra::MultiVector<typename Teuchos::ScalarTraits<ScalarT>::coordinateType,LO,GO,Node>(nodal_map, dimension));

  typedef Intrepid2::CellTools<PHX::Device::execution_space> AuxCellTools;
  typedef Intrepid2::FunctionSpaceTools<PHX::Device::execution_space> AuxFuncTools;

  // m_n = integral(N_n), accumulated on owned+ghosted then export-added.
  std::vector<GO> og_gids;
  hgrad_dof->getOwnedAndGhostedIndices(og_gids);
  Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > og_map =
    Teuchos::rcp(new Tpetra::Map<LO,GO,Node>(
      Teuchos::OrdinalTraits<Tpetra::global_size_t>::invalid(),
      Teuchos::ArrayView<const GO>(og_gids), 0, mesh->comm));
  Teuchos::RCP<LA_MultiVector> mass_og = Teuchos::rcp(new LA_MultiVector(og_map, 1));
  mass_og->putScalar(0.0);
  auto mass_og_view = mass_og->getLocalViewHost(Tpetra::Access::ReadWrite);

  std::map<GO, std::vector<double> > lowest;
  for (size_t block = 0; block < mesh->block_names.size(); ++block) {
    const std::string block_name = mesh->block_names[block];
    const size_t num_elem = disc->my_elements[block].extent(0);
    // A rank can own no elements of a block; Intrepid2 rejects an empty workset.
    if (num_elem == 0) continue;
    // STK expects all-mesh element IDs, not block-local indices.
    vector<size_t> elem_ids(num_elem);
    for (size_t e = 0; e < num_elem; ++e) elem_ids[e] = disc->my_elements[block](e);
    DRV elem_nodes = mesh->getMyNodes(block, elem_ids);

    topo_RCP blockTopo = mesh->cell_topo[block];
    basis_RCP blockHgrad = disc->getBasis(dimension, blockTopo, "HGRAD", hgrad_order);
    DRV refPts, refWts;
    disc->getQuadrature(blockTopo, 2, refPts, refWts);
    const int nP = static_cast<int>(refPts.extent(0));
    const int nB = static_cast<int>(blockHgrad->getCardinality());
    DRV refVals("hgrad vals", nB, nP);
    blockHgrad->getValues(refVals, refPts, Intrepid2::OPERATOR_VALUE);
    const int nC = static_cast<int>(num_elem);
    DRV wts("wts", nC, nP);
    {
      DRV jac("jac", nC, nP, dimension, dimension), det("det", nC, nP);
      AuxCellTools::setJacobian(jac, refPts, elem_nodes, *blockTopo);
      AuxCellTools::setJacobianDet(det, jac);
      AuxFuncTools::computeCellMeasure(wts, det, refWts);
    }
    auto wts_h = Kokkos::create_mirror_view(wts);
    Kokkos::deep_copy(wts_h, wts);
    auto vals_h = Kokkos::create_mirror_view(refVals);
    Kokkos::deep_copy(vals_h, refVals);
    // DRV lives on PHX::Device; the loop below reads node coordinates on the host.
    auto nodes_h = Kokkos::create_mirror_view(elem_nodes);
    Kokkos::deep_copy(nodes_h, elem_nodes);

    // Above order 1, DOFs sit off the vertices and Panzer orders a field's GIDs by entity, not by basis index.
    if (hgrad_order > 1) {
      const std::vector<int> & offs =
        hgrad_dof->getGIDFieldOffsets(block_name, hgrad_dof->getFieldNum(hgrad_name));
      DRV refDofPts("hgrad dof pts", nB, dimension);
      blockHgrad->getDofCoords(refDofPts);
      DRV physDofPts("hgrad phys dof pts", nC, nB, dimension);
      AuxCellTools::mapToPhysicalFrame(physDofPts, refDofPts, elem_nodes, *blockTopo);
      auto phys_h = Kokkos::create_mirror_view(physDofPts);
      Kokkos::deep_copy(phys_h, physDofPts);
      for (size_t e = 0; e < num_elem; ++e) {
        std::vector<GO> elem_dofs;
        LO local_elem_id = disc->my_elements[block](e);
        hgrad_dof->getElementGIDs(local_elem_id, elem_dofs, block_name);
        for (int i = 0; i < nB; ++i) {
          const GO gid = elem_dofs[offs[i]];
          std::vector<double> coord(dimension, 0.0);
          for (int d = 0; d < dimension; ++d) coord[d] = phys_h(e, i, d);
          keepLowestImage(lowest, gid, coord);
          const LO og_lid = og_map->getLocalElement(gid);
          if (og_lid == Teuchos::OrdinalTraits<LO>::invalid()) continue;
          ScalarT acc = 0.0;
          for (int q = 0; q < nP; ++q) acc += wts_h(e, q) * vals_h(i, q);
          mass_og_view(og_lid, 0) += acc;
        }
      }
      continue;
    }

    for (size_t e = 0; e < num_elem; ++e) {
      std::vector<GO> elem_dofs;
      LO local_elem_id = disc->my_elements[block](e);
      hgrad_dof->getElementGIDs(local_elem_id, elem_dofs, block_name);
      const size_t num_nodes = static_cast<size_t>(nodes_h.extent(1));
      for (size_t n = 0; n < elem_dofs.size() && n < num_nodes; ++n) {
        std::vector<double> coord(dimension, 0.0);
        for (int d = 0; d < dimension; ++d) coord[d] = nodes_h(e, n, d);
        keepLowestImage(lowest, elem_dofs[n], coord);
        const LO og_lid = og_map->getLocalElement(elem_dofs[n]);
        if (og_lid == Teuchos::OrdinalTraits<LO>::invalid()) continue;
        ScalarT acc = 0.0;
        for (int q = 0; q < nP; ++q) acc += wts_h(e, q) * vals_h(static_cast<int>(n), q);
        mass_og_view(og_lid, 0) += acc;
      }
    }
  }

  {
    mass_og_view = decltype(mass_og_view)();
    Teuchos::RCP<LA_MultiVector> mass_owned = Teuchos::rcp(new LA_MultiVector(nodal_map, 1));
    mass_owned->putScalar(0.0);
    Tpetra::Export<LO,GO,Node> og_to_owned(og_map, nodal_map);
    mass_owned->doExport(*mass_og, og_to_owned, Tpetra::ADD);
    // sum(m_n) is |Omega|. dot is collective, so every rank must call it.
    LA_MultiVector ones(nodal_map, 1);
    ones.putScalar(1.0);
    const ScalarT msum = ones.getVector(0)->dot(*mass_owned->getVector(0));
    if (verbosity >= 5 && nodal_map->getComm()->getRank() == 0) {
      std::cout << "[AUX] lumped nodal mass: sum = " << std::setprecision(14)
                << msum << std::setprecision(6) << std::endl;
    }
    lumped_mass = mass_owned;
  }

  GO missing_coords = 0;
  for (LO lid = 0; lid < static_cast<LO>(nodal_map->getLocalNumElements()); ++lid) {
    if (lowest.find(nodal_map->getGlobalElement(lid)) == lowest.end()) ++missing_coords;
  }
  {
    // Nodes left at the origin would silently corrupt distance-based aggregation.
    GO global_missing = 0;
    Teuchos::reduceAll<int, GO>(*(nodal_map->getComm()), Teuchos::REDUCE_SUM, 1,
                                &missing_coords, &global_missing);
    TEUCHOS_TEST_FOR_EXCEPTION(global_missing > 0, std::runtime_error,
      "RefMaxwell setup: " << global_missing << " nodes have no coordinates.");
  }
  fillFromLowestImage<LO,GO,Node>(lowest, *coords);
}

// ========================================================================================
// ========================================================================================

// p-multigrid coarse level: order-1 D0, P from H(curl)_1 into the E rows, nodal coords and mass.
template<class Node>
void SolverManager<Node>::buildPMultigridCoarseData(const size_t & set,
                                                   const Teuchos::RCP<LinearSolverContext<Node> > & cntxt,
                                                   const AuxiliaryBasisSpec & bases,
                                                   const Teuchos::RCP<panzer::DOFManager> & hcurl_dof,
                                                   const size_t edgeBlock,
                                                   const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > & edge_block_map) {
  TEUCHOS_TEST_FOR_EXCEPTION(bases.hgrad_order != bases.hcurl_order, std::runtime_error,
    "'p-multigrid' needs 'hgrad basis order' equal to 'hcurl basis order'; this split has "
    << bases.hgrad_order << " and " << bases.hcurl_order << ".");
  Teuchos::RCP<panzer::ConnManager> conn = mesh->getSTKConnManager();
  std::vector<basis_RCP> hgrad1_bases, hcurl1_bases;
  for (std::string block_name : mesh->block_names) {
    topo_RCP cellTopo = mesh->getCellTopology(block_name);
    hgrad1_bases.push_back(disc->getBasis(dimension, cellTopo, "HGRAD", 1));
    hcurl1_bases.push_back(disc->getBasis(dimension, cellTopo, "HCURL", 1));
  }
  Teuchos::RCP<panzer::DOFManager> hgrad1_dof =
    this->buildAuxDofManager(conn, bases.hgrad_name, hgrad1_bases, false);
  Teuchos::RCP<panzer::DOFManager> hcurl1_dof =
    this->buildAuxDofManager(conn, bases.hcurl_name, hcurl1_bases, true);

  PMultigridData<Node> & pmg = cntxt->pMultigrid;
  pmg.D0_coarse = block_prec::thyraToTpetraCrs<Node>(
    panzer::buildInterpolation(conn, hgrad1_dof, hcurl1_dof, bases.hgrad_name, bases.hcurl_name,
                               Intrepid2::OPERATOR_GRAD, 1000, false, true, false));
  const auto P_aux = block_prec::thyraToTpetraCrs<Node>(
    panzer::buildInterpolation(conn, hcurl1_dof, hcurl_dof, bases.hcurl_name, bases.hcurl_name,
                               Intrepid2::OPERATOR_VALUE, 1000, false, true, false));
  block_prec::detail::RowsFromTable<Node> rows;
  rows.srcRow = this->primaryRowTable(edge_block_map, P_aux->getRowMap(),
    this->auxToPrimaryGids(set, hcurl_dof, bases.hcurl_name, edgeBlock, "P remap"), "P remap");
  pmg.P = block_prec::detail::filterCopyCrs<Node>(
    *P_aux, edge_block_map, P_aux->getColMap(), P_aux->getDomainMap(), edge_block_map,
    rows, block_prec::detail::DropZeroEntries());
  this->computeAuxiliaryNodalData(hgrad1_dof, bases.hgrad_name, 1, pmg.D0_coarse->getDomainMap(),
                                  pmg.coarse_nodal_coords, pmg.coarse_nodal_lumped_mass);

  if (verbosity >= 5) {
    using MagT = typename Teuchos::ScalarTraits<ScalarT>::magnitudeType;
    const matrix_RCP & D0p = cntxt->refMaxwell.D0_matrix;
    LA_MultiVector x1(pmg.D0_coarse->getDomainMap(), 1), g1(pmg.D0_coarse->getRangeMap(), 1);
    LA_MultiVector xp(D0p->getDomainMap(), 1), gp(edge_block_map, 1), Pg(edge_block_map, 1);
    MagT worst = 0.0;
    for (int d = 0; d < dimension; ++d) {
      {
        auto c1 = pmg.coarse_nodal_coords->getLocalViewHost(Tpetra::Access::ReadOnly);
        auto v1 = x1.getLocalViewHost(Tpetra::Access::OverwriteAll);
        for (size_t i = 0; i < v1.extent(0); ++i) v1(i, 0) = static_cast<ScalarT>(c1(i, d));
        auto cp = cntxt->refMaxwell.nodal_coords->getLocalViewHost(Tpetra::Access::ReadOnly);
        auto vp = xp.getLocalViewHost(Tpetra::Access::OverwriteAll);
        for (size_t i = 0; i < vp.extent(0); ++i) vp(i, 0) = static_cast<ScalarT>(cp(i, d));
      }
      pmg.D0_coarse->apply(x1, g1);
      pmg.P->apply(g1, Pg);
      D0p->apply(xp, gp);
      Pg.update(-1.0, gp, 1.0);
      const MagT num = Pg.getVector(0)->normInf(), den = gp.getVector(0)->normInf();
      if (den > 0.0) worst = std::max(worst, num / den);
    }
    if (Comm->getRank() == 0) {
      std::cout << "[AUX] p-multigrid P check: max_d |P*D0_1*x1_d - D0_p*x_d| / |D0_p*x_d| = "
                << worst << std::endl;
    }
  }
}

// ========================================================================================
// ========================================================================================

template<class Node>
void SolverManager<Node>::setupExplicitMass() {

  debugger->print("**** Starting SolverManager::setupExplicitMass()");
  
  for (size_t set=0; set<useBasis.size(); ++set) {
    this->buildExplicitMass(set);
  }
  
  for (size_t set=0; set<useBasis.size(); ++set) {
    if (store_vectors) {
      q_pcg.push_back(linalg->getNewVector(set));
      z_pcg.push_back(linalg->getNewVector(set));
      p_pcg.push_back(linalg->getNewVector(set));
      r_pcg.push_back(linalg->getNewVector(set));
      if (linalg->getHaveOverlapped() && assembler->matrix_free) {
        q_pcg_over.push_back(linalg->getNewOverlappedVector(set));
        p_pcg_over.push_back(linalg->getNewOverlappedVector(set));
      }
    }
  }
  
  debugger->print("**** Finished SolverManager::setupExplicitMass()");

}

// ========================================================================================
// Build (or rebuild) the explicit mass of one set: the assembled matrix, unless lumped or
// matrix-free, and its diagonal (Jacobi preconditioner or lumped mass)
// ========================================================================================

template<class Node>
void SolverManager<Node>::buildExplicitMass(const size_t & set) {

  debugger->print("**** Starting SolverManager::buildExplicitMass()");
  
  bool compute_matrix = true;
  if (assembler->lump_mass || assembler->matrix_free) {
    compute_matrix = false;
  }
  
  matrix_RCP mass;
  
  assembler->updatePhysicsSet(set);
  if (compute_matrix) {
    if (explicitMass.size() > set) {
      explicitMass[set] = linalg->getNewMatrix(set);
    }
    else {
      explicitMass.push_back(linalg->getNewMatrix(set));
    }
    if (linalg->getHaveOverlapped()) {
      mass = linalg->getNewOverlappedMatrix(set);
    }
    else {
      mass = explicitMass[set];
    }
  }
  
  if (diagMass.size() > set) {
    diagMass[set] = linalg->getNewVector(set);
  }
  else {
    diagMass.push_back(linalg->getNewVector(set));
  }
  vector_RCP diagMass_over;
  if (linalg->getHaveOverlapped()) {
    diagMass_over = linalg->getNewOverlappedVector(set);
  } 
  else {
    diagMass_over = diagMass[set];
  }
  
  assembler->getWeightedMass(set,mass,diagMass_over);
  
  if (linalg->getHaveOverlapped()) {
    linalg->exportVectorFromOverlapped(set,diagMass[set], diagMass_over);
    if (compute_matrix) {
      linalg->exportMatrixFromOverlapped(set,explicitMass[set], mass);
    }
  }
  
  if (compute_matrix) {
    linalg->fillComplete(explicitMass[set]);
  }
  
  debugger->print("**** Finished SolverManager::buildExplicitMass()");

}

// ========================================================================================
// ========================================================================================

template<class Node>
void SolverManager<Node>::setupAveragedLoss(const size_t & set) {

  debugger->print("**** Starting SolverManager::setupAveragedLoss()");

  // The loss c*(u^n + u^{n+1})/2 gives (M + dt/2 M_c)(u^{n+1}-u^n)/dt = r(u^n),
  // which assumes a single explicit stage with b = 1
  TEUCHOS_TEST_FOR_EXCEPTION(numstages[set] != 1 || butcher_b[set](0) != 1.0, std::runtime_error,
                             "Error: averaged loss requires a single-stage explicit tableau with b = 1 on the loss set");

  // Weight the element mass of the loss variable by 1 + dt/2*cbar_e/mwt, then rebuild the
  // mass of this set, so the matrix, its diagonal and the matrix-free apply all use
  // M + dt/2 M_c with the full element masses
  assembler->updatePhysicsSet(set);
  assembler->setAveragedLossWeights(set, averaged_loss_var, 0.5*deltat);
  this->buildExplicitMass(set);
  // The rebuild replaced the assembled mass, so impose the fixed DOFs again (after the loss term)
  this->applyExplicitMassConstraints(set);

  averaged_loss_dt = deltat;
  averaged_loss_ready = true;

  if (verbosity >= 10) {
    Teuchos::Array<typename Teuchos::ScalarTraits<ScalarT>::magnitudeType> mnorm(1);
    diagMass[set]->normInf(mnorm);
    if (Comm->getRank() == 0) {
      cout << "***** Averaged loss on set " << setnames[set] << ": max diag(M + dt/2 M_c) = " << mnorm[0] << endl;
    }
  }

  debugger->print("**** Finished SolverManager::setupAveragedLoss()");

}

// ========================================================================================
// The explicit update solves M du = wt*res, where res is zero on fixed DOFs.
// M couples fixed and free DOFs, so du would be nonzero on the fixed DOFs and the
// free DOFs would not be updated with M_II. Store the owned flags for matrixFreePCG, then
// replace the fixed rows and columns of the assembled mass by the identity.
// ========================================================================================

template<class Node>
void SolverManager<Node>::setupExplicitMassConstraints() {
  
  debugger->print("**** Starting SolverManager::setupExplicitMassConstraints()");
  
  for (size_t set=0; set<useBasis.size(); ++set) {
    
    // Flags on the owned map (used by matrixFreePCG)
    auto owned_fixed_host = this->getExplicitFixedFlags(set, linalg->owned_map[set]);
    Kokkos::View<bool*,LA_device> owned_fixed("fixed DOFs on owned map", owned_fixed_host.extent(0));
    GO num_fixed = 0;
    for (size_t k=0; k<owned_fixed_host.extent(0); ++k) {
      if (owned_fixed_host(k)) {
        num_fixed++;
      }
    }
    Kokkos::deep_copy(owned_fixed, owned_fixed_host);
    explicitFixedDOF.push_back(owned_fixed);
    
    // The global count decides whether applyExplicitMassConstraints calls the collective
    // fillComplete, so every rank takes the same branch, including ranks that own no
    // fixed rows (they may still have fixed columns)
    GO global_num_fixed = 0;
    Teuchos::reduceAll<int, GO>(*Comm, Teuchos::REDUCE_SUM, 1, &num_fixed, &global_num_fixed);
    explicitNumFixedDOF.push_back(global_num_fixed);
    
    this->applyExplicitMassConstraints(set);
  }
  
  debugger->print("**** Finished SolverManager::setupExplicitMassConstraints()");
  
}

// ========================================================================================
// Deck data and reduced mesh data only, so every rank throws or none does.
// ========================================================================================

template<class Node>
void SolverManager<Node>::setupExplicitSplit() {

  debugger->print("**** Starting SolverManager::setupExplicitSplit()");

  explicit_cfg = ExplicitSplitConfig();
  explicit_cfg.mass_tol = linalg->linearTOL;
  explicit_cfg.mass_maxit = linalg->maxLinearIters;
  explicitMassInv.clear();
  for (size_t set=0; set<setnames.size(); ++set) {
    ExplicitMassInverse minv;
    if (!assembler->lump_mass) {
      minv.mode = assembler->matrix_free ? ExplicitMassInverse::Mode::MatrixFreePCG :
                  use_custom_PCG ? ExplicitMassInverse::Mode::PCG : ExplicitMassInverse::Mode::L2;
    }
    minv.direct = linalg->context_L2[set]->use_direct;
    minv.tol = explicit_cfg.mass_tol;
    minv.maxit = explicit_cfg.mass_maxit;
    minv.timer = Teuchos::TimeMonitor::getNewCounter("MrHyDE::SolverManager::applyExplicitMassInverse() - " + setnames[set]);
    explicitMassInv.push_back(minv);
  }
  if (assembler->lump_mass && dimension == 3) {
    for (size_t block=0; block<blocknames.size(); ++block) {
      topo_RCP topo = mesh->getCellTopology(blocknames[block]);
      bool edge = false;
      for (size_t set=0; set<physics->types.size(); ++set) {
        for (const string & type : physics->types[set][block]) {
          edge = edge || type.substr(0,5) == "HCURL";
        }
      }
      TEUCHOS_TEST_FOR_EXCEPTION(edge && topo->getBaseKey() != shards::Hexahedron<8>::key, std::runtime_error,
                                 "Error: 'Solver: lump mass: true' with 'fully explicit: true' needs hexahedral elements in 3D "
                                 "(the row-sum lumped edge mass is not consistent on other cells), but block " + blocknames[block] +
                                 " has " + topo->getName() + " elements; use 'use custom PCG: true' or 'matrix free: true' instead.");
    }
  }
  const Teuchos::ParameterList & solver_list = settings->sublist("Solver");
  explicit_cfg.operator_check = solver_list.isParameter("explicit adjoint operator check") &&
                                solver_list.get<bool>("explicit adjoint operator check");
  explicit_cfg.curl_update = solver_list.isParameter("exact B update") && solver_list.get<bool>("exact B update");
  if (explicit_cfg.curl_update) {
    string fail;
    if (dimension != 3) {
      fail += "\n  a 3D mesh (a 2D B has no Piola map, so curl E lies in its space only on affine cells)";
    }
    if (setnames.size() != 2) {
      fail += "\n  exactly two physics sets (E, B)";
    }
    else {
      for (size_t block=0; block<blocknames.size(); ++block) {
        if (!(varlist[0][block].size() == 1 && varlist[0][block][0] == "E" &&
              varlist[1][block].size() == 1 && varlist[1][block][0] == "B")) {
          fail += "\n  set 0 = {E} and set 1 = {B} on block " + blocknames[block];
        }
        const auto & mods = physics->modules[1][block];
        if (!(mods.size() == 1 && mods[0]->label == "maxwell" &&
              !physics->physics_settings[1][block].get<bool>("use leap frog", false))) {
          fail += "\n  the module maxwell alone in physics set " + setnames[1] + ", without 'use leap frog', on block " +
                  blocknames[block];
        }
      }
      if (numstages[1] != 1 || maxnumstages[1] != 1 || BDForder[1] != 1 || std::abs(butcher_A[1](0,0)) > 1.0e-14) {
        fail += "\n  a single explicit stage with 'transient BDF order: 1' in physics set " + setnames[1];
      }
      if (explicitNumFixedDOF[1] > 0) {
        fail += "\n  no Dirichlet condition in physics set " + setnames[1];
      }
      if (averaged_loss && averaged_loss_set == 1) {
        fail += "\n  no averaged loss in physics set " + setnames[1] + " (the exact update has no B mass to add it to)";
      }
    }
    if (assembler->lump_mass) {
      fail += "\n  'Solver: lump mass: false' (the exact update replaces the consistent-mass solve of B)";
    }
    if (!multiscale_manager.is_null() && multiscale_manager->subgridModels.size() > 0) {
      fail += "\n  no subgrid models";
    }
    if (!mesh->use_stk_mesh || settings->get<bool>("enable memory purge", false)) {
      fail += "\n  an STK mesh and 'enable memory purge: false' (C_h is built from the mesh connectivity)";
    }
    TEUCHOS_TEST_FOR_EXCEPTION(!fail.empty(), std::runtime_error,
      "Error: 'Solver: exact B update: true' replaces the B residual and mass solve by B <- B - dt C_h E, "
      "with C_h the discrete curl, which requires:" + fail);
    this->buildExplicitCurl();
  }
  // 'Solver: mass inverse: Chebyshev': a fixed polynomial in D^-1 M replaces the mass solve (chebyshevMassInverse)
  string inverse = solver_list.isParameter("mass inverse") ? solver_list.get<string>("mass inverse") : "solve";
  TEUCHOS_TEST_FOR_EXCEPTION(inverse != "solve" && inverse != "Chebyshev", std::runtime_error,
                             "Error: 'Solver: mass inverse' must be 'solve' or 'Chebyshev', got '" + inverse + "'");
  explicitChebWork = vector<vector<vector_RCP> >(setnames.size());
  if (inverse == "Chebyshev") {
    TEUCHOS_TEST_FOR_EXCEPTION(assembler->lump_mass, std::runtime_error,
                               "Error: 'Solver: mass inverse: Chebyshev' needs 'Solver: lump mass: false'");
    // The same predicate as the mass apply: the sparse database exists only with both flags
    const bool sparse_db = settings->sublist("Solver").get<bool>("use basis database",false) &&
                           settings->sublist("Solver").get<bool>("use mass database",false) &&
                           settings->sublist("Solver").get<bool>("sparse mass format",false);
    TEUCHOS_TEST_FOR_EXCEPTION(sparse_db && !assembler->matrix_free, std::runtime_error,
                               "Error: 'Solver: mass inverse: Chebyshev' with 'Solver: matrix free: false' needs "
                               "'Solver: sparse mass format: false' or 'Solver: use mass database: false' "
                               "(the sparse mass database does not fill the assembled mass)");
    int forced = solver_list.isParameter("Chebyshev degree") ? solver_list.get<int>("Chebyshev degree") : 0;
    const size_t nsets = setnames.size();
    // Element bounds (Wathen 1987) hold for diagMass, which sums the element diagonals
    vector<vector<ScalarT> > elo(nsets), ehi(nsets);
    vector<ScalarT> local(3*nsets), global(3*nsets);
    for (size_t set=0; set<nsets; ++set) {
      bool shared = assembler->getElementMassEigs(set, elo[set], ehi[set]);
      local[3*set] = elo[set].empty() ? -DBL_MAX : -*std::min_element(elo[set].begin(), elo[set].end());
      local[3*set+1] = ehi[set].empty() ? -DBL_MAX : *std::max_element(ehi[set].begin(), ehi[set].end());
      local[3*set+2] = shared ? 1.0 : 0.0;
    }
    Teuchos::reduceAll(*Comm, Teuchos::REDUCE_MAX, (int)local.size(), local.data(), global.data());
    // Elements with an eigenvalue within 10% of an end of the interval, and all elements
    vector<ScalarT> count(2*nsets, 0.0), gcount(2*nsets, 0.0);
    for (size_t set=0; set<nsets; ++set) {
      for (size_t e=0; e<elo[set].size(); ++e) {
        count[2*set] += (ehi[set][e] > 0.9*global[3*set+1] || elo[set][e] < -global[3*set]/0.9) ? 1.0 : 0.0;
      }
      count[2*set+1] = elo[set].size();
    }
    Teuchos::reduceAll(*Comm, Teuchos::REDUCE_SUM, (int)count.size(), count.data(), gcount.data());
    for (size_t set=0; set<nsets; ++set) {
      if (explicit_cfg.curl_update && set == 1) {
        continue;   // B is updated with C_h, not with its mass inverse
      }
      ExplicitMassInverse & minv = explicitMassInv[set];
      minv.mode = ExplicitMassInverse::Mode::Chebyshev;
      minv.lo = -global[3*set];
      minv.hi = global[3*set+1];
      TEUCHOS_TEST_FOR_EXCEPTION(!(minv.lo > 0.0 && minv.hi < DBL_MAX), std::runtime_error,
                                 "Error: the Chebyshev mass inverse of physics set " + setnames[set] +
                                 " needs positive definite element masses, got eig(D_e^-1 M_e) in [" +
                                 std::to_string(minv.lo) + ", " + std::to_string(minv.hi) + "]");
      TEUCHOS_TEST_FOR_EXCEPTION(global[3*set+2] > 0.0, std::runtime_error,
                                 "Error: the Chebyshev mass inverse of physics set " + setnames[set] +
                                 " needs 'Solver: sparse mass format: false' on this mesh: an element has two DOFs "
                                 "that are one global DOF (a periodic direction one element wide)");
      ScalarT bound = (minv.hi - minv.lo)/(minv.hi + minv.lo);
      // D^-1 M = I on every element: degree 1 is exact
      if (minv.hi - minv.lo > 1.0e-12*minv.hi) {
        ScalarT sigma = (minv.hi + minv.lo)/(minv.hi - minv.lo);
        // Below 1e-14 the recurrence's round-off dominates; a tolerance >= 1 asks for degree 1
        ScalarT target = std::min(std::max(minv.tol, (ScalarT)1.0e-14), (ScalarT)1.0);
        minv.degree = forced > 0 ? forced : std::max(1, (int)std::ceil(std::acosh(1.0/target)/std::acosh(sigma)));
        bound = 1.0/std::cosh(minv.degree*std::acosh(sigma));
      }
      // 1/T_k holds in exact arithmetic; the recurrence adds about k unit round-offs
      minv.eps = std::max(bound, 5.0*minv.degree*std::numeric_limits<ScalarT>::epsilon());
      if (minv.degree > 1) {
        explicitChebWork[set] = {linalg->getNewVector(set), linalg->getNewVector(set)};
        if (assembler->matrix_free && linalg->getHaveOverlapped()) {
          explicitChebWork[set].push_back(linalg->getNewOverlappedVector(set));
          explicitChebWork[set].push_back(linalg->getNewOverlappedVector(set));
        }
      }
      if (Comm->getRank() == 0 && (verbosity >= 5 || explicit_cfg.operator_check)) {
        std::ostringstream line;
        line << std::scientific << std::setprecision(10) << "[EXPLICIT-MASS] Chebyshev mass inverse on set "
             << setnames[set] << ": eig(D^-1 M) in [" << minv.lo << ", " << minv.hi << "] from "
             << (long long)gcount[2*set] << " of " << (long long)gcount[2*set+1]
             << " elements (within 10% of an end), degree " << minv.degree << " (" << minv.degree-1
             << " mass applies), relative error <= " << std::setprecision(3) << minv.eps;
        cout << line.str() << endl;
      }
    }
  }
  explicit_cfg.adjoint = (solver_type == "transient" && !postproc.is_null() && this->adjointRequested());

  // The second-order split adds the E-only end terms of its objective at the first and last time step
  string keys;
  if (explicit_split_second_order && !postproc.is_null()) {
    if (postproc->write_frequency != 1) { keys += " write frequency = " + std::to_string(postproc->write_frequency); }
    // compare with the defaults: PostprocessManager::setup has already added both keys to the list
    if (postproc->record_start > -DBL_MAX) { keys += string(keys.empty() ? " " : ", ") + "record start time is set"; }
    if (postproc->record_stop < DBL_MAX) { keys += string(keys.empty() ? " " : ", ") + "record stop time is set"; }
  }
  if (!keys.empty() && !explicit_cfg.adjoint && Comm->getRank() == 0) {
    cout << "MrHyDE WARNING: explicit split second order assumes the objective is recorded at every time step, "
         << "but in Postprocess" << keys << ". The objective then mixes the recorded steps with end terms at the "
         << "first and last time step, and the explicit split adjoint gradient will not match it." << endl;
  }

  if (explicit_cfg.adjoint) {
    string fail;
    if (dimension != 3) {
      fail += "\n  a 3D mesh (the 2D maxwell residual is not scaled by 1/eps)";
    }
    if (setnames.size() != 2) {
      fail += "\n  exactly two physics sets (E, B)";
    }
    else {
      for (size_t block=0; block<blocknames.size(); ++block) {
        if (!(varlist[0][block].size() == 1 && varlist[0][block][0] == "E" &&
              varlist[1][block].size() == 1 && varlist[1][block][0] == "B")) {
          fail += "\n  set 0 = {E} and set 1 = {B} on block " + blocknames[block];
        }
        // The deck's boundary conditions on every block, as the worksets get them (STK meshes only)
        bool neumann = false;
        if (disc->var_bcs.size() > 1) {
          for (const vector<string> & side_bcs : disc->var_bcs[1][block]) {
            neumann = neumann || std::find(side_bcs.begin(), side_bcs.end(), "Neumann") != side_bcs.end();
          }
        }
        if (neumann) {
          fail += "\n  no Neumann (ABC) condition on B (block " + blocknames[block] + ")";
        }
      }
    }
    for (size_t set=0; set<setnames.size(); ++set) {
      if (numstages[set] != 1 || maxnumstages[set] != 1) {
        fail += "\n  a single-stage scheme in physics set " + setnames[set];
      }
      if (BDForder[set] != 1) {
        fail += "\n  'transient BDF order: 1' in physics set " + setnames[set];
      }
      if (std::abs(butcher_A[set](0,0)) > 1.0e-14) {
        fail += "\n  an explicit stage (Butcher A(0,0) = 0) in physics set " + setnames[set];
      }
    }

    explicit_cfg.eps = this->explicitSplitConstant("permittivity", &fail);
    explicit_cfg.mu = this->explicitSplitConstant("permeability", &fail);

    if (params->discretized_param_names.size() != 1) {
      fail += "\n  exactly one discretized parameter (the control), found " +
              std::to_string(params->discretized_param_names.size());
    }
    else {
      const string pname = params->discretized_param_names[0];
      const size_t nfail = fail.size();
      explicit_cfg.control_block = curlControlBlocks(settings->sublist("Functions"), blocknames, pname, &fail);
      const vector<bool> & ctrl = explicit_cfg.control_block;
      if (std::find(ctrl.begin(), ctrl.end(), true) == ctrl.end() && fail.size() == nfail) {
        fail += "\n  'current x/y/z' = curl(" + pname + ")[x/y/z] on at least one block";
      }
    }
    if (params->num_active_params > 0) {
      fail += "\n  no active scalar parameters (the sweep gives them no gradient), found " +
              std::to_string(params->num_active_params);
    }

    // The sweep needs dt M^{-1} as one fixed linear map; an iterative mass solve gives that only to its tolerance
    bool exact_mass = true, l2_mass = false;
    for (size_t set=0; set<explicitMassInv.size(); ++set) {
      if (explicit_cfg.curl_update && set == 1) {
        continue;   // B is updated with C_h, not with its mass inverse
      }
      const ExplicitMassInverse & minv = explicitMassInv[set];
      exact_mass = exact_mass && minv.exactlyLinear();
      l2_mass = l2_mass || minv.mode == ExplicitMassInverse::Mode::L2;
    }
    if (!exact_mass) {
      std::ostringstream tol;
      tol << explicit_cfg.mass_tol;
      fail += "\n  'Solver: linear TOL' <= 1e-12 for the consistent-mass solves, got " + tol.str() +
              " (or 'Solver: lump mass: true')";
    }
    if (l2_mass) {
      fail += "\n  'Solver: use custom PCG: true', 'Solver: matrix free: true' or 'Solver: lump mass: true' (the default mass solve shares "
              "its linear solver with the L2 projection of the initial state)";
    }

    if (!keys.empty()) {
      fail += "\n  the objective recorded at every time step with 'explicit split second order', but in Postprocess" + keys;
    }

    // The sweep differentiates the EM energy of 'integrated control' objectives and the l2reg and curlreg terms
    std::set<string> seen;
    for (const objective & obj : postproc->objectives) {
      if (!seen.insert(obj.name).second) { // one instance per block
        continue;
      }
      if (obj.weight != 0.0 && obj.type != "integrated control") {
        fail += "\n  type 'integrated control' (the EM energy) for every objective with a nonzero weight, but '" +
                obj.name + "' has type '" + obj.type + "'";
      }
      for (const regularization & reg : obj.regularizations) {
        if (reg.type != "integrated" || reg.location != "volume" || (reg.name != "l2reg" && reg.name != "curlreg")) {
          fail += "\n  integrated volume regularizations named l2reg (0.5*|p|^2) or curlreg (0.5*|curl p|^2), not '" +
                  obj.name + "/" + reg.name + "' (type " + reg.type + ", location " + reg.location + ")";
        }
      }
    }

    if (use_checkpointing) {
      if (explicit_cfg.operator_check) {
        fail += "\n  'explicit adjoint operator check: false' under checkpointing "
                "('explicit adjoint operator check' reads the stored forward states)";
      }
      if (!multiscale_manager.is_null() && multiscale_manager->subgridModels.size() > 0) {
        fail += "\n  no subgrid models under checkpointing";
      }
      if (num_checkpoints < 1) {
        fail += "\n  'Analysis: number of checkpoints' >= 1";
      }
    }

    TEUCHOS_TEST_FOR_EXCEPTION(!fail.empty(), std::runtime_error,
      "Error: with 'fully explicit: true', a gradient or Hessian-vector product uses the adjoint of the 3D Maxwell "
      "E/B split, which requires:" + fail);
  }

  debugger->print("**** Finished SolverManager::setupExplicitSplit()");

}

// ========================================================================================
// Host flags marking which local elements of map are fixed (Dirichlet) DOFs of one set.
// isFixedDOF is indexed by the spatial LID on the overlapped map (or the owned map if there
// is none), so each GID is looked up there.
// ========================================================================================

template<class Node>
typename Kokkos::View<bool*,typename Node::device_type>::host_mirror_type
SolverManager<Node>::getExplicitFixedFlags(const size_t & set,
                                           const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > & map) {
  
  auto fixed_host = Kokkos::create_mirror_view(assembler->isFixedDOF[set]);
  Kokkos::deep_copy(fixed_host, assembler->isFixedDOF[set]);
  LO num_phase_dof = disc->getNumPhaseDOFs(set);
  auto fixed_map = linalg->owned_map[set];
  if (linalg->getHaveOverlapped()) {
    fixed_map = linalg->overlapped_map[set];
  }
  
  Kokkos::View<bool*,LA_device> flags("fixed DOF flags", map->getLocalNumElements());
  auto flags_host = Kokkos::create_mirror_view(flags);
  for (size_t k=0; k<flags_host.extent(0); ++k) {
    LO lid = fixed_map->getLocalElement(map->getGlobalElement((LO)k));
    flags_host(k) = lid != Teuchos::OrdinalTraits<LO>::invalid() && fixed_host(lid/num_phase_dof);
  }
  return flags_host;
  
}

// ========================================================================================
// Assembled mass of one set: zero the fixed rows and columns and put ones on the diagonal.
// Collective (fillComplete). Called after every (re)build of the assembled mass.
// ========================================================================================

template<class Node>
void SolverManager<Node>::applyExplicitMassConstraints(const size_t & set) {
  
  debugger->print("**** Starting SolverManager::applyExplicitMassConstraints()");
  
  typedef typename Node::execution_space LA_exec;
  
  if (set < explicitNumFixedDOF.size() && explicitNumFixedDOF[set] > 0 && set < explicitMass.size()) {
    
    matrix_RCP mass = explicitMass[set];
    auto row_map = mass->getRowMap();
    auto col_map = mass->getColMap();
    
    auto col_fixed_host = this->getExplicitFixedFlags(set, col_map);
    Kokkos::View<bool*,LA_device> col_fixed("fixed DOFs on column map", col_fixed_host.extent(0));
    Kokkos::deep_copy(col_fixed, col_fixed_host);
    
    // Column index of the diagonal on fixed rows, -1 on free rows
    auto row_fixed_host = this->getExplicitFixedFlags(set, row_map);
    Kokkos::View<LO*,LA_device> diag_col("diagonal column of fixed rows", row_map->getLocalNumElements());
    auto diag_col_host = Kokkos::create_mirror_view(diag_col);
    for (size_t k=0; k<diag_col_host.extent(0); ++k) {
      diag_col_host(k) = row_fixed_host(k) ? col_map->getLocalElement(row_map->getGlobalElement((LO)k)) : -1;
    }
    Kokkos::deep_copy(diag_col, diag_col_host);
    
    mass->resumeFill();
    auto local_mass = mass->getLocalMatrixDevice();
    auto rowptr = local_mass.graph.row_map;
    auto cols = local_mass.graph.entries;
    auto vals = local_mass.values;
    parallel_for("explicit mass fixed DOFs",
                 RangePolicy<LA_exec>(0,local_mass.numRows()),
                 MRHYDE_LAMBDA (const int row ) {
      bool fixed_row = diag_col(row) >= 0;
      for (size_type j=rowptr(row); j<rowptr(row+1); ++j) {
        if (fixed_row || col_fixed(cols(j))) {
          vals(j) = (cols(j) == diag_col(row)) ? 1.0 : 0.0;
        }
      }
    });
    linalg->fillComplete(explicitMass[set]);
  }
  
  debugger->print("**** Finished SolverManager::applyExplicitMassConstraints()");
  
}


// ========================================================================================
// ========================================================================================

template<class Node>
void SolverManager<Node>::setupDiscretizedParamMass() {

  debugger->print("**** Starting SolverManager::setupDiscretizedParamMass()");
  
  // P is constant, so it is assembled even when the state is matrix free.
  bool compute_matrix = true;
  
  matrix_RCP pmass;
  
  if (compute_matrix) {
    
    paramMass = linalg->getNewParamMatrix();
    // Always assemble on the overlapped parameter graph: getHaveOverlapped() describes the
    // state (false on one rank when fully explicit and matrix free), and the owned
    // parameter matrix has no graph to sum element contributions into.
    pmass = linalg->getNewOverlappedParamMatrix();
    
  }
  
  diagParamMass = linalg->getNewParamVector();
  vector_RCP diagParamMass_over;
  if (linalg->getHaveOverlapped()) {
    diagParamMass_over = linalg->getNewOverlappedParamVector();
  }
  else { // squeeze out memory for single rank demos
    diagParamMass_over = diagParamMass;
  }
  
  param_riesz_blocks = this->resolveParamRieszMetric();
  
  assembler->getParamMass(pmass, diagParamMass_over,
                          param_riesz.l2_weight, param_riesz.semi_weight, param_riesz_blocks,
                          compute_matrix);
  
  if (linalg->getHaveOverlapped()) {
    linalg->exportParamVectorFromOverlapped(diagParamMass, diagParamMass_over);
  }
  if (compute_matrix) {
    linalg->exportParamMatrixFromOverlapped(paramMass, pmass);
  }
  

  if (compute_matrix && !paramMass->isFillComplete()) {
    linalg->fillComplete(paramMass);
  }
  
  if (!param_riesz.file.empty()) {
    linalg->writeMatrixToFile(paramMass, param_riesz.file);
  }
  
  matrix_RCP P;
  if (!this->restrictParamMetric(P)) {
    paramMass = Teuchos::null;
    diagParamMass = Teuchos::null;
    return;
  }
  if (P != paramMass) {
    params->control_blocks_key = this->paramRieszBlocksKey();
    if (explicit_cfg.adjoint) {
      this->checkExplicitControlBlocks();
    }
  }
  
  Teuchos::RCP<MrHyDE_ParamRiesz> riesz;
  size_t dropped_zeros = 0;
  // Only the exact form needs a solver; the diagonal is inverted entrywise.
  if (param_riesz.apply == "exact") {
    matrix_RCP factored = P;
    // The parameter graph spans the whole mesh, so outside the metric's blocks it stores zeros.
    if (param_riesz.drop_zeros) {
      factored = block_prec::detail::filterCopyCrs<Node>(
        *P, P->getRowMap(), P->getColMap(), P->getDomainMap(),
        P->getRangeMap(), block_prec::detail::KeepAllRows(),
        block_prec::detail::DropExactZeros());
      dropped_zeros = P->getGlobalNumEntries() - factored->getGlobalNumEntries();
    }
    riesz = Teuchos::rcp(new MrHyDE_ParamRieszExact(P, param_riesz.solver, factored));
  }
  else if (param_riesz.apply == "iterative") {
    riesz = this->buildIterativeParamRiesz(P);
  }
  
  const vector_RCP D = params->toControl(diagParamMass);
  params->setParamMass(D, riesz);
  
  if (verbosity >= 5 && Comm->getRank() == 0) {
    const auto nblocks_used = std::count(param_riesz_blocks.begin(), param_riesz_blocks.end(), true);
    std::cout << "[RieszMap] P = " << param_riesz.l2_weight << "*M + " << param_riesz.semi_weight
              << "*S over " << nblocks_used << " of " << param_riesz_blocks.size() << " blocks, apply "
              << param_riesz.apply << ", dim " << paramMass->getGlobalNumRows()
              << (P != paramMass ? ", control rows " + std::to_string(P->getGlobalNumRows()) : "")
              << (param_riesz.drop_zeros ? ", -" + std::to_string(dropped_zeros) + " zeros" : "")
              << std::endl;
  }
  
  // The metric keeps what it applies; the full matrix and diagonal are needed only during setup.
  paramMass = Teuchos::null;
  diagParamMass = Teuchos::null;
  
  debugger->print("**** Finished SolverManager::setupDiscretizedParamMass()");
  
}

// ========================================================================================
// Type "regularizer" takes the weights and blocks from the objective's regularization terms.
// ========================================================================================

template<class Node>
vector<bool> SolverManager<Node>::resolveParamRieszMetric() {
  
  TEUCHOS_TEST_FOR_EXCEPTION(param_riesz.type != "mass" && param_riesz.type != "sobolev"
                             && param_riesz.type != "regularizer", std::runtime_error,
                             "Riesz map: type must be mass, sobolev or regularizer");
  TEUCHOS_TEST_FOR_EXCEPTION(param_riesz.apply != "diagonal" && param_riesz.apply != "exact" &&
                             param_riesz.apply != "iterative", std::runtime_error,
                             "Riesz map: apply must be diagonal, exact or iterative");
  TEUCHOS_TEST_FOR_EXCEPTION(param_riesz.apply != "diagonal" && assembler->lump_mass,
                             std::runtime_error,
                             "Riesz map: apply exact/iterative cannot use a lumped mass; unset lump mass");
  if (param_riesz.apply == "iterative") {
    TEUCHOS_TEST_FOR_EXCEPTION(param_riesz.prec != "RefMaxwell" && param_riesz.prec != "Jacobi",
                               std::runtime_error,
                               "Riesz map: iterative preconditioner must be RefMaxwell or Jacobi");
    TEUCHOS_TEST_FOR_EXCEPTION(param_riesz.prec == "RefMaxwell" && param_riesz.xml.empty(),
                               std::runtime_error,
                               "Riesz map: RefMaxwell needs Iterative Settings -> xml param file");
    TEUCHOS_TEST_FOR_EXCEPTION(param_riesz.prec == "RefMaxwell" &&
                               (params->num_discretized_params != 1 ||
                                params->discretized_param_basis_types[params->discretized_param_usebasis[0]].substr(0,5) != "HCURL"),
                               std::runtime_error,
                               "Riesz map: RefMaxwell needs exactly one HCURL discretized parameter");
  }
  
  vector<bool> include_block(blocknames.size(), false);

  const std::string ptype = params->discretized_param_basis_types[params->discretized_param_usebasis[0]];
  const std::string semi_op = seminormOpForBasis(ptype);

  if (param_riesz.type == "regularizer") {

    param_riesz.l2_weight = 0.0;
    param_riesz.semi_weight = 0.0;
    std::set<string> l2_terms, semi_terms;
    std::map<std::pair<string,ScalarT>, vector<bool> > term_blocks;

    // The objective is instantiated once per block, so each term is seen once per
    // block it lives on and only its first instance contributes a weight.
    for (size_t r=0; r<postproc->objectives.size(); ++r) {
      for (size_t k=0; k<postproc->objectives[r].regularizations.size(); ++k) {
        const regularization & reg = postproc->objectives[r].regularizations[k];
        if (reg.type != "integrated" || reg.weight == 0.0 || reg.location != "volume") {
          continue;
        }
        const string key = postproc->objectives[r].name + "/" + reg.name;
        term_blocks[{key, reg.weight}].resize(blocknames.size(), false);
        term_blocks[{key, reg.weight}][reg.block] = true;
        include_block[reg.block] = true;
        // Classify by the control basis's natural derivative, not a hardcoded operator.
        // Match op( at a token boundary so e.g. scurl( does not count as curl(.
        auto identChar = [](char c) {
          return (c>='a'&&c<='z') || (c>='A'&&c<='Z') || (c>='0'&&c<='9') || c=='_';
        };
        // Functions helpers resolve per block as in the function managers; append each one used.
        std::map<string,string> helpers;
        if (settings->isSublist("Functions")) {
          const Teuchos::ParameterList & flist = settings->sublist("Functions");
          for (int pass = 0; pass < 2; ++pass) {
            for (auto it = flist.begin(); it != flist.end(); ++it) {
              const bool sub = flist.isSublist(it->first);
              if (pass == 0 && !sub && flist.entry(it).isType<string>()) {
                helpers[it->first] = flist.entry(it).getValue<string>(nullptr);
              }
              if (pass == 1 && sub && it->first.find(blocknames[reg.block]) != string::npos) {
                const Teuchos::ParameterList & blist = flist.sublist(it->first);
                for (auto jt = blist.begin(); jt != blist.end(); ++jt) {
                  if (blist.entry(jt).isType<string>()) {
                    helpers[jt->first] = blist.entry(jt).getValue<string>(nullptr);
                  }
                }
              }
            }
          }
        }
        std::string f = reg.function;
        std::set<string> expanded;
        for (size_t p = 0; p < f.size(); ) {
          if (!identChar(f[p])) { ++p; continue; }
          size_t q = p;
          while (q < f.size() && identChar(f[q])) { ++q; }
          auto h = helpers.find(f.substr(p, q-p));
          if (h != helpers.end() && expanded.insert(h->first).second) { f += ";" + h->second; }
          p = q;
        }
        f.erase(std::remove_if(f.begin(), f.end(), ::isspace), f.end());
        auto hasToken = [&](const std::string & s, const std::string & tok) {
          for (size_t p = s.find(tok); p != std::string::npos; p = s.find(tok, p+1)) {
            const size_t q = p + tok.size();
            if ((p == 0 || !identChar(s[p-1])) && (q == s.size() || !identChar(s[q]))) { return true; }
          }
          return false;
        };
        auto hasOpCall = [&](const std::string & op) {
          const std::string tok = op + "(";
          for (size_t p = f.find(tok); p != std::string::npos; p = f.find(tok, p+1)) {
            if (p == 0 || !identChar(f[p-1])) { return true; }
          }
          return false;
        };
        const bool has_semi = !semi_op.empty() && hasOpCall(semi_op);
        for (const std::string other : {"curl", "grad", "div"}) {
          TEUCHOS_TEST_FOR_EXCEPTION(other != semi_op && hasOpCall(other),
            std::runtime_error, "Riesz map: regularizer term '" + key + "' uses " + other +
            "() but a " + ptype + " control has no such seminorm; use type = sobolev");
        }
        // An l2 part is a control name left once every derivative call of it is removed.
        std::string bare = f;
        bool has_l2 = false;
        for (const string & name : params->discretized_param_names) {
          for (const std::string op : {"curl", "grad", "div"}) {
            const std::string call = op + "(" + name + ")";
            for (size_t p = bare.find(call); p != std::string::npos; p = bare.find(call, p)) {
              bare.erase(p, call.size());
            }
          }
        }
        for (const string & name : params->discretized_param_names) {
          has_l2 = has_l2 || hasToken(bare, name);
        }
        TEUCHOS_TEST_FOR_EXCEPTION(has_semi && has_l2, std::runtime_error,
          "Riesz map: regularizer term '" + key + "' mixes an l2 part and a " + semi_op +
          "() part; split it into two terms or use type = sobolev");
        if (has_semi) {
          if (semi_terms.insert(key).second) { param_riesz.semi_weight += reg.weight; }
        }
        else {
          if (l2_terms.insert(key).second) { param_riesz.l2_weight += reg.weight; }
        }
      }
    }
    
    TEUCHOS_TEST_FOR_EXCEPTION(l2_terms.empty() && semi_terms.empty(), std::runtime_error,
                               "Riesz map: type = regularizer found no nonzero volume regularization");
    for (auto it=term_blocks.begin(); it!=term_blocks.end(); ++it) {
      TEUCHOS_TEST_FOR_EXCEPTION(it->second != include_block, std::runtime_error,
                                 "Riesz map: regularizer needs every term on the same blocks with one weight");
    }

  }
  else {
    
    if (param_riesz.type == "mass") { // the l2 piece alone
      param_riesz.semi_weight = 0.0;
    }
    if (param_riesz.blocks.empty()) { // the parameter field's own domain
      include_block.assign(blocknames.size(), true);
    }
    else {
      include_block = matchNamedBlocks(param_riesz.blocks, blocknames,
                                       "Error: Parameter Riesz map -> blocks");
    }
    
  }
  
  // The seminorm needs a derivative the control basis supports.
  TEUCHOS_TEST_FOR_EXCEPTION(param_riesz.semi_weight != 0.0 && semi_op.empty(), std::runtime_error,
                             "Riesz map: no Sobolev seminorm for basis '" + ptype + "'; use type = mass");
  // The classification keys on the first parameter, so a seminorm metric is single-field.
  TEUCHOS_TEST_FOR_EXCEPTION(param_riesz.semi_weight != 0.0 && params->num_discretized_params != 1,
                             std::runtime_error,
                             "Riesz map: a seminorm metric supports a single discretized parameter");
  // The seminorm annihilates its own kernel, so it is singular without the l2 term.
  TEUCHOS_TEST_FOR_EXCEPTION(param_riesz.l2_weight == 0.0 && param_riesz.semi_weight != 0.0,
                             std::runtime_error,
                             "Riesz map: a seminorm with l2 weight 0 is singular");
  TEUCHOS_TEST_FOR_EXCEPTION(assembler->lump_mass && param_riesz.semi_weight != 0.0,
                             std::runtime_error,
                             "Riesz map: a seminorm cannot be lumped; unset lump mass");

  return include_block;
}

// ========================================================================================
// Type "regularizer" takes its blocks from the objectives that hold its terms.
// ========================================================================================

template<class Node>
string SolverManager<Node>::paramRieszBlocksKey() const {
  if (param_riesz.type != "regularizer") {
    return "'Solver: Parameter Riesz map: blocks'";
  }
  std::set<string> names;
  for (size_t r=0; r<postproc->objectives.size(); ++r) {
    for (const regularization & reg : postproc->objectives[r].regularizations) {
      if (reg.type == "integrated" && reg.weight != 0.0 && reg.location == "volume") {
        names.insert(postproc->objectives[r].name);
      }
    }
  }
  string key;
  for (const string & name : names) {
    key += (key.empty() ? "" : " and ") + ("'Postprocess: Objective functions: " + name + ": blocks'");
  }
  return key;
}

// ========================================================================================
// Deck data only, so every rank throws or none does.
// ========================================================================================

template<class Node>
void SolverManager<Node>::checkExplicitControlBlocks() const {
  string fail;
  if (params->discretized_param_names.size() == 1) {
    const string pname = params->discretized_param_names[0];
    const vector<bool> & control = explicit_cfg.control_block;
    for (size_t block=0; block<blocknames.size(); ++block) {
      if (control[block] && !param_riesz_blocks[block]) {
        fail += "\n  " + blocknames[block] + ": current = curl(" + pname + ")";
      }
    }
  }
  for (size_t r=0; r<postproc->objectives.size(); ++r) {
    for (const regularization & reg : postproc->objectives[r].regularizations) {
      if (reg.type == "integrated" && reg.weight != 0.0 && reg.location == "volume" && !param_riesz_blocks[reg.block]) {
        fail += "\n  " + blocknames[reg.block] + ": regularization " + postproc->objectives[r].name + "/" + reg.name;
      }
    }
  }
  TEUCHOS_TEST_FOR_EXCEPTION(!fail.empty(), std::runtime_error,
    "Error: the control lives on the Riesz map's blocks only, but the explicit split adjoint's gradient is "
    "nonzero on these other blocks; list them in " + this->paramRieszBlocksKey() + ":" + fail);
}

//========================================================================
//========================================================================

template<class Node>
void SolverManager<Node>::setButcherTableau(const vector<string> & tableau, const int & set) {

  
  auto myTableau = tableau[set];
  
  Kokkos::View<ScalarT**,HostDevice> tmp_butcher_A;
  Kokkos::View<ScalarT*,HostDevice> tmp_butcher_b, tmp_butcher_c;
  
  // only filling in the non-zero entries
  
  if (myTableau == "BWE" || myTableau == "DIRK-1,1") {
    tmp_butcher_A = Kokkos::View<ScalarT**,HostDevice>("butcher_A",1,1);
    tmp_butcher_A(0,0) = 1.0;
    tmp_butcher_b = Kokkos::View<ScalarT*,HostDevice>("butcher_b",1);
    tmp_butcher_b(0) = 1.0;
    tmp_butcher_c = Kokkos::View<ScalarT*,HostDevice>("butcher_c",1);
    tmp_butcher_c(0) = 1.0;
  }
  else if (myTableau == "FWE") {
    tmp_butcher_A = Kokkos::View<ScalarT**,HostDevice>("butcher_A",1,1);
    tmp_butcher_b = Kokkos::View<ScalarT*,HostDevice>("butcher_b",1);
    tmp_butcher_b(0) = 1.0;
    tmp_butcher_c = Kokkos::View<ScalarT*,HostDevice>("butcher_c",1);
  }
  else if (myTableau == "FWE-midpoint") { // forward Euler with the stage (source) time at t_n + dt/2
    tmp_butcher_A = Kokkos::View<ScalarT**,HostDevice>("butcher_A",1,1);
    tmp_butcher_b = Kokkos::View<ScalarT*,HostDevice>("butcher_b",1);
    tmp_butcher_b(0) = 1.0;
    tmp_butcher_c = Kokkos::View<ScalarT*,HostDevice>("butcher_c",1);
    tmp_butcher_c(0) = 0.5;
  }
  else if (myTableau == "CN") {
    tmp_butcher_A = Kokkos::View<ScalarT**,HostDevice>("tmp_butcher_A",2,2);
    tmp_butcher_A(1,0) = 0.5;
    tmp_butcher_A(1,1) = 0.5;
    tmp_butcher_b = Kokkos::View<ScalarT*,HostDevice>("tmp_butcher_b",2);
    tmp_butcher_b(0) = 0.5;
    tmp_butcher_b(1) = 0.5;
    tmp_butcher_c = Kokkos::View<ScalarT*,HostDevice>("tmp_butcher_c",2);
    tmp_butcher_c(1) = 1.0;
  }
  else if (myTableau == "SSPRK-3,3") {
    tmp_butcher_A = Kokkos::View<ScalarT**,HostDevice>("tmp_butcher_A",3,3);
    tmp_butcher_A(1,0) = 1.0;
    tmp_butcher_A(2,0) = 0.25;
    tmp_butcher_A(2,1) = 0.25;
    tmp_butcher_b = Kokkos::View<ScalarT*,HostDevice>("tmp_butcher_b",3);
    tmp_butcher_b(0) = 1.0/6.0;
    tmp_butcher_b(1) = 1.0/6.0;
    tmp_butcher_b(2) = 2.0/3.0;
    tmp_butcher_c = Kokkos::View<ScalarT*,HostDevice>("tmp_butcher_c",3);
    tmp_butcher_c(1) = 1.0;
    tmp_butcher_c(2) = 1.0/2.0;
  }
  else if (myTableau == "RK-4,4") { // Classical RK4
    tmp_butcher_A = Kokkos::View<ScalarT**,HostDevice>("tmp_butcher_A",4,4);
    tmp_butcher_A(1,0) = 0.5;
    tmp_butcher_A(2,1) = 0.5;
    tmp_butcher_A(3,2) = 1.0;
    tmp_butcher_b = Kokkos::View<ScalarT*,HostDevice>("tmp_butcher_b",4);
    tmp_butcher_b(0) = 1.0/6.0;
    tmp_butcher_b(1) = 1.0/3.0;
    tmp_butcher_b(2) = 1.0/3.0;
    tmp_butcher_b(3) = 1.0/6.0;
    tmp_butcher_c = Kokkos::View<ScalarT*,HostDevice>("tmp_butcher_c",4);
    tmp_butcher_c(1) = 1.0/2.0;
    tmp_butcher_c(2) = 1.0/2.0;
    tmp_butcher_c(3) = 1.0;
  }
  else if (myTableau == "DIRK-1,2") {
    tmp_butcher_A = Kokkos::View<ScalarT**,HostDevice>("tmp_butcher_A",1,1);
    tmp_butcher_A(0,0) = 0.5;
    tmp_butcher_b = Kokkos::View<ScalarT*,HostDevice>("tmp_butcher_b",1);
    tmp_butcher_b(0) = 1.0;
    tmp_butcher_c = Kokkos::View<ScalarT*,HostDevice>("tmp_butcher_c",1);
    tmp_butcher_c(0) = 0.5;
  }
  else if (myTableau == "DIRK-2,2") { // 2-stage, 2nd order
    tmp_butcher_A = Kokkos::View<ScalarT**,HostDevice>("tmp_butcher_A",2,2);
    tmp_butcher_A(0,0) = 1.0/4.0;
    tmp_butcher_A(1,0) = 1.0/2.0;
    tmp_butcher_A(1,1) = 1.0/4.0;
    tmp_butcher_b = Kokkos::View<ScalarT*,HostDevice>("tmp_butcher_b",2);
    tmp_butcher_b(0) = 1.0/2.0;
    tmp_butcher_b(1) = 1.0/2.0;
    tmp_butcher_c = Kokkos::View<ScalarT*,HostDevice>("tmp_butcher_c",2);
    tmp_butcher_c(0) = 1.0/4.0;
    tmp_butcher_c(1) = 3.0/4.0;
  }
  else if (myTableau == "DIRK-2,3") { // 2-stage, 3rd order
    tmp_butcher_A = Kokkos::View<ScalarT**,HostDevice>("tmp_butcher_A",2,2);
    tmp_butcher_A(0,0) = 1.0/2.0 + std::sqrt(3)/6.0;
    tmp_butcher_A(1,0) = -std::sqrt(3)/3.0;
    tmp_butcher_A(1,1) = 1.0/2.0  + std::sqrt(3)/6.0;
    tmp_butcher_b = Kokkos::View<ScalarT*,HostDevice>("tmp_butcher_b",2);
    tmp_butcher_b(0) = 1.0/2.0;
    tmp_butcher_b(1) = 1.0/2.0;
    tmp_butcher_c = Kokkos::View<ScalarT*,HostDevice>("tmp_butcher_c",2);
    tmp_butcher_c(0) = 1.0/2.0 + std::sqrt(3)/6.0;;
    tmp_butcher_c(1) = 1.0/2.0 - std::sqrt(3)/6.0;;
  }
  else if (myTableau == "DIRK-3,3") { // 3-stage, 3rd order
    ScalarT p = 0.4358665215;
    tmp_butcher_A = Kokkos::View<ScalarT**,HostDevice>("tmp_butcher_A",3,3);
    tmp_butcher_A(0,0) = p;
    tmp_butcher_A(1,0) = (1.0-p)/2.0;
    tmp_butcher_A(1,1) = p;
    tmp_butcher_A(2,0) = -3.0*p*p/2.0+4.0*p-1.0/4.0;
    tmp_butcher_A(2,1) = 3.0*p*p/2.0 - 5.0*p + 5.0/4.0;
    tmp_butcher_A(2,2) = p;
    tmp_butcher_b = Kokkos::View<ScalarT*,HostDevice>("tmp_butcher_b",3);
    tmp_butcher_b(0) = -3.0*p*p/2.0+4.0*p-1.0/4.0;
    tmp_butcher_b(1) = 3.0*p*p/2.0-5.0*p+5.0/4.0;
    tmp_butcher_b(2) = p;
    tmp_butcher_c = Kokkos::View<ScalarT*,HostDevice>("tmp_butcher_c",3);
    tmp_butcher_c(0) = p;
    tmp_butcher_c(1) = (1.0+p)/2.0;
    tmp_butcher_c(2) = 1.0;
  }
  else if (myTableau == "leap-frog") { // Leap-frog for Maxwells
    tmp_butcher_A = Kokkos::View<ScalarT**,HostDevice>("tmp_butcher_A",2,2);
    tmp_butcher_A(1,0) = 1.0;
    tmp_butcher_b = Kokkos::View<ScalarT*,HostDevice>("tmp_butcher_b",2);
    tmp_butcher_b(0) = 1.0;
    tmp_butcher_b(1) = 1.0;
    tmp_butcher_c = Kokkos::View<ScalarT*,HostDevice>("tmp_butcher_c",2);
    tmp_butcher_c(0) = 0.0;
    tmp_butcher_c(1) = 0.0;
  }
  else if (myTableau == "custom") {
    
    string delimiter = ", ";
    string line_delimiter = "; ";
    size_t pos = 0;
    string b_A = settings->sublist("Solver").get<string>("transient Butcher A","1.0");
    string b_b = settings->sublist("Solver").get<string>("transient Butcher b","1.0");
    string b_c = settings->sublist("Solver").get<string>("transient Butcher c","1.0");
    vector<vector<double>> A_vals;
    if (b_A.find(delimiter) == string::npos) {
      vector<double> row;
      row.push_back(std::stod(b_A));
      A_vals.push_back(row);
    }
    else {
      string token;
      size_t linepos = 0;
      vector<string> lines;
      while ((linepos = b_A.find(line_delimiter)) != string::npos) {
        string line = b_A.substr(0,linepos);
        lines.push_back(line);
        b_A.erase(0, linepos + line_delimiter.length());
      }
      lines.push_back(b_A);
      for (size_t k=0; k<lines.size(); k++) {
        string line = lines[k];
        vector<double> row;
        while ((pos = line.find(delimiter)) != string::npos) {
          token = line.substr(0, pos);
          row.push_back(std::stod(token));
          line.erase(0, pos + delimiter.length());
        }
        row.push_back(std::stod(line));
        A_vals.push_back(row);
      }
    }
    // Make sure A is square
    size_t A_nrows = A_vals.size();
    for (size_t i=0; i<A_nrows; i++) {
      if (A_vals[i].size() != A_nrows) {
        TEUCHOS_TEST_FOR_EXCEPTION(true,std::runtime_error,"Error: custom Butcher A is not a square matrix");
      }
    }
    
    vector<double> b_vals;
    if (b_b.find(delimiter) == string::npos) {
      b_vals.push_back(std::stod(b_b));
    }
    else {
      string token;
      while ((pos = b_b.find(delimiter)) != string::npos) {
        token = b_b.substr(0, pos);
        b_vals.push_back(std::stod(token));
        b_b.erase(0, pos + delimiter.length());
      }
      b_vals.push_back(std::stod(b_b));
    }
    
    // Make sure size of b matches A
    if (b_vals.size() != A_nrows) {
      TEUCHOS_TEST_FOR_EXCEPTION(true,std::runtime_error,"Error: custom Butcher b does not match size of A");
    }
    
    vector<double> c_vals;
    if (b_c.find(delimiter) == string::npos) {
      c_vals.push_back(std::stod(b_c));
    }
    else {
      string token;
      while ((pos = b_c.find(delimiter)) != string::npos) {
        token = b_c.substr(0, pos);
        c_vals.push_back(std::stod(token));
        b_c.erase(0, pos + delimiter.length());
      }
      c_vals.push_back(std::stod(b_c));
    }
    
    // Make sure size of c matches A
    if (c_vals.size() != A_nrows) {
      TEUCHOS_TEST_FOR_EXCEPTION(true,std::runtime_error,"Error: custom Butcher c does not match size of A");
    }
    
    // Create the views
    tmp_butcher_A = Kokkos::View<ScalarT**,HostDevice>("tmp_butcher_A",A_nrows,A_nrows);
    tmp_butcher_b = Kokkos::View<ScalarT*,HostDevice>("tmp_butcher_b",A_nrows);
    tmp_butcher_c = Kokkos::View<ScalarT*,HostDevice>("tmp_butcher_c",A_nrows);
    for (size_t i=0; i<A_nrows; i++) {
      for (size_t j=0; j<A_nrows; j++) {
        tmp_butcher_A(i,j) = A_vals[i][j];
      }
      tmp_butcher_b(i) = b_vals[i];
      tmp_butcher_c(i) = c_vals[i];
    }
    
  }
  else {
    TEUCHOS_TEST_FOR_EXCEPTION(true,std::runtime_error,"Error: unrecognized Butcher tableau:" + tableau[set]);
  }
  Kokkos::View<ScalarT**,AssemblyDevice> dev_butcher_A("butcher_A on device",tmp_butcher_A.extent(0),tmp_butcher_A.extent(1));
  Kokkos::View<ScalarT*,AssemblyDevice> dev_butcher_b("butcher_b on device",tmp_butcher_b.extent(0));
  Kokkos::View<ScalarT*,AssemblyDevice> dev_butcher_c("butcher_c on device",tmp_butcher_c.extent(0));
  
  auto tmp2_butcher_A = Kokkos::create_mirror_view(dev_butcher_A);
  auto tmp2_butcher_b = Kokkos::create_mirror_view(dev_butcher_b);
  auto tmp2_butcher_c = Kokkos::create_mirror_view(dev_butcher_c);
  
  Kokkos::deep_copy(tmp2_butcher_A, tmp_butcher_A);
  Kokkos::deep_copy(tmp2_butcher_b, tmp_butcher_b);
  Kokkos::deep_copy(tmp2_butcher_c, tmp_butcher_c);
  
  Kokkos::deep_copy(dev_butcher_A, tmp_butcher_A);
  Kokkos::deep_copy(dev_butcher_b, tmp_butcher_b);
  Kokkos::deep_copy(dev_butcher_c, tmp_butcher_c);
  
  int newnumstages = tmp_butcher_A.extent(0);
  
  maxnumstages[set] = std::max(numstages[set],newnumstages);
  numstages[set] = newnumstages;
  
  for (size_t block=0; block<assembler->groups.size(); ++block) {
    assembler->setWorksetButcher(set, block, dev_butcher_A, dev_butcher_b, dev_butcher_c);
  }
  
  if (butcher_A.size() > set) {
    butcher_A[set] = tmp_butcher_A;
    butcher_b[set] = tmp_butcher_b;
    butcher_c[set] = tmp_butcher_c;
  }
  else {
    butcher_A.push_back(tmp_butcher_A);
    butcher_b.push_back(tmp_butcher_b);
    butcher_c.push_back(tmp_butcher_c);
  }
  
}

// ========================================================================================
// ========================================================================================

template<class Node>
void SolverManager<Node>::setBackwardDifference(const vector<int> & order, const int & set) { // using order as an input to allow for dynamic changes
  
  
  Kokkos::View<ScalarT*,AssemblyDevice> dev_BDF_wts;
  Kokkos::View<ScalarT*,HostDevice> tmp_BDF_wts;
  
  // Note that these do not include 1/deltat (added in wkset)
  // Not going to work properly for adaptive time stepping if BDForder>1
  
  auto myOrder = order[set];
  
  if (isTransient) {
    
    if (myOrder == 1) {
      tmp_BDF_wts = Kokkos::View<ScalarT*,HostDevice>("tmp_BDF weights to compute u_dot",2);
      tmp_BDF_wts(0) = 1.0;
      tmp_BDF_wts(1) = -1.0;
    }
    else if (myOrder == 2) {
      tmp_BDF_wts = Kokkos::View<ScalarT*,HostDevice>("tmp_BDF weights to compute u_dot",3);
      tmp_BDF_wts(0) = 1.5;
      tmp_BDF_wts(1) = -2.0;
      tmp_BDF_wts(2) = 0.5;
    }
    else if (myOrder == 3) {
      tmp_BDF_wts = Kokkos::View<ScalarT*,HostDevice>("tmp_BDF weights to compute u_dot",4);
      tmp_BDF_wts(0) = 11.0/6.0;
      tmp_BDF_wts(1) = -3.0;
      tmp_BDF_wts(2) = 1.5;
      tmp_BDF_wts(3) = -1.0/3.0;
    }
    else if (myOrder == 4) {
      tmp_BDF_wts = Kokkos::View<ScalarT*,HostDevice>("tmp_BDF weights to compute u_dot",5);
      tmp_BDF_wts(0) = 25.0/12.0;
      tmp_BDF_wts(1) = -4.0;
      tmp_BDF_wts(2) = 3.0;
      tmp_BDF_wts(3) = -4.0/3.0;
      tmp_BDF_wts(4) = 1.0/4.0;
    }
    else if (myOrder == 5) {
      tmp_BDF_wts = Kokkos::View<ScalarT*,HostDevice>("tmp_BDF weights to compute u_dot",6);
      tmp_BDF_wts(0) = 137.0/60.0;
      tmp_BDF_wts(1) = -5.0;
      tmp_BDF_wts(2) = 5.0;
      tmp_BDF_wts(3) = -10.0/3.0;
      tmp_BDF_wts(4) = 75.0/60.0;
      tmp_BDF_wts(5) = -1.0/5.0;
    }
    else if (myOrder == 6) {
      tmp_BDF_wts = Kokkos::View<ScalarT*,HostDevice>("tmp_BDF weights to compute u_dot",7);
      tmp_BDF_wts(0) = 147.0/60.0;
      tmp_BDF_wts(1) = -6.0;
      tmp_BDF_wts(2) = 15.0/2.0;
      tmp_BDF_wts(3) = -20.0/3.0;
      tmp_BDF_wts(4) = 225.0/60.0;
      tmp_BDF_wts(5) = -72.0/60.0;
      tmp_BDF_wts(6) = 1.0/6.0;
    }
    
    int newnumsteps = tmp_BDF_wts.extent(0)-1;
    
    maxnumsteps[set] = std::max(maxnumsteps[set],newnumsteps);
    numsteps[set] = newnumsteps;
    
  }
  else { // for steady state solves, u_dot = 0.0*u
    tmp_BDF_wts = Kokkos::View<ScalarT*,HostDevice>("tmp_BDF weights to compute u_dot",1);
    tmp_BDF_wts(0) = 1.0;
    numsteps[set] = 1;
    maxnumsteps[set] = 1;
  }
  
  dev_BDF_wts = Kokkos::View<ScalarT*,AssemblyDevice>("BDF weights on device",tmp_BDF_wts.extent(0));
  Kokkos::deep_copy(dev_BDF_wts, tmp_BDF_wts);
  
  for (size_t block=0; block<assembler->groups.size(); ++block) {
    assembler->setWorksetBDF(set, block, dev_BDF_wts);
  } // end loop blocks
  
  if (BDF_wts.size() > set) {
    BDF_wts[set] = tmp_BDF_wts;
  }
  else {
    BDF_wts.push_back(tmp_BDF_wts);
  }
}

/////////////////////////////////////////////////////////////////////////////
// Worksets
/////////////////////////////////////////////////////////////////////////////

template<class Node>
void SolverManager<Node>::finalizeWorkset() {
  
  debugger->print("**** Starting SolverManager::finalizeWorkset ...");
  
  this->finalizeWorkset(assembler->wkset, params->paramvals_KV, params->paramdot_KV);
#ifndef MrHyDE_NO_AD
  this->finalizeWorkset(assembler->wkset_AD, params->paramvals_KVAD, params->paramdot_KVAD);
  this->finalizeWorkset(assembler->wkset_AD2, params->paramvals_KVAD2, params->paramdot_KVAD2);
  this->finalizeWorkset(assembler->wkset_AD4, params->paramvals_KVAD4, params->paramdot_KVAD4);
  this->finalizeWorkset(assembler->wkset_AD8, params->paramvals_KVAD8, params->paramdot_KVAD8);
  this->finalizeWorkset(assembler->wkset_AD16, params->paramvals_KVAD16, params->paramdot_KVAD16);
  this->finalizeWorkset(assembler->wkset_AD18, params->paramvals_KVAD18, params->paramdot_KVAD18);
  this->finalizeWorkset(assembler->wkset_AD24, params->paramvals_KVAD24, params->paramdot_KVAD24);
  this->finalizeWorkset(assembler->wkset_AD32, params->paramvals_KVAD32, params->paramdot_KVAD32);
#endif
  
  debugger->print("**** Finished SolverManager::finalizeWorkset");
  
  
}

template<class Node>
template<class EvalT>
void SolverManager<Node>::finalizeWorkset(vector<Teuchos::RCP<Workset<EvalT> > > & wkset,
                                          Kokkos::View<EvalT**,AssemblyDevice> paramvals_KV,
                                          Kokkos::View<EvalT**,AssemblyDevice> paramdot_KV) {

  // Determine the offsets for each set as a Kokkos View
  for (size_t block=0; block<wkset.size(); ++block) {
    if (wkset[block]->isInitialized) {
      for (size_t set=0; set<physics->set_names.size(); set++) {
        vector<vector<int> > voffsets = disc->offsets[set][block];
        size_t maxoff = 0;
        for (size_t i=0; i<voffsets.size(); i++) {
          if (voffsets[i].size() > maxoff) {
            maxoff = voffsets[i].size();
          }
        }
        
        Kokkos::View<int**,AssemblyDevice> offsets_view("offsets on assembly device",voffsets.size(),maxoff);
        auto host_offsets = Kokkos::create_mirror_view(offsets_view);
        for (size_t i=0; i<voffsets.size(); i++) {
          for (size_t j=0; j<voffsets[i].size(); j++) {
            host_offsets(i,j) = voffsets[i][j];
          }
        }
        Kokkos::deep_copy(offsets_view,host_offsets);
        wkset[block]->set_offsets.push_back(offsets_view);
        if (set == 0) {
          wkset[block]->offsets = offsets_view;
        }

      }
      
      if (mesh->getPhaseDimension() > 0) {
        for (size_t set=0; set<physics->set_names.size(); set++) {
          vector<vector<int> > voffsets = disc->phase_offsets[set][0];
          size_t maxoff = 0;
          for (size_t i=0; i<voffsets.size(); i++) {
            if (voffsets[i].size() > maxoff) {
              maxoff = voffsets[i].size();
            }
          }
          Kokkos::View<int**,AssemblyDevice> offsets_view("offsets on assembly device",voffsets.size(),maxoff);
          auto host_offsets = Kokkos::create_mirror_view(offsets_view);
          for (size_t i=0; i<voffsets.size(); i++) {
            for (size_t j=0; j<voffsets[i].size(); j++) {
              host_offsets(i,j) = voffsets[i][j];
            }
          }
          Kokkos::deep_copy(offsets_view,host_offsets);
          wkset[block]->phase_set_offsets.push_back(offsets_view);
          if (set == 0) {
            wkset[block]->phase_offsets = offsets_view;
          }

        }
      }
    }
  }
  
  for (size_t block=0; block<wkset.size(); ++block) {
    if (wkset[block]->isInitialized) {
      
      vector<vector<int> > block_useBasis;
      vector<vector<string> > block_varlist;
      
      for (size_t set=0; set<useBasis.size(); ++set) {
        block_useBasis.push_back(useBasis[set][block]);
        block_varlist.push_back(varlist[set][block]);
      }
      wkset[block]->set_usebasis = block_useBasis;
      wkset[block]->set_varlist = block_varlist;
      wkset[block]->usebasis = block_useBasis[0];
      wkset[block]->varlist = block_varlist[0];
      
      if (mesh->getPhaseDimension() > 0) {
        vector<vector<int> > block_useBasis;
        vector<vector<string> > block_varlist;
        for (size_t set=0; set<phase_useBasis.size(); ++set) {
          block_useBasis.push_back(phase_useBasis[set][0]);
          block_varlist.push_back(varlist[set][0]);
        }
        wkset[block]->phase_set_usebasis = block_useBasis;
        wkset[block]->phase_set_varlist = block_varlist;
        wkset[block]->phase_usebasis = block_useBasis[0];
        wkset[block]->phase_varlist = block_varlist[0];
        
      }
    }
  }
  
  for (size_t block=0; block<wkset.size(); ++block) {
    if (wkset[block]->isInitialized) {
      // set defaults for time integration params since these
      // won't get set if the total number of sets is 1
      wkset[block]->butcher_A = wkset[block]->set_butcher_A[0];
      wkset[block]->butcher_b = wkset[block]->set_butcher_b[0];
      wkset[block]->butcher_c = wkset[block]->set_butcher_c[0];
      wkset[block]->BDF_wts = wkset[block]->set_BDF_wts[0];
      // update workset for first physics set
      wkset[block]->updatePhysicsSet(0);

    }
  }
  
  // Parameters do not depend on physics sets
  for (size_t block=0; block<wkset.size(); ++block) {
    if (wkset[block]->isInitialized) {
      size_t maxpoff = 0;
      for (size_t i=0; i<params->paramoffsets.size(); i++) {
        if (params->paramoffsets[i].size() > maxpoff) {
          maxpoff = params->paramoffsets[i].size();
        }
      }
      
      Kokkos::View<int**,AssemblyDevice> poffsets_view("param offsets on assembly device",params->paramoffsets.size(),maxpoff);
      auto host_poffsets = Kokkos::create_mirror_view(poffsets_view);
      for (size_t i=0; i<params->paramoffsets.size(); i++) {
        for (size_t j=0; j<params->paramoffsets[i].size(); j++) {
          host_poffsets(i,j) = params->paramoffsets[i][j];
        }
      }
      Kokkos::deep_copy(poffsets_view,host_poffsets);
      wkset[block]->paramusebasis = params->discretized_param_usebasis;
      wkset[block]->paramoffsets = poffsets_view;
      wkset[block]->param_varlist = params->discretized_param_names;

    }
  }
  
  for (size_t block=0; block<wkset.size(); ++block) {
    if (wkset[block]->isInitialized) {
      wkset[block]->createSolutionFields();
    }
  }
  
  for (size_t block=0; block<wkset.size(); ++block) {
    if (wkset[block]->isInitialized) {
      vector<vector<int> > block_useBasis;
      for (size_t set=0; set<useBasis.size(); ++set) {
        block_useBasis.push_back(useBasis[set][block]);
      }
      assembler->groupData[block]->setSolutionFields(maxnumsteps, maxnumstages);
      for (size_t grp=0; grp<assembler->groups[block].size(); ++grp) {
        assembler->groups[block][grp]->setUseBasis(block_useBasis, maxnumsteps, maxnumstages, false);
        assembler->groups[block][grp]->setUpSubGradient(params->num_active_params);
      }
      
      wkset[block]->params_AD = paramvals_KV;
      wkset[block]->params_dot_AD = paramdot_KV;
      wkset[block]->paramnames = params->paramnames;
      wkset[block]->setTime(current_time);

      if (assembler->boundary_groups.size() > block) { // avoid seg faults
        for (size_t grp=0; grp<assembler->boundary_groups[block].size(); ++grp) {
          if (assembler->boundary_groups[block][grp]->numElem > 0) {
            assembler->boundary_groups[block][grp]->setUseBasis(block_useBasis, maxnumsteps, maxnumstages, false);
          }
        }
      }
    }
  }
  
  
}

// ========================================================================================
// Set up the logicals and data structures for the fixed DOF (Dirichlet and point constraints)
// ========================================================================================

template<class Node>
void SolverManager<Node>::setupFixedDOFs(Teuchos::RCP<Teuchos::ParameterList> & settings) {
  
  Teuchos::TimeMonitor localtimer(*fixeddofsetuptimer);
  
  debugger->print("**** Starting SolverManager::setupFixedDOFs()");
  
  if (!disc->have_dirichlet) {
    usestrongDBCs = false;
  }
  
  size_t numSets = physics->set_names.size();
  
  scalarDirichletData = vector<bool>(numSets,false);
  staticDirichletData = vector<bool>(numSets,true);
  
  if (usestrongDBCs) {
    for (size_t set=0; set<numSets; ++set) {
      fixedDOF_soln.push_back(linalg->getNewOverlappedVector(set));
    }
    for (size_t set=0; set<numSets; ++set) {
    
      scalarDirichletData[set] = settings->sublist("Physics").sublist("Dirichlet conditions").get<bool>("scalar data", false);
      staticDirichletData[set] = settings->sublist("Physics").sublist("Dirichlet conditions").get<bool>("static data", true);
      
      if (scalarDirichletData[set] && !staticDirichletData[set]) {
        if (Comm->getRank() == 0) {
          cout << "Warning: The Dirichlet data was set to scalar and non-static.  This should not happen." << endl;
        }
      }
      
      if (scalarDirichletData[set]) {
        vector<vector<ScalarT> > setDirichletValues;
        for (size_t block=0; block<blocknames.size(); ++block) {
          
          std::string blockID = blocknames[block];
          Teuchos::ParameterList dbc_settings = physics->physics_settings[set][block].sublist("Dirichlet conditions");
          vector<ScalarT> blockDirichletValues;
          
          for (size_t var=0; var<varlist[set][block].size(); var++ ) {
            ScalarT value = 0.0;
            if (dbc_settings.isSublist(varlist[set][block][var])) {
              if (dbc_settings.sublist(varlist[set][block][var]).isParameter("all boundaries")) {
                value = dbc_settings.sublist(varlist[set][block][var]).template get<ScalarT>("all boundaries");
              }
              else {
                Teuchos::ParameterList currdbcs = dbc_settings.sublist(varlist[set][block][var]);
                Teuchos::ParameterList::ConstIterator d_itr = currdbcs.begin();
                while (d_itr != currdbcs.end()) {
                  value = currdbcs.get<ScalarT>(d_itr->first);
                  d_itr++;
                }
              }
            }
            blockDirichletValues.push_back(value);
          }
          setDirichletValues.push_back(blockDirichletValues);
        }
        scalarDirichletValues.push_back(setDirichletValues);
      }
    }
  }
  
  debugger->print("**** Finished SolverManager::setupFixedDOFs()");
  
}

////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////

template<class Node>
void SolverManager<Node>::finalizeParams() {
  
  //for (size_t block=0; block<blocknames.size(); ++block) {
  //  assembler->wkset[block]->paramusebasis = params->discretized_param_usebasis;
  //  assembler->wkset[block]->paramoffsets = params->paramoffsets[0];
  // }
  
}

////////////////////////////////////////////////////////////////////////////////
// The following function is not updated for multi-set
////////////////////////////////////////////////////////////////////////////////

template<class Node>
void SolverManager<Node>::finalizeMultiscale() {
#ifndef MrHyDE_NO_AD
  if (multiscale_manager->subgridModels.size() > 0 ) {
    for (size_t k=0; k<multiscale_manager->subgridModels.size(); k++) {
      multiscale_manager->subgridModels[k]->paramvals_KVAD = params->paramvals_KVAD;
    }
    
    multiscale_manager->macro_wkset = assembler->wkset_AD;
    vector<Kokkos::View<int*,AssemblyDevice>> macro_numDOF;
    for (size_t block=0; block<assembler->groupData.size(); ++block) {
      macro_numDOF.push_back(assembler->groupData[block]->set_num_dof[0]);
    }
    multiscale_manager->setMacroInfo(disc->basis_pointers, disc->basis_types,
                                     physics->var_list[0], useBasis[0], disc->offsets[0],
                                     macro_numDOF, params->paramnames, params->discretized_param_names);
    
    vector<vector<int> > sgmodels = assembler->identifySubgridModels();
    ScalarT my_cost = multiscale_manager->initialize(sgmodels);
    ScalarT gmin = 0.0;
    Teuchos::reduceAll(*Comm,Teuchos::REDUCE_MIN,1,&my_cost,&gmin);
    ScalarT gmax = 0.0;
    Teuchos::reduceAll(*Comm,Teuchos::REDUCE_MAX,1,&my_cost,&gmin);
    
    assembler->multiscale_manager = multiscale_manager;
    if (Comm->getRank() == 0 && verbosity>0) {
      cout << "***** Load Balancing Factor " << gmax/gmin <<  endl;
    }
    
  }
#endif  
}
