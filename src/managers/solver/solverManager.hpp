/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for 
 large-scale multiphysics and multiscale systems.
 
 Questions? Contact Tim Wildey (tmwilde@sandia.gov) 
************************************************************************/
#ifndef MRHYDE_SOLVER_MANAGER
#define MRHYDE_SOLVER_MANAGER

#include "trilinos.hpp"
#include "preferences.hpp"
#include "meshInterface.hpp"
#include "physicsInterface.hpp"
#include "multiscaleManager.hpp"
#include "discretizationInterface.hpp"
#include "assemblyManager.hpp"
#include "parameterManager.hpp"
#include "postprocessManager.hpp"
#include "solutionStorage.hpp"
#include "revolve.hpp"
#include "trajectoryStore.hpp"
#include "scopeGuards.hpp"
#include "linearAlgebraInterface.hpp"
#include "block_prec/CrsFilter.hpp"
#include "param_riesz/ParamRieszConfig.hpp"
#include "param_riesz/MrHyDE_ParamRieszExact.hpp"
#include "param_riesz/MrHyDE_ParamRieszIterative.hpp"
#include "MrHyDE_Debugger.hpp"

// For auxiliary-space setup on HCURL block.
#include "Panzer_Interpolation.hpp"
#include "Panzer_DOFManager.hpp"
#include "Panzer_IntrepidFieldPattern.hpp"
#include "Thyra_TpetraLinearOp.hpp"
#include "Thyra_TpetraThyraWrappers.hpp"

#include <unordered_map>

namespace MrHyDE {

// H(grad)/H(curl) bases a split named for the RefMaxwell/Maxwell1 auxiliary spaces.
struct AuxiliaryBasisSpec {
  std::string hgrad_name, hcurl_name;
  int hgrad_order = 1, hcurl_order = 1;
  bool p_multigrid = false;
  bool periodic_nullspace = true;   // 'periodic edge nullspace' in the split
};

// unreached counts owned D0 rows that no owned element touches.
template<class Node>
struct EdgeNullspace {
  Teuchos::RCP<Tpetra::MultiVector<ScalarT,LO,GO,Node> > nullspace;
  GO unreached = 0;
};

// Optional side outputs of SolverManager::buildEdgeNullspace.
template<class Node>
struct EdgeNullspaceOutputs {
  std::map<GO, std::vector<double> > * dof_coords = nullptr;                  // each DOF's lowest-sum periodic image
  typename RefMaxwellData<Node>::LA_CoordMultiVector * row_coords = nullptr;  // reached rows take their mean DOF coordinate
};

// Settings of the fully explicit E/B split, read once by SolverManager::setupExplicitSplit.
struct ExplicitSplitConfig {
  bool adjoint = false;           // a gradient or Hv runs explicitSplitAdjoint; eps, mu and control_block are set
  ScalarT eps = 1.0, mu = 1.0;    // permittivity and permeability, one constant over all blocks
  ScalarT mass_tol = 0.0;         // tolerance and iteration limit of the iterative mass solves
  int mass_maxit = 0;
  bool operator_check = false;    // 'Solver: explicit adjoint operator check'
  bool curl_update = false;       // 'Solver: exact B update': B -= dt C_h E with the discrete curl C_h (applyExplicitCurl)
  vector<bool> control_block;     // current x/y/z = curl(p)[x/y/z] on the block
};

// Mass inverse of one physics set in the explicit update (SolverManager::applyExplicitMassInverse), fixed at setup.
struct ExplicitMassInverse {
  enum class Mode { Lumped, MatrixFreePCG, PCG, L2, Chebyshev };   // L2: LinearAlgebraInterface::linearSolverL2
  Mode mode = Mode::Lumped;
  bool direct = false;            // the L2 solver is direct
  ScalarT tol = 0.0;              // tolerance and iteration limit of the iterative modes
  int maxit = 0;
  ScalarT lo = 1.0, hi = 1.0;     // Chebyshev: bounds on eig(D^-1 M), D = diagMass, from the element masses
  int degree = 1;                 // Chebyshev: degree of the residual polynomial (degree-1 mass applies)
  ScalarT eps = 0.0;              // Chebyshev: relative error bound, max(1/T_k, 10 k u)
  Teuchos::RCP<Teuchos::Time> timer;   // applyExplicitMassInverse on this set, every mode
  bool exactlyLinear() const {
    return mode == Mode::Lumped || mode == Mode::Chebyshev || (mode == Mode::L2 && direct) || tol <= 1.0e-12;
  }
};

// Revolve schedule and checkpoints of one checkpointed explicitSplitAdjoint call, set up and freed by that call.
template<class Node>
struct ExplicitRecomputeState {
  typedef Teuchos::RCP<Tpetra::MultiVector<ScalarT,LO,GO,Node> > vector_RCP;
  std::unique_ptr<Revolve> schedule;
  vector<vector_RCP> carried, stepped;    // [set]: state at the schedule's position, and one step past it
  vector<vector<vector_RCP> > step_prev;  // [set][step]: step history for takeForwardStep
  vector<vector<vector_RCP> > ckpt;       // [slot][set]
  vector<ScalarT> ckpt_time;
  ScalarT carried_time = 0.0;
};

/**
 * @class SolverManager
 * @brief Manages the setup, execution, and solution of steady and transient PDE systems.
 *
 * @tparam Node The Tpetra node type used for linear algebra device execution.
 */
template<class Node>
class SolverManager {
  
  typedef Tpetra::CrsMatrix<ScalarT,LO,GO,Node>   LA_CrsMatrix;  ///< Local alias for sparse matrix type
  typedef Tpetra::MultiVector<ScalarT,LO,GO,Node> LA_MultiVector; ///< Local alias for multivector type
  typedef Teuchos::RCP<LA_MultiVector>            vector_RCP;     ///< Shared pointer to a multivector
  typedef Teuchos::RCP<LA_CrsMatrix>              matrix_RCP;     ///< Shared pointer to a matrix
  typedef typename Node::device_type              LA_device;      ///< Linear algebra device type
  
public:
  
  /** @brief Default constructor */
  SolverManager() {};
  
  /** @brief Destructor */
  ~SolverManager() {};
  
  /**
   * @brief Fully constructing constructor.
   * @param[in] Comm_ MPI communicator
   * @param[in] settings_ Global solver settings
   * @param[in] mesh_ Mesh interface
   * @param[in] disc_ Discretization interface
   * @param[in] phys_ Physics interface
   * @param[in] assembler_ Assembly manager
   * @param[in] params_ Parameter manager
   */
  SolverManager(const Teuchos::RCP<MpiComm> & Comm_,
                Teuchos::RCP<Teuchos::ParameterList> & settings_,
                Teuchos::RCP<MeshInterface> & mesh_,
                Teuchos::RCP<DiscretizationInterface> & disc_,
                Teuchos::RCP<PhysicsInterface> & phys_,
                Teuchos::RCP<AssemblyManager<Node> > & assembler_,
                Teuchos::RCP<ParameterManager<Node> > & params_);
  
  /** @brief Completes solver setup after object construction */
  void completeSetup();
  
  // True when the analysis type can call adjointModel or hessVec; reads the Analysis settings only.
  bool adjointRequested() const;
  
  /**
   * @brief Prepare structures for explicit mass matrix operations.
   */
  void setupExplicitMass();
  
  /**
   * @brief Impose the fixed (Dirichlet) DOFs on the explicit mass solve: build the owned
   * fixed-DOF flags used by matrixFreePCG, then call applyExplicitMassConstraints for each set.
   */
  void setupExplicitMassConstraints();
  
  // Fills explicit_cfg; with a gradient or Hv, throws once listing every input explicitSplitAdjoint cannot handle.
  void setupExplicitSplit();
  
  /**
   * @brief Replace the fixed rows and columns of the assembled explicit mass of one set by the
   * identity. Collective; called again after the mass is rebuilt (setupAveragedLoss).
   */
  void applyExplicitMassConstraints(const size_t & set);
  
  /**
   * @brief Host flags marking which local elements of map are fixed (Dirichlet) DOFs of one set.
   */
  typename Kokkos::View<bool*,LA_device>::host_mirror_type
  getExplicitFixedFlags(const size_t & set, const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > & map);
  
  /**
   * @brief Build (or rebuild) the explicit mass matrix and its diagonal for one set.
   */
  void buildExplicitMass(const size_t & set);
  
  /**
   * @brief Add the averaged-loss term dt/2*M_c to the explicit mass of the loss set.
   *
   * Treats a loss term c*u semi-implicitly, c*(u^n + u^{n+1})/2, which turns the explicit
   * update into (M + dt/2 M_c)(u^{n+1}-u^n)/dt = r(u^n).  M_c = sum_e cbar_e M_e/mwt uses the
   * element average cbar_e of the "averaged loss coefficient" times the unit-weight element
   * mass M_e/mwt (M_e as stored for M, so sparsified or lumped the same way, and mwt the mass
   * weight of u), so the update stays a diagonal scaling when M is diagonal.  Called lazily
   * on the first explicit solve, since functions are not finalized when setupExplicitMass()
   * runs.  The coefficient is evaluated once, so it must not depend on time or parameters.
   */
  void setupAveragedLoss(const size_t & set);
  
  /**
   * @brief Set up mass matrix actions for discretized parameters.
   */
  void setupDiscretizedParamMass();
  vector<bool> resolveParamRieszMetric();
  // The deck key that sets the metric's blocks, quoted, for error messages.
  string paramRieszBlocksKey() const;
  // Throws when the explicit split adjoint's control or regularization acts outside the metric's blocks.
  void checkExplicitControlBlocks() const;
  // P on the rows the metric reaches; when those are not every row, the control moves to them.
  // False when the analysis type never applies the metric, which is then not built.
  bool restrictParamMetric(matrix_RCP & P);
  // The metric's Krylov solve on the rows of P.
  Teuchos::RCP<MrHyDE_ParamRiesz> buildIterativeParamRiesz(const matrix_RCP & P);
  // D0 from nodes to parameter edges, nodal coordinates, and the constant fields as edge vectors.
  void buildParamGradient(matrix_RCP & D0,
                          Teuchos::RCP<Tpetra::MultiVector<typename Teuchos::ScalarTraits<ScalarT>::coordinateType,LO,GO,Node> > & coords,
                          vector_RCP & nullspace);
  
  /**
   * @brief Assign a Butcher tableau to a physics set.
   * @param[in] tableau The selected tableau
   * @param[in] set Physics set index
   */
  void setButcherTableau(const vector<string> & tableau, const int & set);
  
  /**
   * @brief Assign BDF weights for a given order.
   * @param[in] order Time integration order for each set
   * @param[in] set Physics set index
   */
  void setBackwardDifference(const vector<int> & order, const int & set);
  
  /** @brief Configure fixed DOFs based on settings */
  void setupFixedDOFs(Teuchos::RCP<Teuchos::ParameterList> & settings);
  /** @brief Build A-block auxiliary-space data (D0, M1, coords) for block-triangular RefMaxwell. */
  void setupBlockTriangularAuxiliary(const size_t & set,
                                     const Teuchos::RCP<LinearSolverContext<Node> > & cntxt);
  // Assemble the set mass and cache one block of it per variable.
  void assembleAuxiliaryMass(const size_t & set,
                             const Teuchos::RCP<LinearSolverContext<Node> > & cntxt,
                             matrix_RCP & assembled_mass_matrix,
                             std::vector<Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > > & blockMaps);
  // Resolve the auxiliary bases; false when only the block mass matrices are needed.
  bool resolveAuxiliaryBases(const Teuchos::RCP<LinearSolverContext<Node> > & cntxt,
                             AuxiliaryBasisSpec & bases);
  // One-field Panzer DOF manager over every element block.
  Teuchos::RCP<panzer::DOFManager> buildAuxDofManager(const Teuchos::RCP<panzer::ConnManager> & conn,
                                                      const std::string & field,
                                                      const std::vector<basis_RCP> & blockBases,
                                                      const bool orientations);
  // Auxiliary GID to the primary GID of the same element DOF; throws on any mismatch.
  std::unordered_map<GO,GO> auxToPrimaryGids(const size_t & set,
                                             const Teuchos::RCP<panzer::DOFManager> & aux,
                                             const std::string & field,
                                             const size_t var,
                                             const std::string & label);
  // Primary row to auxiliary row LID; every owned row must pair with an owned auxiliary row.
  Kokkos::View<LO*, LA_device> primaryRowTable(const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > & primary_map,
                                               const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > & aux_map,
                                               const std::unordered_map<GO,GO> & aux2prim,
                                               const std::string & label);
  // Build D0 on the primary edge numbering and M1 on the edge block.
  void buildAuxiliaryGradient(const size_t & set,
                              const Teuchos::RCP<LinearSolverContext<Node> > & cntxt,
                              const AuxiliaryBasisSpec & bases,
                              const matrix_RCP & assembled_mass_matrix,
                              const std::vector<Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > > & blockMaps,
                              size_t & edgeBlock,
                              Teuchos::RCP<panzer::DOFManager> & hgrad_dof,
                              Teuchos::RCP<panzer::DOFManager> & hcurl_dof);
  // Discrete curl from the H(curl) target into the H(div) pivot, for 'exact-curl'.
  void buildAuxiliaryCurl(const size_t & set,
                          const Teuchos::RCP<LinearSolverContext<Node> > & cntxt,
                          const std::vector<Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > > & blockMaps);
  // Discrete curl C_h of 'exact B update': owned B rows, overlapped E columns.
  void buildExplicitCurl();
  // Build nodal coordinates, lumped nodal mass, and the edge coordinates.
  void buildAuxiliaryNodalData(const size_t & set,
                               const Teuchos::RCP<LinearSolverContext<Node> > & cntxt,
                               const AuxiliaryBasisSpec & bases,
                               const Teuchos::RCP<panzer::DOFManager> & hgrad_dof,
                               const std::vector<Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > > & blockMaps,
                               const size_t edgeBlock);
  // Constant fields on D0's rows from element-local coordinates; edgeGids(block, elem, gids) gives D0-row GIDs.
  template<class EdgeGids>
  EdgeNullspace<Node> buildEdgeNullspace(const matrix_RCP & D0,
                                         const Teuchos::RCP<panzer::DOFManager> & hgrad_dof,
                                         const std::string & hgrad_name,
                                         const int hgrad_order,
                                         const EdgeGids & edgeGids,
                                         const EdgeNullspaceOutputs<Node> & out);
  // Coordinates and lumped mass of the H(grad) DOFs on nodal_map.
  void computeAuxiliaryNodalData(const Teuchos::RCP<panzer::DOFManager> & hgrad_dof,
                            const std::string & hgrad_name,
                            const int hgrad_order,
                            const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > & nodal_map,
                            Teuchos::RCP<typename RefMaxwellData<Node>::LA_CoordMultiVector> & coords,
                            Teuchos::RCP<LA_MultiVector> & lumped_mass);
  // p-multigrid coarse level: order-1 D0, P from H(curl)_1 into the E rows, nodal coords and mass.
  void buildPMultigridCoarseData(const size_t & set,
                                 const Teuchos::RCP<LinearSolverContext<Node> > & cntxt,
                                 const AuxiliaryBasisSpec & bases,
                                 const Teuchos::RCP<panzer::DOFManager> & hcurl_dof,
                                 const size_t edgeBlock,
                                 const Teuchos::RCP<const Tpetra::Map<LO,GO,Node> > & edge_block_map);
  
  /** @brief Finalize workset allocation for assembly */
  void finalizeWorkset();
  
  /**
   * @brief Finalizes a workset for a given evaluation type.
   * @tparam EvalT Evaluation type
   * @param[in,out] wkset Workset container
   * @param[in] paramvals_KV Parameter values
   * @param[in] paramdot_KV Time derivative of parameter values
   */
  template<class EvalT>
  void finalizeWorkset(vector<Teuchos::RCP<Workset<EvalT> > > & wkset,
                       Kokkos::View<EvalT**,AssemblyDevice> paramvals_KV,
                       Kokkos::View<EvalT**,AssemblyDevice> paramdot_KV);
  
  /** @brief Executes the forward PDE solve */
  void forwardModel(ScalarT & objective);
  
  /** @brief Executes adjoint solve for gradient computation */
  void adjointModel(MrHyDE_OptVector & gradient);

  /** @brief Tangent sweep for hessVec (c_y w = -c_u v) */
  void incrementalForwardModel(MrHyDE_OptVector & v);
  
  /** @brief Second-order adjoint for hessVec; assembles Hv */
  void incrementalAdjointModel(MrHyDE_OptVector & hessvec);
  
  /** @brief Solve steady-state PDE */
  void steadySolver(vector<vector_RCP> & u);
  
  /**
   * @brief Run a transient simulation.
   * @param[in,out] initial Initial condition vectors
   * @param[out] gradient Computed gradient
   * @param[in] start_time Simulation start time
   * @param[in] end_time End time
   */
  void transientSolver(vector<vector_RCP> & initial,
                       MrHyDE_OptVector & gradient,
                       ScalarT & start_time, ScalarT & end_time);

  /**
   * @brief Advance one physics set by a single forward time step.
   * @param[in] set Physics set index
   * @param[in,out] sol Current state; on exit holds the new step's solution
   * @param[in,out] sol_prev Step history for this set (shifted in place)
   * @param[in] stepProg 0-based index of the step being taken
   * @return nonlinear solver status
   *
   * Leaves current_time alone and does not record to the postprocessor, so a
   * checkpointed adjoint can recompute steps without double-counting the
   * objective or duplicating the time integrator.
   */
  int takeForwardStep(const size_t & set,
                      vector<vector_RCP> & sol,
                      vector<vector_RCP> & sol_prev,
                      const int & stepProg);

  // Reads 'Solver: Trajectory checkpointing' (or the older Analysis keys) without inserting defaults
  void parseTrajectoryCheckpointing();

  // Rejects unsupported configurations and creates the trajectory stores
  void setupTrajectoryCheckpointing();

  // The state or tangent store when that kind is checkpointed, else null
  Teuchos::RCP<TrajectoryStore<Node> > checkpointedTrajectory(const bool tangent);

  // Steps transientSolver's forward loop takes from start_time to end_time
  int countTimeSteps(const ScalarT & start_time, const ScalarT & end_time);

  // Recomputes forward states of the given kind inside a reverse sweep
  TrajectoryStepper<vector<vector_RCP> > recomputeStepper(const bool tangent);

  // One recomputed forward step: u holds the state [set] of step j-1 (time t_prev) on entry, of step j on exit.
  void recomputeStep(vector<vector_RCP> & u, const int j, const ScalarT t_prev, const ScalarT dt);

  /** @brief Nonlinear solve for a specific stage */
  int nonlinearSolver(const size_t & set, const size_t & stage,
                      vector<vector_RCP> & sol,
                      vector<vector_RCP> & sol_stage,
                      vector<vector_RCP> & sol_prev,
                      vector<vector_RCP> & phi,
                      vector<vector_RCP> & phi_stage,
                      vector<vector_RCP> & phi_prev);
  
  /** @brief Explicit time-stepping solve */
  int explicitSolver(const size_t & set, const size_t & stage,
                     vector<vector_RCP> & sol,
                     vector<vector_RCP> & sol_stage,
                     vector<vector_RCP> & sol_prev,
                     vector<vector_RCP> & phi,
                     vector<vector_RCP> & phi_stage,
                     vector<vector_RCP> & phi_prev );

  /**
   * @brief AD-free discrete adjoint of the fully explicit E/B split (FWE in each set).
   *        Transposed operators are applied with forward residual calls (see the comment
   *        above the implementation for the recurrences and assumptions).
   * @param[out] gradient Gradient with respect to the dynamic discretized control (summed into)
   */
  void explicitSplitAdjoint(MrHyDE_OptVector & gradient);

  // One forward step of the checkpointed explicit adjoint: u holds the state [set] of step j-1 (time t_prev) on entry, of step j on exit.
  void explicitRecomputeStep(vector<vector_RCP> & u, const int j, const ScalarT t_prev, const ScalarT dt);

  // State [set] and time of forward step n for explicitSplitAdjoint, called for n = N, ..., 1, once each. A stored state
  // re-points u_n[set] at the stored vector; a recomputed one is copied into u_n[set].
  void explicitForwardState(const size_t n, vector<vector_RCP> & u_n, ScalarT & t_n);

  // Prints the operator checks ('explicit adjoint operator check: true') explicitSplitAdjoint runs before the sweep of a gradient.
  void checkExplicitAdjointOperators(const size_t numFwdSteps, vector_RCP & resE, vector_RCP & resB, vector_RCP & zero_B_over);

  // Prints the tangent test of the gradient explicitSplitAdjoint has just computed (same switch, discretized control only).
  void checkExplicitAdjointTangent(MrHyDE_OptVector & gradient, const size_t numFwdSteps,
                                   vector_RCP & resE, vector_RCP & resB, vector_RCP & zero_B_over);

  // Throws if, with src_gate = 0, a set's residual at zero state and control is not zero at the current stage (time t).
  void checkExplicitSourceGate(const ScalarT & t, vector_RCP & zero_E_gate, vector_RCP & zero_B_over);

  // Once per run: |r_B(E, B) + M_B C_h E| <= 1e-12 |r_B(E, B)| at a random (E, B), or throw.
  void checkExplicitCurl();

  // Once per run: PostprocessManager::checkExplicitForms and, for the adjoint, the control transpose; throws what they refuse.
  void checkExplicitForms();

  /**
   * @brief x = deltat*b(stage)*P M_set^{-1} P rhs, with the mass inverse explicitMassInv[set];
   *        P zeroes the fixed (Dirichlet) DOFs.
   * @param[in] set Physics set index
   * @param[in,out] rhs Right-hand side (owned map; overwritten)
   * @param[out] x Result (owned map)
   * @param[in] stage Stage of the weight b(stage)
   * @return false, with x = 0, if P rhs is zero (never in Chebyshev mode)
   */
  bool applyExplicitMassInverse(const size_t & set, vector_RCP & rhs, vector_RCP & x, const size_t & stage = 0);

  /**
   * @brief Zero the owned fixed (Dirichlet) DOFs of a set (flags from setupExplicitMassConstraints).
   * @param[in] set Physics set index
   * @param[in,out] vec Vector on the owned map of the set
   */
  void zeroExplicitFixedDOFs(const size_t & set, vector_RCP & vec);

  /**
   * @brief Linear part of the explicit residual of a set: res = r(x,y,p) with the physical source
   *        switched off (src_gate = 0, restored afterwards), where r = -R is what assembleRes
   *        returns, x is the state of set 0, y the state of set 1, and the time derivative of the
   *        set is zero. Requires the deck to declare src_gate and multiply by it every term that
   *        does not depend on (x,y,p), such as sources and nonzero boundary data.
   * @param[in] set Physics set index
   * @param[in] x_over State of set 0 (overlapped)
   * @param[in] y_over State of set 1 (overlapped)
   * @param[out] res Result (owned map of set)
   * @param[in] linear_part If false, return the full r(x,y)
   * @param[in] p_over Discretized parameters used in r(x,y) (overlapped); null means zero
   */
  void explicitLinearResidual(const size_t & set, vector_RCP & x_over, vector_RCP & y_over,
                              vector_RCP & res, const bool & linear_part = true,
                              vector_RCP p_over = Teuchos::null);

  /**
   * @brief Initial half step of the second-order E/B split: B += (dt/2) P M_B^{-1} P r_B(E, B),
   *        so the stored B^0 approximates B(t_{1/2}), as every later B^n approximates B(t_{n+1/2}).
   * @param[in] E_over Initial E (overlapped)
   * @param[in,out] B_over Initial B on input, the staggered B^0 on output (overlapped)
   */
  void explicitHalfStepB(vector_RCP & E_over, vector_RCP & B_over);

  // du = -wt C_h E on the owned B rows from the overlapped E; M_B C_h = K^T makes it wt M_B^{-1} r_B(E).
  void applyExplicitCurl(vector_RCP & E_over, vector_RCP & du, const ScalarT & wt);

  /**
   * @brief Start state of a forward sweep: strong Dirichlet values and, with the second-order
   *        E/B split, sol[1] replaced by a new vector holding B^0 after explicitHalfStepB.
   *        transientSolver uses it for every forward sweep, and the checkpointed explicitSplitAdjoint
   *        for the tangent sweep it recomputes. Needs current_time = start time.
   * @param[in,out] sol Initial state [set] on input, the state the first step starts from on output
   */
  void setForwardStartState(vector<vector_RCP> & sol);

  /**
   * @brief A coefficient (e.g. permittivity, permeability) as one numeric constant over all blocks
   *        (throws otherwise), as the explicit split adjoint and the E-only end terms of its objective need
   * @param[in] name Function name in the Functions list (default 1.0)
   * @param[in,out] fail When given, a failure is appended to it as one line and 1 is returned instead of throwing
   */
  ScalarT explicitSplitConstant(const string & name, string * fail = nullptr);

  /** @brief Solve linearized state system */
  void stateSolve(vector<vector_RCP> &sol,const vector<vector_RCP> &forcing);
  
  /** @brief Apply Dirichlet boundary conditions */
  void setDirichlet(const size_t & set, vector_RCP & u);
  
  /** @brief Project solution into Dirichlet-constrained space */
  void projectDirichlet(const size_t & set);
  
  /** @brief Generate initial solution vector(s) */
  vector<vector_RCP> setInitial();
  
  /** @brief Generate initial solution vector(s) */
  void setInitial(vector<vector_RCP> & initial_solns, const size_t & set);
  
  /** @brief Assign a batch ID for multi-sample solves */
  void setBatchID(const LO & bID);
  
  /** @brief Return a blank state vector */
  vector_RCP blankState();
  
  /** @brief Load solution from restart files */
  vector<vector_RCP> getRestartSolution();
  
  /** @brief Load adjoint solution from restart files */
  vector<vector_RCP> getRestartAdjointSolution();
  
  /** @brief Finalize parameter setup */
  void finalizeParams() ;
  
  /** @brief Finalize multiscale coupling */
  void finalizeMultiscale() ;
  
  /**
   * @brief Preconditioned conjugate gradient solve.
   * @param[in] set Physics set index
   * @param[in] J Jacobian matrix
   * @param[in] b RHS vector
   * @param[in,out] x Solution vector
   * @param[in] Minv Preconditioner operator
   * @param[in] tol Tolerance
   * @param[in] maxiter Maximum iterations
   */
  void PCG(const size_t & set, matrix_RCP & J, vector_RCP & b, vector_RCP & x, vector_RCP & Minv,
           const ScalarT & tol, const int & maxiter);
  
  /**
   * @brief Matrix-free PCG solve.
   * @param[in] set Physics set index
   * @param[in] b RHS vector
   * @param[in,out] x Solution vector
   * @param[in] Minv Preconditioner operator
   * @param[in] tol Tolerance
   * @param[in] maxiter Maximum iterations
   */
  void matrixFreePCG(const size_t & set, vector_RCP & b, vector_RCP & x, vector_RCP & Minv,
                     const ScalarT & tol, const int & maxiter);

  void chebyshevMassInverse(const size_t & set, const ExplicitMassInverse & minv,
                            const ScalarT & wt, vector_RCP & rhs, vector_RCP & x);
  
  void setForwardStates(vector<vector<vector_RCP> > & fwd_states);
  
  void recoverForwardStateFromFile(string & statefilebase);
  
  ///////////////////////////////////////////////////////////////////////////////////////////
  // Public data members (with inline comments)
  ///////////////////////////////////////////////////////////////////////////////////////////
  
  Teuchos::RCP<MpiComm> Comm;                      // MPI communicator for parallel execution
  Teuchos::RCP<Teuchos::ParameterList> settings;   // Solver and physics settings from input
  Teuchos::RCP<MeshInterface>  mesh;               // Geometric and topological mesh information
  Teuchos::RCP<DiscretizationInterface> disc;      // DOF managers and discretization data
  Teuchos::RCP<PhysicsInterface> physics;          // Governs PDE physics and residual construction
  Teuchos::RCP<LinearAlgebraInterface<Node> > linalg; // Interface for linear solvers and operators
  Teuchos::RCP<AssemblyManager<Node> > assembler;  // Assembles residuals and Jacobians
  Teuchos::RCP<ParameterManager<Node> > params;    // Manages model and control parameters
  Teuchos::RCP<PostprocessManager<Node> > postproc; // Handles output and diagnostic evaluations
  Teuchos::RCP<MultiscaleManager> multiscale_manager; // Multiscale coupling data and operations
  Teuchos::RCP<MrHyDE_Debugger> debugger;          // Debugging utilities and timed sections
  
  int verbosity;                                    // Verbosity level for logging
  int batchID;                                      // Batch ID when running batched solves
  int dimension;                                    // Spatial dimension of the problem
  int gNLiter;                                      // Global nonlinear iteration counter
  int maxNLiter;                                    // Maximum allowed nonlinear iterations
  int subcycles;                                    // Number of subcycling steps in explicit schemes
  
  // Time integration configuration per physics set
  vector<int> BDForder;         // Backward-difference order per set
  vector<int> startupBDForder;  // Startup orders until enough steps accumulated
  vector<int> startupSteps;     // Number of startup steps required
  vector<int> numsteps;         // Number of BDF steps (history terms)
  vector<int> numstages;        // Number of RK stages per set
  vector<int> maxnumsteps;      // Maximum steps across sets
  vector<int> maxnumstages;     // Maximum stages across sets
  int numEvaluations;           // Number of RHS evaluations performed
  int maxTimeStepCuts;          // Maximum reductions of time step allowed
  vector<string> ButcherTab;    // RK Butcher tableau per set
  vector<string> startupButcherTab; // Startup RK schemes
  
  ScalarT NLtol;                 // Nonlinear tolerance (relative)
  ScalarT NLabstol;              // Nonlinear tolerance (absolute)
  ScalarT final_time;            // Simulation end time
  ScalarT lintol;        // Linear solver tolerance (redeclared from input)
  ScalarT current_time;          // Current simulation time
  ScalarT initial_time;          // Initial simulation time
  ScalarT deltat;                // Active timestep size
  ScalarT amplification_factor;  // Amplification factor for adaptive time stepping
  
  string solver_type;            // Nonlinear solver type string tag
  string initial_type;           // Initialization method string
  
  bool line_search;              // Whether line search is used for Newton
  bool useL2proj;                // Use L2 projection for some operations
  bool discretized_stochastic;   // Whether stochastic parameters are discretized fields
  bool fully_explicit;           // True if scheme is fully explicit
  bool explicit_split_second_order = false; // second-order E/B split: midpoint source and averaged loss on E, Bhat in the output, initial half step on B, leapfrog time rule in J (trapezoid on E, midpoint on B)
  bool use_custom_PCG;           // Use customized PCG instead of standard
  bool isInitial;                // Flags first iteration of transient solve
  bool isTransient;              // Indicates transient or steady solve
  bool is_adjoint;               // Whether adjoint system is being solved
  bool is_final_time;            // Whether current step is at final time
  bool usestrongDBCs;            // Use strong Dirichlet enforcement
  bool use_restart = false;      // Use restart solution if available
  bool compute_objective;        // Compute objective functional
  bool use_custom_initial_param_guess; // Whether initial param guess is overridden
  bool store_adjPrev;            // Whether adjoints from previous steps are stored
  bool use_meas_as_dbcs;         // Use measurements as Dirichlet conditions
  bool compute_fwd_sens;         // Whether forward sensitivities are computed

  bool ckpt_enabled = false;     // 'Solver: Trajectory checkpointing' with a type other than none
  TrajectorySettings ckpt_settings;
  bool ckpt_gradient = false;    // checkpoint the state trajectory u
  bool ckpt_hessian = false;     // checkpoint the tangent trajectory du of the exact hessVec
  Teuchos::RCP<TrajectoryStore<Node> > state_store, tangent_store;
  vector<vector<vector_RCP> > recompute_history;   // step history for takeForwardStep during a recompute

  bool use_checkpointing;        // Use Revolve checkpointing for the transient adjoint
  bool explicit_gate_checked = false; // explicitSplitAdjoint has checked, at every step, that src_gate = 0 leaves no constant residual
  bool explicit_curl_checked = false; // checkExplicitCurl has run
  ExplicitSplitConfig explicit_cfg;   // set by setupExplicitSplit when fully_explicit
  ExplicitRecomputeState<Node> explicit_recompute; // empty outside a checkpointed explicitSplitAdjoint call
  int num_checkpoints;           // Checkpoint budget when use_checkpointing is true
  int num_forward_solves;        // Forward solves used by the last checkpointed gradient
  bool forward_step_cut = false; // True if the last forward sweep cut its time step
  vector<vector_RCP> forward_start_state; // [set] copy of the state the last forward sweep started from (checkpointed explicit adjoint)
  
  // Sets is_adjoint = adjoint and the matching sweep kind for its lifetime. On exit, also on throw, restores those and the
  // current_time, deltat, time indices, dynamic parameter index, incremental flags and averaged loss set it found.
  struct SweepScope {
    SweepScope(SolverManager<Node> & sm, const bool adjoint = false);
    ~SweepScope();
    SweepScope(const SweepScope &) = delete;
    SweepScope & operator=(const SweepScope &) = delete;
    SolverManager<Node> & sm_;
    const bool adjoint_, is_adjoint_, is_incremental_, is_incremental_adjoint_;
    const ScalarT current_time_, deltat_;
    const int time_index_, time_step_, dynamic_index_, averaged_loss_set_;
  };
  // forward sweep state while recomputed steps run, set by the stepper's begin and cleared by its end
  std::unique_ptr<SweepScope> recompute_scope;
  // src_gate off while tangent states are recomputed
  std::unique_ptr<ScalarParamGuard<Teuchos::RCP<ParameterManager<Node> > > > recompute_gate;
  // trk_gate at the value the tangent forward ran with while tangent states are recomputed
  std::unique_ptr<ScalarParamGuard<Teuchos::RCP<ParameterManager<Node> > > > recompute_trk_gate;
  // trk_gate as the last tangent forward sweep ran (empty without a trk_gate parameter)
  vector<ScalarT> tangent_trk_gate;

  vector<bool> scalarDirichletData;   // True if scalar Dirichlet values exist
  vector<bool> staticDirichletData;   // True if static Dirichlet data provided
  vector<bool> scalarInitialData;     // True if scalar initial conditions exist
  vector<bool> have_initial_conditions;      // Per-physics-set initial condition flags
  vector<bool> have_static_Dirichlet_data;   // Per-set static Dirichlet data flags
  
  bool useRelativeTOL;           // Relative convergence check
  bool useAbsoluteTOL;           // Absolute convergence check
  bool allowBacktracking;        // Allow Newton backtracking
  bool store_vectors;            // Store iteration histories
  bool use_param_mass;           // Use parameter mass matrix
  bool src_gate_used = false;    // An input expression uses src_gate; checked on the first tangent sweep
  ParamRieszConfig param_riesz;  // metric config; see param_riesz/ParamRieszConfig.hpp
  vector<bool> param_riesz_blocks; // blocks the metric integrates over, from resolveParamRieszMetric
  bool print_mass;           // print mass matrix and lumped mass
  
  bool averaged_loss = false;       // semi-implicit (averaged) loss term on one set
  bool averaged_loss_ready = false; // dt/2 M_c has been added to the mass
  int averaged_loss_set = -1;       // set index of the loss equation
  string averaged_loss_var;         // variable the loss acts on
  ScalarT averaged_loss_dt = 0.0;   // time step used to build dt/2 M_c
  
  vector<vector<vector<ScalarT>>> scalarDirichletValues; // Dirichlet data per set/block/var
  vector<vector<vector<ScalarT>>> scalarInitialValues;   // Initial state per set/block/var
  
  vector<Teuchos::RCP<LA_MultiVector>> fixedDOF_soln; // Stores fixed DOF solutions
  vector<Teuchos::RCP<LA_MultiVector>> invdiagMass;   // Inverse diagonal mass matrices per set
  vector<Teuchos::RCP<LA_MultiVector>> diagMass;       // Diagonal mass matrices per set
  vector<matrix_RCP> explicitMass;                     // Explicit mass matrices
  vector<Kokkos::View<bool*,LA_device> > explicitFixedDOF; // Fixed DOF flags on the owned map per set
  vector<GO> explicitNumFixedDOF;                          // Global number of fixed DOFs per set
  vector<ExplicitMassInverse> explicitMassInv;             // Mass inverse per set, set by setupExplicitSplit
  vector<vector<vector_RCP> > explicitChebWork;            // Chebyshev workspace per set: d, q, then their overlapped copies
  matrix_RCP explicitCurl;                                 // C_h of 'exact B update', set by buildExplicitCurl
  
  Teuchos::RCP<LA_MultiVector> diagParamMass; // Diagonal mass for parameters
  matrix_RCP paramMass;                      // Parameter mass matrix
  
  vector<string> blocknames;      // Element block names
  vector<string> phase_blocknames;      // Element block names
  vector<string> setnames;        // Physics set names
  vector<vector<vector<string>>> varlist; // Variable names per set/block
  vector<vector<vector<string>>> phase_varlist; // Variable names per set/block
  
  vector<vector<vector<LO>>> numBasis, phase_numBasis;   // Number of basis functions per var
  vector<vector<size_t>> maxBasis, phase_maxBasis;       // Maximum basis per block
  vector<vector<size_t>> numVars, phase_numVars;        // Number of variables per set/block
  vector<vector<vector<LO>>> useBasis, phase_useBasis;   // Whether basis is actually used
  
  vector<vector_RCP> res;                // Residual vectors
  vector<vector_RCP> res_over;           // Overlapped residuals
  vector<vector_RCP> du;                 // Newton increment
  vector<vector_RCP> du_over;            // Overlapped Newton increment
  vector<vector_RCP> restart_solution;   // Stored restart state
  vector<vector_RCP> restart_adjoint_solution; // Stored restart adjoint

  vector<vector_RCP> q_pcg, z_pcg, p_pcg, r_pcg; // PCG storage
  vector<vector_RCP> p_pcg_over, q_pcg_over;     // Overlapped PCG storage
  
  vector<Kokkos::View<ScalarT**,HostDevice> > butcher_A; // RK A-matrix
  vector<Kokkos::View<ScalarT*,HostDevice> > butcher_b;  // RK b-vector
  vector<Kokkos::View<ScalarT*,HostDevice> > butcher_c;  // RK c-vector
  vector<Kokkos::View<ScalarT*,HostDevice> > BDF_wts;  // BDF wts
  
  vector<vector<vector_RCP>> previous_adjoints;     // Adjoint history
  vector<vector<vector_RCP>> previous_incadjoints;  // Incremental adjoint history
  
  ///////////////////////////////////////////////////////////////////////////////////////////
  // Private timers (inline comments)
  ///////////////////////////////////////////////////////////////////////////////////////////
  
  Teuchos::RCP<Teuchos::Time> transientsolvertimer =
  Teuchos::TimeMonitor::getNewCounter("MrHyDE::SolverManager::transientSolver()"); // Timer for transient solve
  Teuchos::RCP<Teuchos::Time> nonlinearsolvertimer =
  Teuchos::TimeMonitor::getNewCounter("MrHyDE::SolverManager::nonlinearSolver()"); // Timer for nonlinear solver
  Teuchos::RCP<Teuchos::Time> explicitsolvertimer =
  Teuchos::TimeMonitor::getNewCounter("MrHyDE::SolverManager::explicitSolver()"); // Timer for explicit solves
  Teuchos::RCP<Teuchos::Time> explicitcurltimer =
  Teuchos::TimeMonitor::getNewCounter("MrHyDE::SolverManager::applyExplicitCurl()"); // Timer for the exact B update
  Teuchos::RCP<Teuchos::Time> explicitcurlbuildtimer =
  Teuchos::TimeMonitor::getNewCounter("MrHyDE::SolverManager::buildExplicitCurl()"); // Timer for building C_h
  
  Teuchos::RCP<Teuchos::Time> initsettimer =
  Teuchos::TimeMonitor::getNewCounter("MrHyDE::SolverManager::setInitial()"); // Timer for initial condition setup
  Teuchos::RCP<Teuchos::Time> dbcsettimer =
  Teuchos::TimeMonitor::getNewCounter("MrHyDE::SolverManager::setDirichlet()"); // Timer for Dirichlet setup
  Teuchos::RCP<Teuchos::Time> dbcprojtimer =
  Teuchos::TimeMonitor::getNewCounter("MrHyDE::SolverManager::projectDirichlet()"); // Timer for Dirichlet projection
  Teuchos::RCP<Teuchos::Time> fixeddofsetuptimer =
  Teuchos::TimeMonitor::getNewCounter("MrHyDE::SolverManager::setupFixedDOFs()"); // Timer for fixed DOF initialization
  Teuchos::RCP<Teuchos::Time> msprojtimer =
  Teuchos::TimeMonitor::getNewCounter("MrHyDE::SolverManager::projectDirichlet()"); // Timer for multiscale projection
  Teuchos::RCP<Teuchos::Time> normLAtimer =
  Teuchos::TimeMonitor::getNewCounter("MrHyDE::SolverManager::nonlinearSolver() - norm LA"); // Timer for LA norm step
  Teuchos::RCP<Teuchos::Time> updateLAtimer =
  Teuchos::TimeMonitor::getNewCounter("MrHyDE::SolverManager::nonlinearSolver() - update LA"); // Timer for LA updates
  Teuchos::RCP<Teuchos::Time> PCGtimer =
  Teuchos::TimeMonitor::getNewCounter("MrHyDE::LinearAlgebraInterface::PCG - total"); // Timer for total PCG operations
  Teuchos::RCP<Teuchos::Time> PCGApplyOptimer =
  Teuchos::TimeMonitor::getNewCounter("MrHyDE::SolverManager::PCG - apply Op"); // Timer for PCG operator application
  Teuchos::RCP<Teuchos::Time> PCGApplyPrectimer =
  Teuchos::TimeMonitor::getNewCounter("MrHyDE::SolverManager::PCG - apply prec"); // Timer for PCG preconditioner
  
  Teuchos::RCP<Teuchos::Time> forwardtimer =
  Teuchos::TimeMonitor::getNewCounter("MrHyDE::SolverManager::forward()"); // Timer for forward model
  Teuchos::RCP<Teuchos::Time> adjointtimer =
  Teuchos::TimeMonitor::getNewCounter("MrHyDE::SolverManager::adjoint()"); // Timer for adjoint model
  Teuchos::RCP<Teuchos::Time> transientadjointrhstimer =
  Teuchos::TimeMonitor::getNewCounter("MrHyDE::SolverManager::transientSolver() - adjoint RHS"); // Timer for transient solve
  
};

}

#endif
