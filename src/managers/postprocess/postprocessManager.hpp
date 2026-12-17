/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for
 large-scale multiphysics and multiscale systems.
 
 Questions? Contact Tim Wildey (tmwilde@sandia.gov)
 ************************************************************************/

#ifndef MRHYDE_POSTPROCESS_MANAGER_H
#define MRHYDE_POSTPROCESS_MANAGER_H

#include "trilinos.hpp"
#include "preferences.hpp"
#include "meshInterface.hpp"
#include "physicsInterface.hpp"
#include "discretizationInterface.hpp"
#include "assemblyManager.hpp"
#include "parameterManager.hpp"
#include "multiscaleManager.hpp"
#include "linearAlgebraInterface.hpp"
#include "MrHyDE_OptVector.hpp"
#include "postprocessTools.hpp"
#include "MrHyDE_Debugger.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>

#if defined(MrHyDE_ENABLE_FFTW)
#include "fftInterface.hpp"
#endif

namespace MrHyDE {

/**
 * @class PostprocessManager
 * @brief Handles postprocessing tasks such as computing errors, fluxes, objectives,
 *        and integrated quantities.
 *
 * @tparam Node  Kokkos node type
 */
template<class Node>
class PostprocessManager {
  
  typedef Tpetra::MultiVector<ScalarT,LO,GO,Node> LA_MultiVector; /**< MultiVector alias */
  typedef Teuchos::RCP<LA_MultiVector>            vector_RCP;     /**< RCP to MultiVector */
  
public:
  
  /**
   * @brief Minimal constructor
   * @param Comm_     MPI communicator
   * @param settings_ User-provided settings
   * @param mesh_     Mesh interface
   * @param disc_     Discretization interface
   * @param phys_     Physics interface
   * @param assembler_ Assembly manager
   */
  PostprocessManager(const Teuchos::RCP<MpiComm> & Comm_,
                     Teuchos::RCP<Teuchos::ParameterList> & settings_,
                     Teuchos::RCP<MeshInterface> & mesh_,
                     Teuchos::RCP<DiscretizationInterface> & disc_,
                     Teuchos::RCP<PhysicsInterface> & phys_,
                     Teuchos::RCP<AssemblyManager<Node> > & assembler_);
  
  /**
   * @brief Full constructor including multiscale and parameter managers
   */
  PostprocessManager(const Teuchos::RCP<MpiComm> & Comm_,
                     Teuchos::RCP<Teuchos::ParameterList> & settings_,
                     Teuchos::RCP<MeshInterface> & mesh_,
                     Teuchos::RCP<DiscretizationInterface> & disc_,
                     Teuchos::RCP<PhysicsInterface> & phys_,
                     Teuchos::RCP<MultiscaleManager> & multiscale_manager_,
                     Teuchos::RCP<AssemblyManager<Node> > & assembler_,
                     Teuchos::RCP<ParameterManager<Node> > & params_);
  
  /**
   * @brief General setup routine
   */
  void setup();
  
  /**
   * @brief Registers true solution expressions from input file
   * @param true_solns Parameter list of true solutions
   * @param types      Variable types per block
   * @param block      Block index
   * @return List of (variable, expression) pairs
   */
  vector<std::pair<string,string> > addTrueSolutions(Teuchos::ParameterList & true_solns,
                                                     vector<vector<vector<string> > > & types,
                                                     const int & block);
  
  /**
   * @brief Records solution fields for postprocessing
   * @param current_soln Current solution vectors
   * @param current_time Current time value
   * @param stepnum      Time step number
   * @param deltat       Time step size, used by the DFT accumulators and the sensors
   */
  void record(vector<vector_RCP> & current_soln, const ScalarT & current_time,
              const int & stepnum, const ScalarT & deltat);

  /**
   * @brief Records solution fields, with separate states for storage and for output
   * @param current_soln States stored for the adjoint, written by writeStateToFile and used for the
   *                     objectives and responses
   * @param current_time Current time value
   * @param stepnum      Time step number
   * @param deltat       Time step size, used by the DFT accumulators and the sensors
   * @param output_soln  States used for the exodus output, the DFT accumulators (NF2FF, lumped
   *                     ports), errors, flux responses, integrated quantities, weighted norm and sensors
   */
  void record(vector<vector_RCP> & current_soln, const ScalarT & current_time,
              const int & stepnum, const ScalarT & deltat, vector<vector_RCP> & output_soln);

  /**
   * @brief As above, with a third list of states for the objectives and responses
   * @param objective_soln States used for the objectives and responses
   */
  void record(vector<vector_RCP> & current_soln, const ScalarT & current_time,
              const int & stepnum, const ScalarT & deltat, vector<vector_RCP> & output_soln,
              vector<vector_RCP> & objective_soln);
  
  /**
   * @brief Reports all collected postprocessing data
   */
  void report();
  
  /**
   * @brief Computes error quantities between numerical and true solutions
   */
  void computeError(vector<vector_RCP> & current_soln, const ScalarT & current_time);
  
  /**
   * @brief Computes flux-based responses
   */
  void computeFluxResponse(vector<vector_RCP> & current_soln, const ScalarT & current_time);
  
  /**
   * @brief Computes integrated quantities requested in the input file
   * @param current_soln Current solution vectors
   * @param current_time Current simulation time
   */
  void computeIntegratedQuantities(vector<vector_RCP> & current_soln, const ScalarT & current_time);
  
  /**
   * @brief Computes objective function values
   */
  void computeObjective(vector<vector_RCP> & current_soln, const ScalarT & current_time);
  
  
  /**
   * @brief Resets objective accumulators
   */
  void resetObjectives();

  /**
   * @brief Resets error accumulators
   */
  void resetErrors();
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Reports the current value of the objective function.
   *
   * @param[out] objectiveval  The computed value of the objective function.
   */
  void reportObjective(ScalarT & objectiveval);

  // ========================================================================================
  // ========================================================================================

  /**
   * @brief Prints per-term unweighted magnitudes gathered during a forward
   *        solve when the "Do magnitude check" flag is active. Rank 0 only.
   */
  void reportUnweightedMagnitudes();
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Computes the gradient of the objective with respect to parameters.
   *
   * @param[in]  current_soln  Current solution vectors (per block and variable).
   * @param[in]  current_time  Current simulation time.
   * @param[in]  deltat        Time step size.
   * @param[out] objectiveval  Objective value equipped with derivative information (DFAD).
   */
  void computeObjectiveGradParam(vector<vector_RCP> & current_soln,
                                 const ScalarT & current_time,
                                 const ScalarT & deltat,
                                 DFAD & objectiveval);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Computes the parameter gradient contribution for a specific objective.
   *
   * @tparam EvalT             Evaluation type (Residual, Jacobian, etc.).
   *
   * @param[in]  obj           Objective index.
   * @param[in]  current_soln  Current solution vectors.
   * @param[in]  current_time  Current simulation time.
   * @param[in]  deltat        Time step size.
   * @param[in]  wset          Workset for local assembly.
   * @param[in]  fman          Function manager for evaluating objective expressions.
   *
   * @return The objective contribution with derivative information as DFAD.
   */
  template<class EvalT>
  DFAD computeObjectiveGradParam(const size_t & obj,
                                 vector<vector_RCP> & current_soln,
                                 const ScalarT & current_time,
                                 const ScalarT & deltat,
                                 Teuchos::RCP<Workset<EvalT> > & wset,
                                 Teuchos::RCP<FunctionManager<EvalT> > & fman);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Computes gradient of the objective with respect to the solution vector (state).
   *
   * @param[in]  set           Block or physics set index.
   * @param[in]  current_soln  Current solution vector for the set.
   * @param[in]  current_time  Current simulation time.
   * @param[in]  deltat        Time step size.
   * @param[out] grad          Output gradient vector.
   */
  void computeObjectiveGradState(const size_t & set,
                                 const vector_RCP & current_soln,
                                 const ScalarT & current_time,
                                 const ScalarT & deltat,
                                 vector_RCP & grad);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Computes the state gradient contribution for a specific objective.
   *
   * @tparam EvalT             Evaluation type.
   *
   * @param[in]  set           Block/set index.
   * @param[in]  obj           Objective index.
   * @param[in]  current_soln  Current solution vector.
   * @param[in]  current_time  Current simulation time.
   * @param[in]  deltat        Time step size.
   * @param[out] grad          Output gradient vector.
   * @param[in]  wset          Workset for element computations.
   * @param[in]  fman          Function manager for objective evaluation.
   */
  template<class EvalT>
  void computeObjectiveGradState(const size_t & set,
                                 const size_t & obj,
                                 const vector_RCP & current_soln,
                                 const ScalarT & current_time,
                                 const ScalarT & deltat,
                                 vector_RCP & grad,
                                 Teuchos::RCP<Workset<EvalT> > & wset,
                                 Teuchos::RCP<FunctionManager<EvalT> > & fman);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Computes weighted norms of the solution, as specified in the input file.
   *
   * @param[in] current_soln  Current multi-block solution vectors.
   */
  void computeWeightedNorm(vector<vector_RCP> & current_soln);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Computes sensor-based quantities from the solution.
   *
   * @param[in] current_soln  Current solution vectors.
   * @param[in] current_time  Current time.
   */
  void computeSensorSolution(vector<vector_RCP> & current_soln,
                             const ScalarT & current_time, const ScalarT & deltat);

  /**
   * @brief Accumulates electric-field DFT data used by the NF2FF output.
   */
  void accumulateNF2FF(vector<vector_RCP> & current_soln,
                       const ScalarT & current_time, const ScalarT & deltat);

  /**
   * @brief Writes NF2FF data to the configured CSV file.
   */
  void writeNF2FF();

  /**
   * @brief Accumulates frequency-domain field data used by lumped-port parameters.
   */
  void accumulateLumpedPortParameters(vector<vector_RCP> & current_soln,
                                      const ScalarT & current_time,
                                      const ScalarT & deltat);

  /**
   * @brief Writes lumped-port parameters to the configured CSV file.
   */
  void writeLumpedPortParameters();
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Computes sensitivities of objectives with respect to parameters using adjoints.
   *
   * @param[in]  u            Forward solution values.
   * @param[in]  sol_stage    Stage solution values (Runge–Kutta, etc.).
   * @param[in]  sol_prev     Previous time-step solutions.
   * @param[in]  adjoint      Adjoint solution vectors.
   * @param[in]  current_time Current time.
   * @param[in]  tindex       Time-step index.
   * @param[in]  deltat       Time-step size.
   * @param[out] gradient     Output gradient container for optimization.
   */
  void computeSensitivities(vector<vector_RCP> & u,
                            vector<vector_RCP> & sol_stage,
                            vector<vector_RCP> & sol_prev,
                            vector<vector_RCP> & adjoint,
                            const ScalarT & current_time,
                            const int & tindex,
                            const ScalarT & deltat,
                            MrHyDE_OptVector & gradient);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Computes the dual-weighted residual (DWR) error indicator.
   *
   * @param[in] u            Forward solution.
   * @param[in] adjoint      Adjoint solution.
   * @param[in] current_time Current time.
   * @param[in] tindex       Time-step index.
   * @param[in] deltat       Time-step size.
   *
   * @return Dual-weighted residual value.
   */
  ScalarT computeDualWeightedResidual(vector<vector_RCP> & u,
                                      vector<vector_RCP> & adjoint,
                                      const ScalarT & current_time,
                                      const int & tindex,
                                      const ScalarT & deltat);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Computes discrete sensitivities (dJ/du) useful for optimization or DWR.
   *
   * @param[in] u            Forward solution.
   * @param[in] adjoint      Adjoint solution.
   * @param[in] current_time Current time.
   * @param[in] tindex       Time-step index.
   * @param[in] deltat       Time-step size.
   *
   * @return A multivector containing discrete sensitivity values.
   */
  Teuchos::RCP<Tpetra::MultiVector<ScalarT,LO,GO,Node> >
  computeDiscreteSensitivities(vector<vector_RCP> & u,
                               vector<vector_RCP> & adjoint,
                               const ScalarT & current_time,
                               const int & tindex,
                               const ScalarT & deltat);

  // Once per run: refuses objective and regularization functions the explicit adjoint does not differentiate
  string checkExplicitForms(vector_RCP & E_over, vector_RCP & B_over, vector_RCP & p_over, const ScalarT & eps,
                            const ScalarT & mu, const bool & adjoint, const bool & print);

  /**
   * @brief AD-free state gradient of the EM-energy 'integrated control' objectives (explicit split adjoint).
   *        grad += sum_obj weight*scale*int_{obj block} u.v over the objective's quadrature, i.e.,
   *        the gradient of weight*int 0.5*c*|u|^2 with scale = dt*c (c = eps for E, 1/mu for B).
   *
   * @param[in] set     Physics set (single vector-valued variable).
   * @param[in] sol     State of the set (overlapped).
   * @param[in] scale   dt times the coefficient of |u|^2/2 in the objective.
   * @param[in,out] grad Gradient (owned map of set), summed into.
   */
  void addEnergyObjectiveGradState(const size_t & set, vector_RCP & sol, const ScalarT & scale,
                                   vector_RCP & grad);

  /**
   * @brief AD-free end-point term of the EM-energy objective (explicit split, second order): adds
   *        weight*scale*int_block |u|^2/2 to objective_end_term of every integrated control objective with
   *        a nonzero weight (summed over ranks), as addEnergyObjectiveGradState differentiates it.
   *
   * @param[in] set   Physics set (single vector-valued variable).
   * @param[in] sol   State of the set (overlapped).
   * @param[in] scale Time weight times the coefficient of |u|^2/2 (e.g. +-dt/2 eps).
   */
  void addEnergyEndTerm(const size_t & set, vector_RCP & sol, const ScalarT & scale);

  /**
   * @brief AD-free control transpose (explicit split adjoint): sens = scale*int curl(phi_k).mu_E over the
   *        blocks where the current is curl(<discretized parameter>), i.e., scale*F^T mu_E.
   *
   * @param[in] muE    E-space vector (overlapped).
   * @param[in] scale  Scale factor (-1/eps for the 3D maxwell module).
   * @param[in] control_block  Per block, whether its current is curl(<discretized parameter>).
   * @param[out] sens  Result (owned parameter map, overwritten).
   */
  void computeControlTranspose(vector_RCP & muE, const ScalarT & scale, const vector<bool> & control_block,
                               vector_RCP & sens);

  /**
   * @brief AD-free gradient of the volume regularizations (explicit split adjoint), identified by name:
   *        'l2reg' = 0.5*|p|^2 and 'curlreg' = 0.5*|curl p|^2. Adds
   *        scale*regwt*int p.phi_k (l2reg) or scale*regwt*int curl(p).curl(phi_k) (curlreg) over the
   *        blocks of the objective that owns the regularization. Linear in p, so p = v gives R''v.
   *
   * @param[in] p_over  Discretized parameter (overlapped), e.g. one dynamic slot.
   * @param[in] scale   Time weight of the slot (dt).
   * @param[in,out] grad Gradient (owned parameter map), summed into.
   */
  void addRegularizationGradParam(vector_RCP & p_over, const ScalarT & scale, vector_RCP & grad);

  // ========================================================================================
  // ========================================================================================

  /**
   * @brief Writes the current solution fields to output (Exodus, HDF5, etc.).
   *
   * @param[in] current_soln Current block-structured solution.
   * @param[in] current_time Current time.
   */
  void writeSolution(vector<vector_RCP> & current_soln,
                     const ScalarT & current_time);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Writes optimization-related output such as intermediate solutions.
   *
   * @param[in] numEvaluations Number of objective evaluations performed.
   */
  void writeOptimizationSolution(const int & numEvaluations);
  
#if defined(MrHyDE_ENABLE_HDSA)
  /**
   * @brief Writes optimization solution to a specific file.
   *
   * @param[in] filename  Output file name.
   */
  void writeOptimizationSolution(const string & filename);
#endif
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Adds random noise to a value (used for synthetic measurements).
   *
   * @param[in] stdev  Standard deviation of noise.
   *
   * @return Value perturbed by Gaussian noise.
   */
  ScalarT makeSomeNoise(ScalarT stdev);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Parses and constructs objective function evaluators for a given block.
   *
   * @param[in] obj_funs  User-specified objective function parameter list.
   * @param[in] block     Block index.
   */
  void addObjectiveFunctions(Teuchos::ParameterList & obj_funs,
                             const size_t & block);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Parses and constructs flux response function evaluators for a block.
   *
   * @param[in] flux_resp  Parameter list of flux responses.
   * @param[in] block      Block index.
   */
  void addFluxResponses(Teuchos::ParameterList & flux_resp,
                        const size_t & block);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Parses integrated quantity definitions and constructs the objects.
   *
   * @param[in]  iqs    Parameter list defining integrated quantities.
   * @param[in]  block  Block on which IQs are defined.
   *
   * @return Vector of integrated quantity structures created for the block.
   */
  vector<integratedQuantity>
  addIntegratedQuantities(Teuchos::ParameterList & iqs,
                          const size_t & block);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Adds integrated quantities required by the physics module for a given block.
   *
   * This version is used when the physics module provides a list of integrand names
   * and types. Each entry describes a quantity that must be integrated over the block.
   *
   * @param[in] integrandsNamesAndTypes
   *        A vector of {name, type} pairs describing each integrated quantity
   *        required by the physics module.
   * @param[in] block
   *        Index of the mesh block on which the integrated quantities are defined.
   *
   * @return Vector of integratedQuantity objects created for the block.
   */
  vector<integratedQuantity>
  addIntegratedQuantities(vector<vector<string>> & integrandsNamesAndTypes,
                          const size_t & block);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Retrieves extra cell-based fields defined by the physics or discretization.
   *
   * @param[in] block
   *        Index of the mesh block.
   * @param[in] wts
   *        Compressed view of quadrature weights or related data.
   *
   * @return A 2D view (cell × field) containing evaluated cell-level quantities.
   */
  View_Sc2 getExtraCellFields(const int & block,
                              CompressedView<View_Sc2> & wts);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Computes derived quantities (e.g., fluxes, invariants) for a block.
   *
   * @param[in] block
   *        Index of the mesh block.
   * @param[in] wts
   *        Compressed quadrature weight view used for integration.
   *
   * @return A 2D view storing the evaluated derived quantities.
   */
  View_Sc2 getDerivedQuantities(const int & block,
                                CompressedView<View_Sc2> & wts);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Adds all sensor definitions specified in the user input file.
   *
   * This initializes sensor locations, basis forms, and storage for sensor responses.
   */
  void addSensors();
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Imports sensor point locations and values from an Exodus file.
   *
   * @param[in] objID
   *        Objective index associated with these sensors.
   */
  void importSensorsFromExodus(const int & objID);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Imports sensor data from a set of user-provided files.
   *
   * @param[in] objID
   *        Objective index whose sensors are loaded.
   */
  void importSensorsFromFiles(const int & objID);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Populates sensor locations on a structured grid specified by the user.
   *
   * @param[in] objID
   *        Objective identifier for which grid-based sensors are generated.
   */
  void importSensorsOnGrid(const int & objID);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Populates sensor locations at the quadrature points
   *
   * @param[in] objID
   *        Objective identifier for which grid-based sensors are generated.
   */
  void importSensorsOnQuadrature(const int & objID);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Populates sensor locations at the boundary quadrature pts
   *
   * @param[in] objID
   *        Objective identifier for which grid-based sensors are generated.
   */
  void importSensorsOnBndryQuadrature(const int & objID);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Computes the basis representation for a set of sensors.
   *
   * This precomputes shape function values or other basis data used when mapping
   * solution fields to sensor points.
   *
   * @param[in] objID
   *        Objective index for which basis data is constructed.
   */
  void computeSensorBasis(const int & objID);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Locates sensor points within mesh elements.
   *
   * @param[in]  block        Mesh block index.
   * @param[in]  checkprocs       Make sure only one proc owns sensor (sometimes false)
   * @param[in]  spts_host    Host view of sensor point coordinates.
   * @param[out] spts_owners  Output: cell/element ownership for each sensor point.
   * @param[out] spts_found   Output: Boolean flags indicating whether points were found.
   */
  void locateSensorPoints(const int & block,
                          const bool & checkprocs,
                          Kokkos::View<ScalarT**,HostDevice> spts_host,
                          Kokkos::View<int*[2],HostDevice> spts_owners,
                          Kokkos::View<bool*,HostDevice> spts_found);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Changes the Exodus output file used for storing postprocessing results.
   *
   * @param[in] newfile
   *        Name of the new Exodus output file.
   */
  void setNewExodusFile(string & newfile);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Saves the value of the objective function for later reporting.
   *
   * @param[in] objVal
   *        Objective value to be recorded.
   */
  void saveObjectiveData(const ScalarT & objVal);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Saves the full objective gradient vector used by optimization routines.
   *
   * @param[in] gradient
   *        Gradient stored in an optimization vector wrapper.
   */
  void saveObjectiveGradientData(const MrHyDE_OptVector & gradient);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Collects and returns all current response function values.
   *
   * @return Array of response values (one entry per response).
   */
  Teuchos::Array<ScalarT> collectResponses();
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Sets the internal time-step index for postprocessing operations.
   *
   * @param[in] ctime
   *        New time-step index.
   */
  void setTimeIndex(const int & ctime);
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Resets stored solution fields between time steps or evaluations.
   */
  void resetSolutions();
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Writes quadrature-related data (element integrals, weights, etc.) to output.
   */
  void writeQuadratureData();
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Writes boundary quadrature data, typically used in flux or boundary integral outputs.
   */
  void writeBoundaryQuadratureData();
  
  // ========================================================================================
  // ========================================================================================
  
  /**
   * @brief Completes any remaining initialization after all postprocessing inputs are parsed.
   *
   * This should be called after sensors, derived quantities, and integrated quantities
   * have been added.
   */
  void completeSetup();
  
  void setForwardStates(vector<vector<vector_RCP> > & fwd_states, vector<ScalarT> & times);
  
  Teuchos::RCP<MpiComm> Comm; ///< MPI communicator used throughout the postprocessing module.
  Teuchos::RCP<MeshInterface> mesh; ///< Mesh interface providing access to mesh blocks, sets, and geometry.
  Teuchos::RCP<DiscretizationInterface> disc; ///< Discretization interface used for finite element or finite volume data.
  Teuchos::RCP<PhysicsInterface> physics; ///< Physics interface providing PDE operators and physical models.
  Teuchos::RCP<AssemblyManager<Node>> assembler; ///< Assembler for residuals, Jacobians, and operators.
  Teuchos::RCP<ParameterManager<Node>> params; ///< Parameter manager for optimization/UQ parameters.
  Teuchos::RCP<MultiscaleManager> multiscale_manager; ///< Manager for multiscale coupled models.
  Teuchos::RCP<LinearAlgebraInterface<Node>> linalg; ///< Linear algebra interface for vectors, matrices, solvers.
  Teuchos::RCP<MrHyDE_Debugger> debugger; ///< Debugger utility for logging and inspection.
  Teuchos::RCP<Teuchos::ParameterList> settings; ///< User-defined and internal settings.
  
  vector<objective> objectives; ///< List of defined objective terms.
  vector<regularization> regularizations; ///< Regularization contributions to objectives.
  vector<Teuchos::RCP<SolutionStorage<Node>>> soln, adj_soln, incr_soln, incr_adj_soln, datagen_soln; ///< Solution storage objects.
  
  bool save_solution = false; ///< Whether to write primal solutions.
  bool save_adjoint_solution = false; ///< Whether to write adjoint solutions.
  bool is_incremental = false; ///< When true, record() routes to incr_soln and skips objective/output side effects.
  bool is_incremental_adjoint = false; ///< When true, adjoint transient loop reads state from incr_soln.
  bool soln_checkpointed = false; ///< The adjoint recomputes the state from checkpoints, so record() does not store soln.
  bool incr_soln_checkpointed = false; ///< The second-order adjoint recomputes the tangent from checkpoints, so record() does not store incr_soln.
  
  vector<fluxResponse> fluxes; ///< Flux responses computed on boundaries.
  vector<vector<integratedQuantity>> integratedQuantities; ///< Integrated quantities for each block.
  
  ScalarT record_start; ///< Start time for data recording.
  ScalarT record_stop; ///< Stop time for data recording.
  ScalarT exodus_record_start; ///< Exodus output start time.
  ScalarT exodus_record_stop; ///< Exodus output stop time.
  
  bool compute_objective; ///< Whether to compute objective values.
  bool magnitude_check_active = false; ///< When true, computeObjective stores per-term unweighted values.
  bool compute_flux_response; ///< Whether to compute flux responses.
  bool compute_integrated_quantities; ///< Whether to compute integrated quantities.
  bool write_solution_to_file;
  string solution_storage_file;
  ScalarT discrete_objective_scale_factor; ///< Scaling factor for the discrete objective.
  
  vector<vector<string>> extrafields_list, extracellfields_list, derivedquantities_list; ///< Extra field names requested by the user.
  
  vector<ScalarT> weighted_norms; ///< Weighted norms used for error or misfit.
  vector<vector_RCP> norm_wts; ///< Weight vectors for norm computations.
  vector_RCP reg_grad_over, reg_grad_owned; ///< Work vectors reused by addRegularizationGradParam.
  vector<vector<View_Sc3>> reg_elem_mats; ///< Regularization element matrices per objective and group (addRegularizationGradParam).
  bool have_reg_elem_mats = false; ///< Whether reg_elem_mats has been built.
  bool explicit_forms_checked = false; ///< Whether checkExplicitForms has run.
  bool have_norm_weights = false; ///< Whether norm weights have been initialized.
  
  bool compute_response, write_response, compute_error, compute_subgrid_error, compute_weighted_norm; ///< Flags for various postprocessing tasks.
  bool compute_objective_grad_param, write_objective_to_file;
  bool write_solution, write_subgrid_solution, write_HFACE_variables, write_optimization_solution, write_subgrid_model; ///< Output control flags.
  bool write_qdata, write_bqdata; ///< Flags for writing quadrature data.
  string objective_storage_file;
  
  int write_frequency, exodus_write_frequency, write_group_number, write_database_id; ///< Solution write frequency and grouping.
  
  std::string exodus_filename, cellfield_reduction; ///< Exodus output filename and reduction strategy.
  
  int dimension; ///< Spatial dimension.
  int numNodesPerElem; ///< Number of nodes per element.
  int numCells; ///< Number of domain cells.
  size_t numBlocks; ///< Number of mesh blocks.
  int time_index = 0; ///< Current time index.
  
  bool have_sensor_data, save_sensor_data, write_dakota_output, isTD, store_sensor_solution; ///< Sensor and time-dependent flags.
  
  std::string sname, fileoutput, objective_file, objective_grad_file; ///< Output filenames.
  ScalarT stddev; ///< Standard deviation for UQ or noise models.
  size_type global_num_sensors; ///< Total number of sensors.
  
  std::vector<std::string> blocknames, setnames, sideSets, error_types, subgrid_error_types; ///< Various name lists.
  
  std::vector<std::vector<Kokkos::View<ScalarT*,HostDevice>>> errors; ///< Error metrics per time/block.
  std::vector<Kokkos::View<ScalarT**,HostDevice>> responses; ///< Sensor responses.
  std::vector<std::vector<std::vector<Kokkos::View<ScalarT*,HostDevice>>>> subgrid_errors; ///< Subgrid model errors.
  
  int numsteps; ///< Number of steps in the simulation.
  std::vector<std::vector<std::vector<std::string>>> varlist; ///< Variable lists per set/block.
  
  std::string response_type, error_type, append; ///< Output naming flags.
  std::vector<ScalarT> plot_times, response_times, error_times; ///< Time vectors.
  
  int verbosity; ///< Verbosity level.
  
  std::vector<std::vector<std::pair<std::string,std::string>>> error_list; ///< Error variable lists.
  std::vector<std::vector<std::vector<std::pair<std::string,std::string>>>> subgrid_error_lists; ///< Subgrid error variable lists.
  
#if defined(MrHyDE_ENABLE_FFTW)
  Teuchos::RCP<fftInterface> fft; ///< FFT interface.
#endif
  
#if defined(MrHyDE_ENABLE_HDSA)
  bool hdsa_solop; ///< Whether HDSA is active.
  vector<Teuchos::RCP<SolutionStorage<Node>>> hdsa_solop_data; ///< HDSA output data.
#endif
  
  bool is_hdsa_analysis; ///< Whether HDSA analysis is performed.
  
  struct NF2FFSurfaceGroup {
    size_t block = 0;
    size_t group = 0;
    Kokkos::View<ScalarT *****, AssemblyDevice> electric_E_dft;
  };

  struct NF2FFPort {
    string name;
    string block_name;
    size_t block = 0;
    ScalarT polarization_x = 0.0;
    ScalarT polarization_y = 0.0;
    ScalarT polarization_z = 1.0;
    ScalarT impedance = 50.0;
    ScalarT amplitude = 1.0;
    ScalarT volume = 0.0;
    ScalarT height = 0.0;
    ScalarT area = 0.0;
    ScalarT conductivity = 0.0;
    ScalarT tau = 0.0;
    ScalarT offset = 0.0;
    ScalarT carrier_frequency = 0.0;
    string source_type = "gaussian derivative";
    vector<std::complex<ScalarT> > source_dft;
  };

  struct NF2FFPortGroup {
    size_t port = 0;
    size_t block = 0;
    size_t group = 0;
    Kokkos::View<ScalarT *****, AssemblyDevice> electric_E_dft;
  };

  struct LumpedPortParameterSurfaceGroup {
    size_t block = 0;
    size_t group = 0;
    Kokkos::View<ScalarT *****, AssemblyDevice> electric_E_dft;
  };

  struct LumpedPortParameterPortGroup {
    size_t port = 0;
    size_t block = 0;
    size_t group = 0;
    Kokkos::View<ScalarT *****, AssemblyDevice> electric_E_dft;
  };

  struct LumpedPortParameterVolumeGroup {
    size_t block = 0;
    size_t group = 0;
    Kokkos::View<ScalarT *****, AssemblyDevice> field_dft;
    Kokkos::View<ScalarT ***, AssemblyDevice> storage_coefficients;
    Kokkos::View<ScalarT ***, AssemblyDevice> loss_coefficients;
    Kokkos::View<ScalarT **, AssemblyDevice> radiation_coefficients;
    bool material_coefficients_initialized = false;
  };

  struct LumpedPortParameterSettings {
    bool save = false;
    bool save_stored_energy_q = false;
    string output_file = "Results/LumpedPort";
    int nfrequency = 1;
    ScalarT min_frequency = 0.0;
    ScalarT max_frequency = 0.0;
    vector<ScalarT> frequencies;
    Kokkos::View<ScalarT *, AssemblyDevice> frequency_device;
    string radiation_sideset;
    bool has_radiation_surface = false;
    ScalarT radiation_c0 = 0.0;
    ScalarT radiation_eta0 = 0.0;
    bool radiation_constants_initialized = false;
    bool radiation_materials_initialized = false;
  };

  struct NF2FFSettings {
    bool save = false;
    string mode = "scattering";
    string sideset = "abc";
    string output_file = "Results/nf2ff";
    int nfrequency = 1;
    int ntheta = 1;
    int nphi = 1;
    ScalarT min_frequency = 0.0;
    ScalarT max_frequency = 0.0;
    ScalarT min_theta = 0.0;
    ScalarT max_theta = 0.0;
    ScalarT min_phi = 0.0;
    ScalarT max_phi = 0.0;
    vector<ScalarT> frequencies;
    Kokkos::View<ScalarT *, AssemblyDevice> frequency_device;
    vector<std::complex<ScalarT> > source_te_dft;
    vector<std::complex<ScalarT> > source_tm_dft;
    ScalarT source_amplitude = 0.0;
    ScalarT source_te = 0.0;
    ScalarT source_tm = 0.0;
    ScalarT c0 = 0.0;
    ScalarT eta0 = 0.0;
    string manual_incident_sideset;
    int automatic_planewave_index = -1;
    int automatic_planewave_count = 0;
    bool constants_initialized = false;
    bool scattering_source_initialized = false;
  };

  NF2FFSettings nf2ff;
  vector<NF2FFSurfaceGroup> nf2ff_surface_groups;
  vector<NF2FFPort> nf2ff_ports;
  vector<NF2FFPortGroup> nf2ff_port_groups;

  LumpedPortParameterSettings lumped_port_parameters;
  vector<NF2FFPort> lumped_port_parameter_ports;
  vector<LumpedPortParameterSurfaceGroup> lumped_port_parameter_surface_groups;
  vector<LumpedPortParameterPortGroup> lumped_port_parameter_port_groups;
  vector<LumpedPortParameterVolumeGroup> lumped_port_parameter_volume_groups;

private:

  /**
   * @brief Returns true when the current sample belongs in the active DFT window.
   */
  bool useCurrentTimeForDFT(const vector<NF2FFPort> & ports,
                            const ScalarT & current_time) const;
  
  Teuchos::RCP<Teuchos::Time> computeErrorTimer = Teuchos::TimeMonitor::getNewCounter("MrHyDE::Postprocess::computeError"); ///< Timer for error computation.
  Teuchos::RCP<Teuchos::Time> writeSolutionTimer = Teuchos::TimeMonitor::getNewCounter("MrHyDE::Postprocess::writeSolution"); ///< Timer for solution writing.
  Teuchos::RCP<Teuchos::Time> writeSolutionSolIPTimer = Teuchos::TimeMonitor::getNewCounter("MrHyDE::Postprocess::writeSolution - solution to ip"); ///< Timer for IP solution writing.
  Teuchos::RCP<Teuchos::Time> objectiveTimer = Teuchos::TimeMonitor::getNewCounter("MrHyDE::Postprocess::computeObjective()"); ///< Timer for objective computation.
  Teuchos::RCP<Teuchos::Time> sensorSolutionTimer = Teuchos::TimeMonitor::getNewCounter("MrHyDE::Postprocess::computeSensorSolution()"); ///< Timer for sensor solution computation.
  Teuchos::RCP<Teuchos::Time> reportTimer = Teuchos::TimeMonitor::getNewCounter("MrHyDE::Postprocess::report()"); ///< Timer for reporting.
  Teuchos::RCP<Teuchos::Time> computeWeightedNormTimer = Teuchos::TimeMonitor::getNewCounter("MrHyDE::Postprocess::computeWeightedNorm()"); ///< Timer for weighted norm computation.
  Teuchos::RCP<Teuchos::Time> computeGradientTimer = Teuchos::TimeMonitor::getNewCounter("MrHyDE::Postprocess::computeSensitivities()"); ///< Timer for
  Teuchos::RCP<Teuchos::Time> computeDiscreteGradientTimer = Teuchos::TimeMonitor::getNewCounter("MrHyDE::Postprocess::computeDiscreteSensitivities()"); ///< Timer for
  Teuchos::RCP<Teuchos::Time> objectiveGradParamTimer = Teuchos::TimeMonitor::getNewCounter("MrHyDE::Postprocess::computeObjectiveGradParam()"); ///< Timer for objective computation.
  Teuchos::RCP<Teuchos::Time> objectiveGradStateTimer = Teuchos::TimeMonitor::getNewCounter("MrHyDE::Postprocess::computeObjectiveGradState()"); ///< Timer for objective computation.
  Teuchos::RCP<Teuchos::Time> regGradParamTimer = Teuchos::TimeMonitor::getNewCounter("MrHyDE::Postprocess::addRegularizationGradParam()"); ///< Timer for the AD-free regularization gradient.
  
};
}


#endif
