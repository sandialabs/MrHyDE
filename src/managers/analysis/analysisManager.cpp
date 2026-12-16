/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for
 large-scale multiphysics and multiscale systems.

 Questions? Contact Tim Wildey (tmwilde@sandia.gov)
 ************************************************************************/

#include "analysisManager.hpp"
#include "physicsInterface.hpp"
#include "discretizationInterface.hpp"
#include "uqManager.hpp"
#include "data.hpp"
#include "MrHyDE_Objective.hpp"
#include "MrHyDE_Stochastic_Objective.hpp"
#include "MrHyDE_OptVector.hpp"
#include "MrHyDE_Sample_Set_Reader.hpp"
#include "MrHyDE_HessianOperator.hpp"
#include "paramRieszUtil.hpp"
#include "parameterFile.hpp"
#include <dirent.h>
#include "AnasaziBasicEigenproblem.hpp"
#include "AnasaziBlockKrylovSchurSolMgr.hpp"
#include "AnasaziTpetraAdapter.hpp"
#include "ROL_LineSearchStep.hpp"
#include "ROL_Algorithm.hpp"
#include "ROL_Bounds.hpp"
#include "ROL_TrustRegionStep.hpp"
#include "ROL_Solver.hpp"
#include "ROL_StochasticProblem.hpp"

#include "MrHyDE_TeuchosBatchManager.hpp"
#include "ROL_MonteCarloGenerator.hpp"
#include "ROL_DistributionFactory.hpp"

#if defined(MrHyDE_ENABLE_HDSA)
#include "HDSA_Driver_MrHyDE.hpp"
#endif

#if defined(MrHyDE_ENABLE_PDRISK)
#include "ROL_PrimalDualRisk.hpp"
#endif

using namespace MrHyDE;

#include "analysisManager_construct.hpp"
#include "analysisManager_solve.hpp"
#include "analysisManager_hessian.hpp"
#include "analysisManager_util.hpp"

