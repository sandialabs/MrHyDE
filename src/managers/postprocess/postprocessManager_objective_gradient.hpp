/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for
 large-scale multiphysics and multiscale systems.

 Questions? Contact Tim Wildey (tmwilde@sandia.gov)
 ************************************************************************/

// ========================================================================================
// ========================================================================================

// Helper function to save data
template <class Node>
void PostprocessManager<Node>::saveObjectiveGradientData(const MrHyDE_OptVector &gradient)
{
  if (Comm->getRank() != 0)
    return;
  if (objective_grad_file.length() > 0)
  {
    std::ofstream obj_grad_out{objective_grad_file};
    TEUCHOS_TEST_FOR_EXCEPTION(!obj_grad_out.is_open(), std::runtime_error, "Could not open file to print objective gradient value");
    gradient.print(obj_grad_out);
  }
}

// ========================================================================================
// ========================================================================================

template <class Node>
void PostprocessManager<Node>::computeObjectiveGradParam(vector<vector_RCP> &current_soln,
                                                         const ScalarT &current_time,
                                                         const ScalarT &dt,
                                                         DFAD &objectiveval)
{

  debugger->print(1, "******** Starting PostprocessManager::computeObjectiveGradParam ...");

  if (compute_objective_grad_param) {
#ifndef MrHyDE_NO_AD
    for (size_t r = 0; r < objectives.size(); ++r)
    {
      DFAD newobj = 0.0;
      size_t block = objectives[r].block;
      
      if (assembler->type_AD == -1)
      {
        newobj = this->computeObjectiveGradParam(r, current_soln, current_time, dt,
                                                 assembler->wkset_AD[block],
                                                 assembler->function_managers_AD[block]);
      }
      else if (assembler->type_AD == 2)
      {
        newobj = this->computeObjectiveGradParam(r, current_soln, current_time, dt,
                                                 assembler->wkset_AD2[block],
                                                 assembler->function_managers_AD2[block]);
      }
      else if (assembler->type_AD == 4)
      {
        newobj = this->computeObjectiveGradParam(r, current_soln, current_time, dt,
                                                 assembler->wkset_AD4[block],
                                                 assembler->function_managers_AD4[block]);
      }
      else if (assembler->type_AD == 8)
      {
        newobj = this->computeObjectiveGradParam(r, current_soln, current_time, dt,
                                                 assembler->wkset_AD8[block],
                                                 assembler->function_managers_AD8[block]);
      }
      else if (assembler->type_AD == 16)
      {
        newobj = this->computeObjectiveGradParam(r, current_soln, current_time, dt,
                                                 assembler->wkset_AD16[block],
                                                 assembler->function_managers_AD16[block]);
      }
      else if (assembler->type_AD == 18)
      {
        newobj = this->computeObjectiveGradParam(r, current_soln, current_time, dt,
                                                 assembler->wkset_AD18[block],
                                                 assembler->function_managers_AD18[block]);
      }
      else if (assembler->type_AD == 24)
      {
        newobj = this->computeObjectiveGradParam(r, current_soln, current_time, dt,
                                                 assembler->wkset_AD24[block],
                                                 assembler->function_managers_AD24[block]);
      }
      else if (assembler->type_AD == 32)
      {
        newobj = this->computeObjectiveGradParam(r, current_soln, current_time, dt,
                                                 assembler->wkset_AD32[block],
                                                 assembler->function_managers_AD32[block]);
      }
      
      objectiveval += newobj;
    }
  }
#if defined(MrHyDE_ENABLE_HDSA)
  if (hdsa_solop)
  {
    objectiveval = 0.0;
  }
#endif

  saveObjectiveData(objectiveval.val());
#endif

  debugger->print(1, "******** Finished PostprocessManager::computeObjectiveGradParam ...");
}

// ========================================================================================
// ========================================================================================

template <class Node>
template <class EvalT>
DFAD PostprocessManager<Node>::computeObjectiveGradParam(const size_t &obj, vector<vector_RCP> &current_soln,
                                                         const ScalarT &current_time,
                                                         const ScalarT &dt,
                                                         Teuchos::RCP<Workset<EvalT>> &wset,
                                                         Teuchos::RCP<FunctionManager<EvalT>> &fman)
{

  Teuchos::TimeMonitor localtimer(*objectiveGradParamTimer);

  debugger->print(1, "******** Starting PostprocessManager::computeObjectiveGradParam<EvalT> ...");

  DFAD fullobj = 0.0;

#ifndef MrHyDE_NO_AD

  typedef Kokkos::View<EvalT **, ContLayout, AssemblyDevice> View_EvalT2;

  typedef typename Node::execution_space LA_exec;
  typedef typename Node::device_type LA_device;

  // Can the LA_device execution_space access the AseemblyDevice data?
  bool data_avail = true;
  if (!Kokkos::SpaceAccessibility<LA_exec, AssemblyDevice::memory_space>::accessible)
  {
    data_avail = false;
  }

  // Grab slices of Kokkos Views and push to AssembleDevice one time (each)
  vector<Kokkos::View<ScalarT *, AssemblyDevice>> sol_kv;
  for (size_t s = 0; s < current_soln.size(); ++s)
  {
    auto vec_kv = current_soln[s]->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
    auto vec_slice = Kokkos::subview(vec_kv, Kokkos::ALL(), 0);
    if (data_avail)
    {
      sol_kv.push_back(vec_slice);
    }
    else
    {
      auto vec_dev = Kokkos::create_mirror(AssemblyDevice::memory_space(), vec_slice);
      Kokkos::deep_copy(vec_dev, vec_slice);
      sol_kv.push_back(vec_dev);
    }
  }

  // Grab slices of Kokkos Views and push to AssembleDevice one time (each)
  vector<Kokkos::View<ScalarT *, AssemblyDevice>> params_kv;

  if (params->num_discretized_params > 0)
  {
    auto Psol = params->getDiscretizedParamsOver();
    auto p_kv = Psol->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
    auto pslice = Kokkos::subview(p_kv, Kokkos::ALL(), 0);

    if (data_avail)
    {
      params_kv.push_back(pslice);
    }
    else
    {
      auto p_dev = Kokkos::create_mirror(AssemblyDevice::memory_space(), pslice);
      Kokkos::deep_copy(p_dev, pslice);
      params_kv.push_back(p_dev);
    }
  }

  // Objective function values
  ScalarT objval = 0.0;

  int numParams = params->num_active_params + params->numParamUnknownsOS;
  size_t block = objectives[obj].block;

  // Objective function gradients w.r.t params
  vector<ScalarT> gradient(numParams, 0.0);

  // for (size_t r=0; r<objectives.size(); ++r) {
  if (objectives[obj].type == "integrated control")
  {

    // First, compute objective value and deriv. w.r.t scalar params
    params->sacadoizeParams(true);

    for (size_t grp = 0; grp < assembler->groups[block].size(); ++grp) {
      if (params->num_active_params >0) {
        
        View_Sc1 objsum_dev("obj func sum as scalar on device", numParams + 1);
        // assembler->computeObjectiveGrad(block, grp, objectives[r].name, objsum_dev);
        
        auto wts = assembler->groups[block][grp]->wts;
        
        if (!assembler->groups[block][grp]->have_sols)
        {
          for (size_t set=0; set<sol_kv.size(); ++set) {
            assembler->performGather(set, block, grp, sol_kv[set], 0, 0);
            if (params->num_discretized_params > 0) {
              assembler->performGather(0, block, grp, params_kv[0], 4, 0);
            }
          }
        }
        assembler->updateWorksetAD(block, grp, 0, 0, true);
        
        auto obj_dev = fman->evaluate(objectives[obj].name, "ip");
        
        Kokkos::View<EvalT[1], AssemblyDevice> objsum("sum of objective");
        parallel_for("grp objective", RangePolicy<AssemblyExec>(0, wts.extent(0)), MRHYDE_LAMBDA(const size_type elem) {
          EvalT tmpval = 0.0;
          for (size_type pt=0; pt<wts.extent(1); pt++) {
            tmpval += obj_dev(elem,pt)*wts(elem,pt);
          }
          Kokkos::atomic_add(&(objsum(0)),tmpval); });
        
        parallel_for("grp objective", RangePolicy<AssemblyExec>(0, objsum_dev.extent(0)), MRHYDE_LAMBDA(const size_type p) {
          size_t numder = static_cast<size_t>(objsum(0).size());
          if (p==0) {
            objsum_dev(p) = objsum(0).val();
          }
          else if (p <= numder) {
            objsum_dev(p) = objsum(0).fastAccessDx(p-1);
          } });
        
        auto objsum_host = Kokkos::create_mirror_view(objsum_dev);
        Kokkos::deep_copy(objsum_host, objsum_dev);
        
        // Update the objective function value
        objval += objectives[obj].weight * objsum_host(0);
        
        // Update the gradients w.r.t scalar active parameters
        for (size_t p = 0; p < params->num_active_params; p++)
        {
          gradient[p] += objectives[obj].weight * objsum_host(p + 1);
        }
      }
    }

    // Next, deriv w.r.t discretized params
    if (params->globalParamUnknowns > 0)
    {

      params->sacadoizeParams(false);

      // Skipped when the objective never reads a discretized parameter: that derivative is zero.
      const bool reads_params = !assembler->groups[block].empty() &&
                                fman->readsAny(objectives[obj].name, "ip", params->discretized_param_names);

      for (size_t grp = 0; reads_params && grp < assembler->groups[block].size(); ++grp)
      {

        auto wts = assembler->groups[block][grp]->wts;

        if (!assembler->groups[block][grp]->have_sols)
        {
          for (size_t set=0; set<sol_kv.size(); ++set) {
            assembler->performGather(set, block, grp, sol_kv[set], 0, 0);
          }
          assembler->performGather(0, block, grp, params_kv[0], 4, 0);
        }
        assembler->updateWorksetAD(block, grp, 3, 0, true);

        auto obj_dev = fman->evaluate(objectives[obj].name, "ip");

        Kokkos::View<EvalT[1], AssemblyDevice> objsum("sum of objective");
        parallel_for("grp objective", RangePolicy<AssemblyExec>(0, wts.extent(0)), MRHYDE_LAMBDA(const size_type elem) {
          EvalT tmpval = 0.0;
          for (size_type pt=0; pt<wts.extent(1); pt++) {
            tmpval += obj_dev(elem,pt)*wts(elem,pt);
          }
          Kokkos::atomic_add(&(objsum(0)),tmpval); });

        View_Sc1 objsum_dev("obj func sum as scalar on device", numParams + 1);

        parallel_for("grp objective", RangePolicy<AssemblyExec>(0, objsum_dev.extent(0)), MRHYDE_LAMBDA(const size_type p) {
          size_t numder = static_cast<size_t>(objsum(0).size());
          if (p==0) {
            objsum_dev(p) = objsum(0).val();
          }
          else if (p <= numder) {
            objsum_dev(p) = objsum(0).fastAccessDx(p-1);
          } });

        auto objsum_host = Kokkos::create_mirror_view(objsum_dev);
        Kokkos::deep_copy(objsum_host, objsum_dev);
        auto poffs = params->paramoffsets;
        auto LIDs = assembler->groups[block][grp]->paramLIDs;

        for (size_t c = 0; c < assembler->groups[block][grp]->numElem; c++)
        {
          // vector<GO> paramGIDs;
          // params->paramDOF->getElementGIDs(assembler->groups[block][grp]->localElemID[c],
          //                                  paramGIDs, blocknames[block]);

          for (size_t pp = 0; pp < poffs.size(); ++pp)
          {
            for (size_t row = 0; row < poffs[pp].size(); row++)
            {
              // GO rowIndex = paramGIDs[poffs[pp][row]];
              LO rowIndex = LIDs(c, poffs[pp][row]); // paramGIDs[poffs[pp][row]];
              int poffset = 1 + poffs[pp][row];
              gradient[rowIndex + params->num_active_params] += objectives[obj].weight * objsum_host(poffset);
            }
          }
        }
      }
    }
    for (size_t i = 0; i < gradient.size(); ++i)
    {
      gradient[i] *= dt;
    }
  }
  else if (objectives[obj].type == "discrete control")
  {
    for (size_t set = 0; set < current_soln.size(); ++set)
    {
      vector_RCP D_soln;
      bool fnd = datagen_soln[set]->extract(D_soln, 0, current_time);
      if (fnd)
      {
        vector_RCP diff = linalg->getNewVector(set);
        vector_RCP F_no = linalg->getNewVector(set);
        vector_RCP D_no = linalg->getNewVector(set);
        F_no->doExport(*(current_soln[set]), *(linalg->exporter[set]), Tpetra::REPLACE);
        D_no->doExport(*D_soln, *(linalg->exporter[set]), Tpetra::REPLACE);

        diff->update(1.0, *F_no, 0.0);
        diff->update(-1.0, *D_no, 1.0);
        Teuchos::Array<typename Teuchos::ScalarTraits<ScalarT>::magnitudeType> objn(1);
        diff->norm2(objn);
        if (Comm->getRank() == 0)
        {
          objval += objectives[obj].weight * dt * objn[0] * objn[0];
        }
      }
      else
      {
        TEUCHOS_TEST_FOR_EXCEPTION(true, std::runtime_error, "Error: did not find a data-generating solution");
      }
    }
  }
  else if (objectives[obj].type == "integrated response")
  {

    ScalarT value = 0.0;
    if (objectives[obj].objective_times.size() == 1)
    { // implies steady-state
      ScalarT gcontrib = 0.0;
      ScalarT lcontrib = objectives[obj].objective_values[0];
      Teuchos::reduceAll(*Comm, Teuchos::REDUCE_SUM, 1, &lcontrib, &gcontrib);
      value += gcontrib;
    }
    else
    {
      // TODO: one reduceAll per stored step on every call makes an adjoint sweep O(N_t^2) reductions; sum the history once per sweep.
      // Start with t=1 to ignore initial condition
      for (size_t t = 1; t < objectives[obj].objective_times.size(); ++t)
      {
        ScalarT gcontrib = 0.0;
        ScalarT lcontrib = objectives[obj].objective_values[t];
        Teuchos::reduceAll(*Comm, Teuchos::REDUCE_SUM, 1, &lcontrib, &gcontrib);

        ScalarT dt = objectives[obj].objective_times[t] - objectives[obj].objective_times[t - 1];
        gcontrib *= dt;
        value += gcontrib;
      }
    }

    // First, compute objective value and deriv. w.r.t scalar params
    // if (params->num_active_params > 0) {
    params->sacadoizeParams(true); // seed active

    for (size_t grp = 0; grp < assembler->groups[block].size(); ++grp)
    {

      auto wts = assembler->groups[block][grp]->wts;

      if (!assembler->groups[block][grp]->have_sols)
      {
        for (size_t set=0; set<sol_kv.size(); ++set) {
          assembler->performGather(set, block, grp, sol_kv[set], 0, 0);
        }
        if (params->globalParamUnknowns > 0)
        {
          assembler->performGather(0, block, grp, params_kv[0], 4, 0);
        }
      }
      assembler->updateWorkset(block, grp, 0, 0, true);

      auto obj_dev = fman->evaluate(objectives[obj].name + " response", "ip");

      Kokkos::View<EvalT[1], AssemblyDevice> objsum("sum of objective");
      parallel_for("grp objective", RangePolicy<AssemblyExec>(0, wts.extent(0)), MRHYDE_LAMBDA(const size_type elem) {
        EvalT tmpval = 0.0;
        for (size_type pt=0; pt<wts.extent(1); pt++) {
          tmpval += obj_dev(elem,pt)*wts(elem,pt);
        }
        Kokkos::atomic_add(&(objsum(0)),tmpval); });

      View_Sc1 objsum_dev("obj func sum as scalar on device", numParams + 1);

      parallel_for("grp objective", RangePolicy<AssemblyExec>(0, objsum_dev.extent(0)), MRHYDE_LAMBDA(const size_type p) {
        size_t numder = static_cast<size_t>(objsum(0).size());
        if (p==0) {
          objsum_dev(p) = objsum(0).val();
        }
        else if (p <= numder) {
          objsum_dev(p) = objsum(0).fastAccessDx(p-1);
        } });

      auto objsum_host = Kokkos::create_mirror_view(objsum_dev);
      Kokkos::deep_copy(objsum_host, objsum_dev);

      // Update the objective function value
      objval += objsum_host(0);

      // Update the gradients w.r.t scalar active parameters
      for (size_t p = 0; p < params->num_active_params; p++)
      {
        gradient[p] += objsum_host(p + 1);
      }
    }

    if (compute_response)
    {
      if (objectives[obj].save_data)
      {
        objectives[obj].response_times.push_back(current_time);
        objectives[obj].scalar_response_data.push_back(objval);
        if (verbosity >= 10)
        {
          double localval = objval;
          double globalval = 0.0;
          Teuchos::reduceAll(*Comm, Teuchos::REDUCE_SUM, 1, &localval, &globalval);
          if (Comm->getRank() == 0)
          {
            cout << objectives[obj].name << " on block " << blocknames[block] << ": " << globalval << endl;
          }
        }
      }
    }
    //}

    // Next, deriv w.r.t discretized params
    if (params->globalParamUnknowns > 0)
    {

      params->sacadoizeParams(false);

      for (size_t grp = 0; grp < assembler->groups[block].size(); ++grp)
      {

        auto wts = assembler->groups[block][grp]->wts;

        if (!assembler->groups[block][grp]->have_sols)
        {
          for (size_t set=0; set<sol_kv.size(); ++set) {
            assembler->performGather(set, block, grp, sol_kv[set], 0, 0);
          }
          assembler->performGather(0, block, grp, params_kv[0], 4, 0);
        }
        assembler->updateWorksetAD(block, grp, 3, 0, true);

        auto obj_dev = fman->evaluate(objectives[obj].name + " response", "ip");

        Kokkos::View<EvalT[1], AssemblyDevice> objsum("sum of objective");
        parallel_for("grp objective", RangePolicy<AssemblyExec>(0, wts.extent(0)), MRHYDE_LAMBDA(const size_type elem) {
          EvalT tmpval = 0.0;
          for (size_type pt=0; pt<wts.extent(1); pt++) {
            tmpval += obj_dev(elem,pt)*wts(elem,pt);
          }
          Kokkos::atomic_add(&(objsum(0)),tmpval); });

        View_Sc1 objsum_dev("obj func sum as scalar on device", numParams + 1);

        parallel_for("grp objective", RangePolicy<AssemblyExec>(0, objsum_dev.extent(0)), MRHYDE_LAMBDA(const size_type p) {
          size_t numder = static_cast<size_t>(objsum(0).size());
          if (p==0) {
            objsum_dev(p) = objsum(0).val();
          }
          else if (p <= numder) {
            objsum_dev(p) = objsum(0).fastAccessDx(p-1);
          } });

        auto objsum_host = Kokkos::create_mirror_view(objsum_dev);
        Kokkos::deep_copy(objsum_host, objsum_dev);
        auto poffs = params->paramoffsets;

        for (size_t c = 0; c < assembler->groups[block][grp]->numElem; c++)
        {
          vector<GO> paramGIDs;
          params->paramDOF->getElementGIDs(assembler->groups[block][grp]->localElemID[c],
                                           paramGIDs, blocknames[block]);

          for (size_t pp = 0; pp < poffs.size(); ++pp)
          {
            for (size_t row = 0; row < poffs[pp].size(); row++)
            {
              GO rowIndex = paramGIDs[poffs[pp][row]];
              int poffset = 1 + poffs[pp][row];
              // gradients[r][rowIndex+params->num_active_params] += objectives[r].weight*objsum_host(poffset);
              gradient[rowIndex + params->num_active_params] += objsum_host(poffset);
            }
          }
        }
      }
    }

    // Right now, totaldiff = response
    //             gradient = dresponse / dp
    // We want    totaldiff = wt*(response-target)^2
    //             gradient = 2*wt*(response-target)*dresponse/dp

    ScalarT diff = value - objectives[obj].target;
    for (size_t g = 0; g < gradient.size(); ++g)
    {
      gradient[g] = 2.0 * dt * objectives[obj].weight * diff * gradient[g];
    }
  }
  else if (objectives[obj].type == "sensors")
  {
    if (objectives[obj].compute_sensor_soln || objectives[obj].compute_sensor_average_soln)
    {
      // don't do anything for this use case
    }
    else
    {
      Kokkos::View<ScalarT *, HostDevice> sensordat;
      if (compute_response)
      {
        sensordat = Kokkos::View<ScalarT *, HostDevice>("sensor data to save", objectives[obj].numSensors);
        objectives[obj].response_times.push_back(current_time);
      }

      for (size_t pt = 0; pt < objectives[obj].numSensors; ++pt)
      {
        size_t tindex = 0;
        bool foundtime = false;
        for (size_type t = 0; t < objectives[obj].sensor_times.extent(0); ++t)
        {
          if (std::abs(current_time - objectives[obj].sensor_times(t)) < 1.0e-12)
          {
            foundtime = true;
            tindex = t;
          }
        }

        if (compute_response || foundtime)
        {

          // First compute objective and derivative w.r.t scalar params
          params->sacadoizeParams(true);

          size_t grp = objectives[obj].sensor_owners(pt, 0);
          size_t elem = objectives[obj].sensor_owners(pt, 1);
          wset->isOnPoint = true;
          auto x = wset->getScalarField("x");
          x(0, 0) = objectives[obj].sensor_points(pt, 0);
          if (dimension > 1)
          {
            auto y = wset->getScalarField("y");
            y(0, 0) = objectives[obj].sensor_points(pt, 1);
          }
          if (dimension > 2)
          {
            auto z = wset->getScalarField("z");
            z(0, 0) = objectives[obj].sensor_points(pt, 2);
          }

          for (size_t set=0; set<sol_kv.size(); ++set) {
            assembler->updatePhysicsSet(set);
            auto numDOF = assembler->groupData[block]->num_dof; // filled in properly after updatePhysicsSet gets called
            View_EvalT2 u_dof("u_dof", numDOF.extent(0), assembler->groups[block][grp]->LIDs[set].extent(1)); // hard coded
            if (!assembler->groups[block][grp]->have_sols)
            {
              assembler->performGather(set, block, grp, sol_kv[set], 0, 0);
            }
            auto cu = subview(assembler->groupData[block]->sol[set], elem, ALL(), ALL()); // hard coded
            parallel_for("grp response get u", RangePolicy<AssemblyExec>(0, u_dof.extent(0)), MRHYDE_LAMBDA(const size_type n) {
              for (size_type n=0; n<numDOF.extent(0); n++) {
                for( int i=0; i<numDOF(n); i++ ) {
                  u_dof(n,i) = cu(n,i);
                }
              } });
            
            // Map the local solution to the solution and gradient at ip
            View_EvalT2 u_ip("u_ip", numDOF.extent(0), assembler->groupData[block]->dimension);
            View_EvalT2 ugrad_ip("ugrad_ip", numDOF.extent(0), assembler->groupData[block]->dimension);
            
            for (size_type var = 0; var < numDOF.extent(0); var++)
            {
              auto cbasis = objectives[obj].sensor_basis[wset->usebasis[var]];
              auto cbasis_grad = objectives[obj].sensor_basis_grad[wset->usebasis[var]];
              auto u_sv = subview(u_ip, var, ALL());
              auto u_dof_sv = subview(u_dof, var, ALL());
              auto ugrad_sv = subview(ugrad_ip, var, ALL());
              
              parallel_for("grp response sensor uip", RangePolicy<AssemblyExec>(0, cbasis.extent(1)), MRHYDE_LAMBDA(const int dof) {
                u_sv(0) += u_dof_sv(dof)*cbasis(pt,dof,0,0);
                for (size_t dim=0; dim<cbasis_grad.extent(3); dim++) {
                  ugrad_sv(dim) += u_dof_sv(dof)*cbasis_grad(pt,dof,0,dim);
                } });
            }
            
            wset->setSolutionPoint(u_ip);
            wset->setSolutionGradPoint(ugrad_ip);
          }
          // Map the local discretized params to param and grad at ip
          if (params->globalParamUnknowns > 0)
          {
            auto numParamDOF = assembler->groupData[block]->num_param_dof;

            View_EvalT2 p_dof("p_dof", numParamDOF.extent(0), assembler->groups[block][grp]->paramLIDs.extent(1));
            if (!assembler->groups[block][grp]->have_sols)
            {
              assembler->performGather(0, block, grp, params_kv[0], 4, 0);
            }
            auto cp = subview(assembler->groupData[block]->param, elem, ALL(), ALL());
            parallel_for("grp response get u", RangePolicy<AssemblyExec>(0, p_dof.extent(0)), MRHYDE_LAMBDA(const size_type n) {
              for (size_type n=0; n<numParamDOF.extent(0); n++) {
                for( int i=0; i<numParamDOF(n); i++ ) {
                  p_dof(n,i) = cp(n,i);
                }
              } });

            View_EvalT2 p_ip("p_ip", numParamDOF.extent(0), assembler->groupData[block]->dimension);
            View_EvalT2 pgrad_ip("pgrad_ip", numParamDOF.extent(0), assembler->groupData[block]->dimension);

            for (size_type var = 0; var < numParamDOF.extent(0); var++)
            {
              int bnum = wset->paramusebasis[var];
              auto btype = wset->basis_types[bnum];

              auto cbasis = objectives[obj].sensor_basis[bnum];
              auto p_sv = subview(p_ip, var, ALL());
              auto p_dof_sv = subview(p_dof, var, ALL());

              parallel_for("grp response sensor uip", RangePolicy<AssemblyExec>(0, cbasis.extent(1)), MRHYDE_LAMBDA(const int dof) { p_sv(0) += p_dof_sv(dof) * cbasis(pt, dof, 0, 0); });
              wset->setParamPoint(p_ip);

              if (btype == "HGRAD")
              {
                auto cbasis_grad = objectives[obj].sensor_basis_grad[bnum];
                auto p_dof_sv = subview(p_dof, var, ALL());
                auto pgrad_sv = subview(pgrad_ip, var, ALL());

                parallel_for("grp response sensor uip", RangePolicy<AssemblyExec>(0, cbasis.extent(1)), MRHYDE_LAMBDA(const int dof) {
                  for (size_t dim=0; dim<cbasis_grad.extent(3); dim++) {
                    pgrad_sv(dim) += p_dof_sv(dof)*cbasis_grad(pt,dof,0,dim);
                  } });
                wset->setParamGradPoint(pgrad_ip);
              }
            }
          }

          // Evaluate the response
          auto rdata = fman->evaluate(objectives[obj].name + " response", "point");

          if (compute_response)
          {
            sensordat(pt) = rdata(0, 0).val();
          }

          if (compute_objective)
          {

            // Update the value of the objective
            EvalT diff = rdata(0, 0) - objectives[obj].sensor_data(pt, tindex);
            EvalT sdiff = objectives[obj].weight * diff * diff;
            objval += sdiff.val();

            // Update the gradient w.r.t scalar active parameters
            for (size_t p = 0; p < params->num_active_params; p++)
            {
              gradient[p] += sdiff.fastAccessDx(p);
            }

            // Discretized parameters
            if (params->globalParamUnknowns > 0)
            {

              // Need to compute derivative w.r.t discretized params
              params->sacadoizeParams(false);

              auto numParamDOF = assembler->groupData[block]->num_param_dof;
              auto poff = wset->paramoffsets;
              View_EvalT2 p_dof("p_dof", numParamDOF.extent(0), assembler->groups[block][grp]->paramLIDs.extent(1));
              if (!assembler->groups[block][grp]->have_sols)
              {
                assembler->performGather(0, block, grp, params_kv[0], 4, 0);
              }
              auto cp = subview(assembler->groupData[block]->param, elem, ALL(), ALL());
              parallel_for("grp response get u", RangePolicy<AssemblyExec>(0, p_dof.extent(0)), MRHYDE_LAMBDA(const size_type n) {
                EvalT dummyval = 0.0;
                for (size_type n=0; n<numParamDOF.extent(0); n++) {
                  for( int i=0; i<numParamDOF(n); i++ ) {
                    p_dof(n,i) = EvalT(dummyval.size(),poff(n,i),cp(n,i));
                  }
                } });

              View_EvalT2 p_ip("p_ip", numParamDOF.extent(0), assembler->groupData[block]->dimension);
              View_EvalT2 pgrad_ip("pgrad_ip", numParamDOF.extent(0), assembler->groupData[block]->dimension);

              for (size_type var = 0; var < numParamDOF.extent(0); var++)
              {
                int bnum = wset->paramusebasis[var];
                auto btype = wset->basis_types[bnum];

                auto cbasis = objectives[obj].sensor_basis[bnum];
                auto p_sv = subview(p_ip, var, ALL());
                auto p_dof_sv = subview(p_dof, var, ALL());

                parallel_for("grp response sensor uip", RangePolicy<AssemblyExec>(0, cbasis.extent(1)), MRHYDE_LAMBDA(const int dof) { p_sv(0) += p_dof_sv(dof) * cbasis(pt, dof, 0, 0); });
                wset->setParamPoint(p_ip);

                if (btype == "HGRAD")
                {
                  auto cbasis_grad = objectives[obj].sensor_basis_grad[bnum];
                  auto p_dof_sv = subview(p_dof, var, ALL());
                  auto pgrad_sv = subview(pgrad_ip, var, ALL());

                  parallel_for("grp response sensor uip", RangePolicy<AssemblyExec>(0, cbasis.extent(1)), MRHYDE_LAMBDA(const int dof) {
                    for (size_t dim=0; dim<cbasis_grad.extent(3); dim++) {
                      pgrad_sv(dim) += p_dof_sv(dof)*cbasis_grad(pt,dof,0,dim);
                    } });
                  wset->setParamGradPoint(pgrad_ip);
                }
              }

              // Evaluate the response
              auto rdata = fman->evaluate(objectives[obj].name + " response", "point");
              EvalT diff = rdata(0, 0) - objectives[obj].sensor_data(pt, tindex);
              EvalT sdiff = objectives[obj].weight * diff * diff;

              auto poffs = params->paramoffsets;
              vector<GO> paramGIDs;
              params->paramDOF->getElementGIDs(assembler->groups[block][grp]->localElemID[elem],
                                               paramGIDs, blocknames[block]);

              for (size_t pp = 0; pp < poffs.size(); ++pp)
              {
                for (size_t row = 0; row < poffs[pp].size(); row++)
                {
                  GO rowIndex = paramGIDs[poffs[pp][row]] + params->num_active_params;
                  int poffset = poffs[pp][row];
                  gradient[rowIndex] += sdiff.fastAccessDx(poffset);
                }
              }
            }
          }
          wset->isOnPoint = false;

        } // found time
      } // sensor points

      if (compute_response)
      {
        objectives[obj].response_data.push_back(sensordat);
      }
    } // objectives
  }
  // ========================================================================================
  // Add regularizations (reg funcs are tied to objectives and objectives can have more than one reg)
  // ========================================================================================

  for (size_t reg = 0; reg < objectives[obj].regularizations.size(); ++reg)
  {
    if (objectives[obj].regularizations[reg].type == "integrated" && params->num_discretized_params > 0)
    {
      if (objectives[obj].regularizations[reg].location == "volume")
      {
        params->sacadoizeParams(false);
        ScalarT regwt = objectives[obj].regularizations[reg].weight;

        for (size_t grp = 0; grp < assembler->groups[block].size(); ++grp)
        {

          auto wts = assembler->groups[block][grp]->wts;

          if (!assembler->groups[block][grp]->have_sols)
          {
            for (size_t set=0; set<sol_kv.size(); ++set) {
              assembler->performGather(set, block, grp, sol_kv[set], 0, 0);
            }
            assembler->performGather(0, block, grp, params_kv[0], 4, 0);
          }
          assembler->updateWorksetAD(block, grp, 3, 0, true);

          auto regvals_tmp = fman->evaluate(objectives[obj].regularizations[reg].name, "ip");
          View_EvalT2 regvals("regvals", wts.extent(0), wts.extent(1));
          parallel_for("grp objective", RangePolicy<AssemblyExec>(0, wts.extent(0)), MRHYDE_LAMBDA(const size_type elem) {
            for (size_type pt=0; pt<wts.extent(1); ++pt) {
              regvals(elem,pt) = wts(elem,pt)*regvals_tmp(elem,pt);
            } });

          EvalT dummyval = 0.0;
          View_Sc3 regvals_sc("scalar version of AD view", wts.extent(0), wts.extent(1), dummyval.size() + 1);
          parallel_for("grp objective", RangePolicy<AssemblyExec>(0, wts.extent(0)), MRHYDE_LAMBDA(const size_type elem) {
            for (size_type pt=0; pt<wts.extent(1); ++pt) {
              regvals_sc(elem,pt,0) = regvals(elem,pt).val();
              for (size_type d=0; d<regvals_sc.extent(2)-1; ++d) {
                regvals_sc(elem,pt,d+1) = regvals(elem,pt).fastAccessDx(d);
              }
            } });

          auto regvals_sc_host = create_mirror_view(regvals_sc);
          deep_copy(regvals_sc_host, regvals_sc);

          auto LIDs = assembler->groups[block][grp]->paramLIDs;
          auto poffs = params->paramoffsets;
          for (size_t elem = 0; elem < assembler->groups[block][grp]->numElem; ++elem)
          {

            for (size_type pt = 0; pt < regvals_sc_host.extent(1); ++pt)
            {
              objval += regwt * regvals_sc_host(elem, pt, 0);
              for (size_t pp = 0; pp < poffs.size(); ++pp)
              {
                for (size_t row = 0; row < poffs[pp].size(); row++)
                {
                  LO rowIndex = LIDs(elem, poffs[pp][row]) + params->num_active_params;
                  int poffset = poffs[pp][row] + 1;
                  gradient[rowIndex] += regwt * dt * regvals_sc_host(elem, pt, poffset);
                }
              }
            }
          }
        }
      }
      else if (objectives[obj].regularizations[reg].location == "boundary")
      {
        string bname = objectives[obj].regularizations[reg].boundary_name;
        params->sacadoizeParams(false);
        ScalarT regwt = objectives[obj].regularizations[reg].weight;
        wset->isOnSide = true;
        for (size_t grp = 0; grp < assembler->boundary_groups[block].size(); ++grp)
        {
          if (assembler->boundary_groups[block][grp]->sidename == bname)
          {

            auto wts = assembler->boundary_groups[block][grp]->wts;

            for (size_t set=0; set<sol_kv.size(); ++set) {
              assembler->performBoundaryGather(set, block, grp, sol_kv[set], 0, 0);
            }
            assembler->performBoundaryGather(0, block, grp, params_kv[0], 4, 0);
            assembler->updateWorksetBoundaryAD(block, grp, 3, 0, true);

            auto regvals_tmp = fman->evaluate(objectives[obj].regularizations[reg].name, "side ip");
            View_EvalT2 regvals("regvals", wts.extent(0), wts.extent(1));

            parallel_for("grp objective", RangePolicy<AssemblyExec>(0, wts.extent(0)), MRHYDE_LAMBDA(const size_type elem) {
              for (size_type pt=0; pt<wts.extent(1); ++pt) {
                regvals(elem,pt) = wts(elem,pt)*regvals_tmp(elem,pt);
              } });

            EvalT dummyval = 0.0;
            View_Sc3 regvals_sc("scalar version of AD view", wts.extent(0), wts.extent(1), dummyval.size() + 1);
            parallel_for("grp objective", RangePolicy<AssemblyExec>(0, wts.extent(0)), MRHYDE_LAMBDA(const size_type elem) {
              for (size_type pt = 0; pt < wts.extent(1); ++pt)
              {
                regvals_sc(elem, pt, 0) = regvals(elem, pt).val();
                for (size_type d = 0; d < regvals_sc.extent(2) - 1; ++d)
                {
                  regvals_sc(elem, pt, d + 1) = regvals(elem, pt).fastAccessDx(d);
                }
              } });

            auto regvals_sc_host = create_mirror_view(regvals_sc);
            deep_copy(regvals_sc_host, regvals_sc);

            auto poffs = params->paramoffsets;
            auto LIDs = assembler->boundary_groups[block][grp]->paramLIDs;

            for (size_t elem = 0; elem < assembler->boundary_groups[block][grp]->numElem; ++elem)
            {

              for (size_type pt = 0; pt < regvals_sc_host.extent(1); ++pt)
              {
                objval += regwt * regvals_sc_host(elem, pt, 0);
                for (size_t pp = 0; pp < poffs.size(); ++pp)
                {
                  for (size_t row = 0; row < poffs[pp].size(); ++row)
                  {
                    // GO rowIndex = paramGIDs[poffs[pp][row]] + params->num_active_params;
                    GO rowIndex = LIDs(elem, poffs[pp][row]) + params->num_active_params;
                    int poffset = poffs[pp][row];
                    gradient[rowIndex] += regwt * dt * regvals_sc_host(elem, pt, poffset + 1);
                  }
                }
              }
            }
          }
        }
        wset->isOnSide = false;
      }
    }
    else if(objectives[obj].regularizations[reg].type == "l2 norm squared")
    {
      int param_dim = params->getNumParams("active");
      if(param_dim != gradient.size())
      {
        TEUCHOS_TEST_FOR_EXCEPTION(true, std::runtime_error, "Error: l2 norm squared reguarlization assumes that there are no discretized parameters");
      }
      ScalarT regwt = objectives[obj].regularizations[reg].weight;
      int index = 0;
      if (params->have_dynamic_scalar)
      {
        index = params->dynamic_timeindex;
      }
      std::vector<ScalarT> param_vec = params->getParams("active", index);
      for (int k = 0; k < param_dim; k++)
      {
        gradient[k] += regwt * dt * 2.0 * param_vec[k];
      }
    }
  }
  //}

  // to gather contributions across processors
  ScalarT meep = 0.0;
  Teuchos::reduceAll(*Comm, Teuchos::REDUCE_SUM, 1, &objval, &meep);

  fullobj = DFAD(numParams, meep);

  for (int j = 0; j < numParams; j++)
  {
    // ScalarT dval = 0.0;
    ScalarT ldval = gradient[j];
    // Teuchos::reduceAll(*Comm,Teuchos::REDUCE_SUM,1,&ldval,&dval);
    fullobj.fastAccessDx(j) = ldval;
  }

  params->sacadoizeParams(false);

#endif

  debugger->print(1, "******** Finished PostprocessManager::computeObjectiveGradParam<EvalT> ...");

  return fullobj;
}

// ========================================================================================
// ========================================================================================

template <class Node>
void PostprocessManager<Node>::computeObjectiveGradState(const size_t &set,
                                                         const vector_RCP &current_soln,
                                                         const ScalarT &current_time,
                                                         const ScalarT &deltat,
                                                         vector_RCP &grad)
{

  debugger->print(1, "******** Starting PostprocessManager::computeObjectiveGradState ...");

  // Determine if we want to collect QoI, objectives, etc.
  bool write_this_step = false;
  if (time_index % write_frequency == 0)
  {
    write_this_step = true;
  }

#ifndef MrHyDE_NO_AD
  if (write_this_step)
  {

#if defined(MrHyDE_ENABLE_HDSA)
    if (hdsa_solop)
    {
      vector_RCP D_soln;
      hdsa_solop_data[set]->extract(D_soln, 0, current_time);
      grad->update(1.0, *D_soln, 1.0);
    }
    else
    {
#endif

    for (size_t r = 0; r < objectives.size(); ++r)
    {
      size_t block = objectives[r].block;

        if (assembler->type_AD == -1)
        {
          this->computeObjectiveGradState(set, r, current_soln, current_time, deltat, grad,
                                          assembler->wkset_AD[block],
                                          assembler->function_managers_AD[block]);
        }
        else if (assembler->type_AD == 2)
        {
          this->computeObjectiveGradState(set, r, current_soln, current_time, deltat, grad,
                                          assembler->wkset_AD2[block],
                                          assembler->function_managers_AD2[block]);
        }
        else if (assembler->type_AD == 4)
        {
          this->computeObjectiveGradState(set, r, current_soln, current_time, deltat, grad,
                                          assembler->wkset_AD4[block],
                                          assembler->function_managers_AD4[block]);
        }
        else if (assembler->type_AD == 8)
        {
          this->computeObjectiveGradState(set, r, current_soln, current_time, deltat, grad,
                                          assembler->wkset_AD8[block],
                                          assembler->function_managers_AD8[block]);
        }
        else if (assembler->type_AD == 16)
        {
          this->computeObjectiveGradState(set, r, current_soln, current_time, deltat, grad,
                                          assembler->wkset_AD16[block],
                                          assembler->function_managers_AD16[block]);
        }
        else if (assembler->type_AD == 18)
        {
          this->computeObjectiveGradState(set, r, current_soln, current_time, deltat, grad,
                                          assembler->wkset_AD18[block],
                                          assembler->function_managers_AD18[block]);
        }
        else if (assembler->type_AD == 24)
        {
          this->computeObjectiveGradState(set, r, current_soln, current_time, deltat, grad,
                                          assembler->wkset_AD24[block],
                                          assembler->function_managers_AD24[block]);
        }
        else if (assembler->type_AD == 32)
        {
          this->computeObjectiveGradState(set, r, current_soln, current_time, deltat, grad,
                                          assembler->wkset_AD32[block],
                                          assembler->function_managers_AD32[block]);
        }
      }
#if defined(MrHyDE_ENABLE_HDSA)
    }
#endif
  }
#endif

  debugger->print(1, "******** Finished PostprocessManager::computeObjectiveGradState ...");
}


// ========================================================================================
// ========================================================================================

template <class Node>
template <class EvalT>
void PostprocessManager<Node>::computeObjectiveGradState(const size_t &set,
                                                         const size_t &obj,
                                                         const vector_RCP &current_soln,
                                                         const ScalarT &current_time,
                                                         const ScalarT &deltat,
                                                         vector_RCP &grad,
                                                         Teuchos::RCP<Workset<EvalT>> &wset,
                                                         Teuchos::RCP<FunctionManager<EvalT>> &fman)
{

  Teuchos::TimeMonitor localtimer(*objectiveGradStateTimer);
  
  debugger->print(1, "******** Starting PostprocessManager::computeObjectiveGradState<EvalT> ...");

#ifndef MrHyDE_NO_AD

  typedef Kokkos::View<EvalT **, ContLayout, AssemblyDevice> View_EvalT2;

  DFAD totaldiff = 0.0;

  params->sacadoizeParams(false);

  size_t block = objectives[obj].block;

  typedef typename Node::device_type LA_device;
  typedef typename Node::execution_space LA_exec;

  // Can the LA_device execution_space access the AseemblyDevice data?
  bool data_avail = true;
  if (!Kokkos::SpaceAccessibility<LA_exec, AssemblyDevice::memory_space>::accessible)
  {
    data_avail = false;
  }
  // LIDs are on AssemblyDevice.  If the AssemblyDevice memory is accessible, then these are fine.
  // Copy of LIDs is stored on HostDevice.
  bool use_host_LIDs = false;
  if (!data_avail)
  {
    if (Kokkos::SpaceAccessibility<LA_exec, HostDevice::memory_space>::accessible)
    {
      use_host_LIDs = true;
    }
  }

  // Grab slices of Kokkos Views and push to AssembleDevice one time (each)
  vector<Kokkos::View<ScalarT *, AssemblyDevice>> sol_kv;
  auto vec_kv = current_soln->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  auto vec_slice = Kokkos::subview(vec_kv, Kokkos::ALL(), 0);
  if (data_avail)
  {
    sol_kv.push_back(vec_slice);
  }
  else
  {
    auto vec_dev = Kokkos::create_mirror(AssemblyDevice::memory_space(), vec_slice);
    Kokkos::deep_copy(vec_dev, vec_slice);
    sol_kv.push_back(vec_dev);
  }

  // paramLIDs (see assemblyManager_gather.hpp case 4) are indexed against the
  // overlapped parameter map; use the overlapped vector, not the owned one.
  vector<Kokkos::View<ScalarT *, AssemblyDevice>> params_kv;

  auto Psol = params->getDiscretizedParamsOver();
  auto p_kv = Psol->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  auto pslice = Kokkos::subview(p_kv, Kokkos::ALL(), 0);

  if (data_avail)
  {
    params_kv.push_back(pslice);
  }
  else
  {
    auto p_dev = Kokkos::create_mirror(AssemblyDevice::memory_space(), pslice);
    Kokkos::deep_copy(p_dev, pslice);
    params_kv.push_back(p_dev);
  }

  // We are on a given time step
  // Need to find the appropriate dt to scale the objective value and gradient
  ScalarT dt = 1.0;
  if (objectives[obj].objective_times.size() > 1)
  {
    for (size_t t = 1; t < objectives[obj].objective_times.size(); ++t)
    {
      if (std::abs(objectives[obj].objective_times[t] - current_time) / current_time < 1.0e-12)
      {
        dt = objectives[obj].objective_times[t] - objectives[obj].objective_times[t - 1];
      }
    }
  }

  if (objectives[obj].type == "integrated control")
  {
    auto grad_over = linalg->getNewOverlappedVector(set);
    auto grad_tmp = linalg->getNewVector(set);
    auto grad_view = grad_over->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);

    auto offsets = wset->offsets;
    auto numDOF = assembler->groupData[block]->num_dof;

    for (size_t grp = 0; grp < assembler->groups[block].size(); ++grp)
    {

      View_Sc3 local_grad("local contrib to dobj/dstate",
                          assembler->groups[block][grp]->numElem,
                          assembler->groups[block][grp]->LIDs[set].extent(1), 1);

      auto local_grad_ladev = create_mirror(LA_exec(), local_grad);

      if (!assembler->groups[block][grp]->have_sols)
      {
        assembler->performGather(set, block, grp, sol_kv[0], 0, 0);
        assembler->performGather(set, block, grp, params_kv[0], 4, 0);
      }
      assembler->updateWorksetAD(block, grp, 1, 0, true);

      // Evaluate the objective
      auto obj_dev = fman->evaluate(objectives[obj].name, "ip");

      // Weight using volumetric integration weights
      auto wts = assembler->groups[block][grp]->wts;
      auto owt = objectives[obj].weight;
      parallel_for("grp objective", RangePolicy<AssemblyExec>(0, wts.extent(0)), MRHYDE_LAMBDA(const size_type elem) {
        for (size_type nn=0; nn<numDOF.extent(0); nn++) {
          for (size_type dof=0; dof<numDOF(nn); dof++) {
            for (size_type pt=0; pt<wts.extent(1); pt++) {
              local_grad(elem, offsets(nn,dof),0) += -owt*obj_dev(elem,pt).fastAccessDx(offsets(nn,dof))*wts(elem,pt);
            }
          }
        } });

      if (data_avail)
      {
        assembler->scatterRes(grad_view, local_grad, assembler->groups[block][grp]->LIDs[set],
                              assembler->groups[block][grp]->phase_LIDs[set]);
      }
      else
      {
        Kokkos::deep_copy(local_grad_ladev, local_grad);

        if (use_host_LIDs)
        { // LA_device = Host, AssemblyDevice = CUDA (no UVM)
          assembler->scatterRes(grad_view, local_grad_ladev, assembler->groups[block][grp]->LIDs_host[set],
                                assembler->groups[block][grp]->phase_LIDs_host[set]);
        }
        else
        { // LA_device = CUDA, AssemblyDevice = Host
          // TMW: this should be a very rare instance, so we are just being lazy and copying the data here
          auto LIDs_dev = Kokkos::create_mirror(LA_exec(), assembler->groups[block][grp]->LIDs[set]);
          auto phase_LIDs_dev = Kokkos::create_mirror(LA_exec(), assembler->groups[block][grp]->phase_LIDs[set]);
          Kokkos::deep_copy(LIDs_dev, assembler->groups[block][grp]->LIDs[set]);
          Kokkos::deep_copy(phase_LIDs_dev, assembler->groups[block][grp]->phase_LIDs[set]);
          assembler->scatterRes(grad_view, local_grad_ladev, LIDs_dev, phase_LIDs_dev);
        }
      }
    }

    linalg->exportVectorFromOverlapped(set, grad_tmp, grad_over);
    grad->update(dt, *grad_tmp, 1.0);
  }
  else if (objectives[obj].type == "integrated response")
  {
    auto grad_over = linalg->getNewOverlappedVector(set);
    auto grad_tmp = linalg->getNewVector(set);
    auto grad_view = grad_over->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);

    auto offsets = wset->offsets;
    auto numDOF = assembler->groupData[block]->num_dof;

    ScalarT value = 0.0;
    if (objectives[obj].objective_times.size() == 1)
    { // implies steady-state
      ScalarT gcontrib = 0.0;
      ScalarT lcontrib = objectives[obj].objective_values[0];
      Teuchos::reduceAll(*Comm, Teuchos::REDUCE_SUM, 1, &lcontrib, &gcontrib);
      value += gcontrib;
    }
    else
    {
      // Start with t=1 to ignore initial condition
      for (size_t t = 1; t < objectives[obj].objective_times.size(); ++t)
      {
        ScalarT gcontrib = 0.0;
        ScalarT lcontrib = objectives[obj].objective_values[t];
        Teuchos::reduceAll(*Comm, Teuchos::REDUCE_SUM, 1, &lcontrib, &gcontrib);

        ScalarT dt = objectives[obj].objective_times[t] - objectives[obj].objective_times[t - 1];
        gcontrib *= dt;
        value += gcontrib;
      }
    }

    for (size_t grp = 0; grp < assembler->groups[block].size(); ++grp)
    {

      View_Sc3 local_grad("local contrib to dobj/dstate",
                          assembler->groups[block][grp]->numElem,
                          assembler->groups[block][grp]->LIDs[set].extent(1), 1);

      auto local_grad_ladev = create_mirror(LA_exec(), local_grad);

      // TMW: this gives the correct gradient if we loop w a few times, but not if we only go through one
      //      this is strange because only the first loop contributes to the gradient
      //      come back to this
      for (int w = 0; w < dimension + 1; ++w)
      {
        //{
        // int w=0;
        // Seed the state and compute the solution at the ip
        if (w == 0)
        {
          if (!assembler->groups[block][grp]->have_sols)
          {
            assembler->performGather(set, block, grp, sol_kv[0], 0, 0);
            assembler->performGather(set, block, grp, params_kv[0], 4, 0);
          }
          assembler->updateWorksetAD(block, grp, 1, 0, true);
        }

        // Evaluate the objective
        // Weight using volumetric integration weights
        auto wts = assembler->groups[block][grp]->wts;

        auto obj_dev = fman->evaluate(objectives[obj].name + " response", "ip");

        parallel_for("grp objective", RangePolicy<AssemblyExec>(0, wts.extent(0)), MRHYDE_LAMBDA(const size_type elem) {
          for (size_type pt=0; pt<wts.extent(1); pt++) {
            obj_dev(elem,pt) = obj_dev(elem,pt)*wts(elem,pt);
          } });

        if (w == 0)
        {
          parallel_for("grp objective", RangePolicy<AssemblyExec>(0, wts.extent(0)), MRHYDE_LAMBDA(const size_type elem) {
            for (size_type nn=0; nn<numDOF.extent(0); nn++) {
              for (size_type dof=0; dof<numDOF(nn); dof++) {
                for (size_type pt=0; pt<wts.extent(1); pt++) {
                  local_grad(elem, offsets(nn,dof),0) += -obj_dev(elem,pt).fastAccessDx(offsets(nn,dof));
                }
              }
            } });
        }
      }

      if (data_avail)
      {
        assembler->scatterRes(grad_view, local_grad, assembler->groups[block][grp]->LIDs[set],
                              assembler->groups[block][grp]->phase_LIDs[set]);
      }
      else
      {
        Kokkos::deep_copy(local_grad_ladev, local_grad);

        if (use_host_LIDs)
        { // LA_device = Host, AssemblyDevice = CUDA (no UVM)
          assembler->scatterRes(grad_view, local_grad_ladev, assembler->groups[block][grp]->LIDs_host[set],
                                assembler->groups[block][grp]->phase_LIDs_host[set]);
        }
        else
        { // LA_device = CUDA, AssemblyDevice = Host
          // TMW: this should be a very rare instance, so we are just being lazy and copying the data here
          auto LIDs_dev = Kokkos::create_mirror(LA_exec(), assembler->groups[block][grp]->LIDs[set]);
          auto phase_LIDs_dev = Kokkos::create_mirror(LA_exec(), assembler->groups[block][grp]->phase_LIDs[set]);
          Kokkos::deep_copy(LIDs_dev, assembler->groups[block][grp]->LIDs[set]);
          Kokkos::deep_copy(phase_LIDs_dev, assembler->groups[block][grp]->phase_LIDs[set]);
          assembler->scatterRes(grad_view, local_grad_ladev, LIDs_dev, phase_LIDs_dev);
        }
      }
    }

    // ScalarT gresp = 0.0;
    // Teuchos::reduceAll(*Comm,Teuchos::REDUCE_SUM,1,&intresp,&gresp);

    // Right now grad_over = dresponse/du
    // We want   grad_over = 2.0*wt*(response - target)*dresponse/du
    TEUCHOS_TEST_FOR_EXCEPTION(this->is_incremental_adjoint, std::runtime_error,
      "Exact hessVec does not support 'integrated response' in incremental-adjoint mode: "
      "(response-target)^2 is quartic in state for quadratic response, so not LQ. "
      "Use 'integrated control' with 0.5*(T-trk_gate*Td)^2 or use FD-of-gradients.");
    grad_over->scale(2.0 * objectives[obj].weight * (value - objectives[obj].target));

    linalg->exportVectorFromOverlapped(set, grad_tmp, grad_over);
    grad->update(dt, *grad_tmp, 1.0);
    // KokkosTools::print(grad);
  }
  else if (objectives[obj].type == "discrete control")
  {
    vector_RCP D_soln;
    bool fnd = datagen_soln[set]->extract(D_soln, 0, current_time);
    if (fnd)
    {
      // TMW: this is unecessarily complicated because we store the overlapped soln
      vector_RCP diff = linalg->getNewVector(set);
      vector_RCP u_no = linalg->getNewVector(set);
      vector_RCP D_no = linalg->getNewVector(set);
      u_no->doExport(*(current_soln), *(linalg->exporter[set]), Tpetra::REPLACE);
      D_no->doExport(*D_soln, *(linalg->exporter[set]), Tpetra::REPLACE);
      diff->update(1.0, *u_no, 0.0);
      // Incremental-adjoint uses current_soln = w; drop target term so grad is f_yy w.
      if (!this->is_incremental_adjoint) {
        diff->update(-1.0, *D_no, 1.0);
      }
      grad->update(-2.0 * dt * objectives[obj].weight, *diff, 1.0);
    }
    else
    {
      TEUCHOS_TEST_FOR_EXCEPTION(true, std::runtime_error, "Error: did not find a data-generating solution");
    }
  }
  else if (objectives[obj].type == "sensors")
  {
    TEUCHOS_TEST_FOR_EXCEPTION(this->is_incremental_adjoint, std::runtime_error,
      "Exact hessVec does not support 'sensors' in incremental-adjoint mode: "
      "(response-sensor_data)^2 is quartic in state for quadratic response, so not LQ. "
      "Use 'integrated control' with 0.5*(T-trk_gate*Td)^2 or use FD-of-gradients.");

    auto grad_over = linalg->getNewOverlappedVector(set);
    auto grad_tmp = linalg->getNewVector(set);
    auto grad_view = grad_over->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);

    for (size_t pt = 0; pt < objectives[obj].numSensors; ++pt)
    {
      size_t tindex = 0;
      bool foundtime = false;
      for (size_type t = 0; t < objectives[obj].sensor_times.extent(0); ++t)
      {
        if (std::abs(current_time - objectives[obj].sensor_times(t)) < 1.0e-12)
        {
          foundtime = true;
          tindex = t;
        }
      }

      if (foundtime)
      {

        size_t grp = objectives[obj].sensor_owners(pt, 0);
        size_t elem = objectives[obj].sensor_owners(pt, 1);

        wset->isOnSide = true;

        auto x = wset->getScalarField("x");
        x(0, 0) = objectives[obj].sensor_points(pt, 0);
        if (dimension > 1)
        {
          auto y = wset->getScalarField("y");
          y(0, 0) = objectives[obj].sensor_points(pt, 1);
        }
        if (dimension > 2)
        {
          auto z = wset->getScalarField("z");
          z(0, 0) = objectives[obj].sensor_points(pt, 2);
        }

        auto numDOF = assembler->groupData[block]->num_dof;
        auto offsets = wset->offsets;

        View_EvalT2 u_dof("u_dof", numDOF.extent(0), assembler->groups[block][grp]->LIDs[set].extent(1));
        if (!assembler->groups[block][grp]->have_sols)
        {
          assembler->performGather(set, block, grp, sol_kv[0], 0, 0);
          assembler->performGather(set, block, grp, params_kv[0], 4, 0);
        }
        auto cu = subview(assembler->groupData[block]->sol[set], elem, ALL(), ALL());
        parallel_for("grp response get u", RangePolicy<AssemblyExec>(0, u_dof.extent(0)), MRHYDE_LAMBDA(const size_type n) {
          EvalT dummyval = 0.0;
          for (size_type n=0; n<numDOF.extent(0); n++) {
            for( int i=0; i<numDOF(n); i++ ) {
              u_dof(n,i) = EvalT(dummyval.size(),offsets(n,i),cu(n,i));
            }
          } });

        // Map the local solution to the solution and gradient at ip
        View_EvalT2 u_ip("u_ip", numDOF.extent(0), assembler->groupData[block]->dimension);
        View_EvalT2 ugrad_ip("ugrad_ip", numDOF.extent(0), assembler->groupData[block]->dimension);

        for (size_type var = 0; var < numDOF.extent(0); var++)
        {
          auto cbasis = objectives[obj].sensor_basis[wset->usebasis[var]];
          auto cbasis_grad = objectives[obj].sensor_basis_grad[wset->usebasis[var]];
          auto u_sv = subview(u_ip, var, ALL());
          auto u_dof_sv = subview(u_dof, var, ALL());
          auto ugrad_sv = subview(ugrad_ip, var, ALL());

          parallel_for("grp response sensor uip", RangePolicy<AssemblyExec>(0, cbasis.extent(1)), MRHYDE_LAMBDA(const int dof) {
            u_sv(0) += u_dof_sv(dof)*cbasis(pt,dof,0,0);
            for (size_t dim=0; dim<cbasis_grad.extent(3); dim++) {
              ugrad_sv(dim) += u_dof_sv(dof)*cbasis_grad(pt,dof,0,dim);
            } });
        }

        // Map the local discretized params to param and grad at ip
        if (params->globalParamUnknowns > 0)
        {
          auto numParamDOF = assembler->groupData[block]->num_param_dof;

          View_EvalT2 p_dof("p_dof", numParamDOF.extent(0), assembler->groups[block][grp]->paramLIDs.extent(1));
          if (!assembler->groups[block][grp]->have_sols)
          {
            assembler->performGather(set, block, grp, sol_kv[0], 0, 0);
            assembler->performGather(set, block, grp, params_kv[0], 4, 0);
          }
          auto cp = subview(assembler->groupData[block]->param, elem, ALL(), ALL());
          parallel_for("grp response get u", RangePolicy<AssemblyExec>(0, p_dof.extent(0)), MRHYDE_LAMBDA(const size_type n) {
            for (size_type n=0; n<numParamDOF.extent(0); n++) {
              for( int i=0; i<numParamDOF(n); i++ ) {
                p_dof(n,i) = cp(n,i);
              }
            } });

          View_EvalT2 p_ip("p_ip", numParamDOF.extent(0), assembler->groupData[block]->dimension);
          View_EvalT2 pgrad_ip("pgrad_ip", numParamDOF.extent(0), assembler->groupData[block]->dimension);

          for (size_type var = 0; var < numParamDOF.extent(0); var++)
          {
            int bnum = wset->paramusebasis[var];
            auto btype = wset->basis_types[bnum];

            auto cbasis = objectives[obj].sensor_basis[bnum];
            auto p_sv = subview(p_ip, var, ALL());
            auto p_dof_sv = subview(p_dof, var, ALL());

            parallel_for("grp response sensor uip", RangePolicy<AssemblyExec>(0, cbasis.extent(1)), MRHYDE_LAMBDA(const int dof) { p_sv(0) += p_dof_sv(dof) * cbasis(pt, dof, 0, 0); });

            if (btype == "HGRAD")
            {
              auto cbasis_grad = objectives[obj].sensor_basis_grad[bnum];
              auto p_dof_sv = subview(p_dof, var, ALL());
              auto pgrad_sv = subview(pgrad_ip, var, ALL());

              parallel_for("grp response sensor uip", RangePolicy<AssemblyExec>(0, cbasis.extent(1)), MRHYDE_LAMBDA(const int dof) {
                for (size_t dim=0; dim<cbasis_grad.extent(3); dim++) {
                  pgrad_sv(dim) += p_dof_sv(dof)*cbasis_grad(pt,dof,0,dim);
                } });
            }
          }
          wset->setParamPoint(p_ip);
          wset->setParamGradPoint(pgrad_ip);
        }

        View_Sc3 local_grad("local contrib to dobj/dstate",
                            assembler->groups[block][grp]->numElem,
                            assembler->groups[block][grp]->LIDs[set].extent(1), 1);

        wset->setSolutionPoint(u_ip);
        wset->setSolutionGradPoint(ugrad_ip);

        auto rdata = fman->evaluate(objectives[obj].name + " response", "point");
        EvalT diff = rdata(0, 0) - objectives[obj].sensor_data(pt, tindex);
        EvalT totaldiff = objectives[obj].weight * diff * diff;
        for (size_type nn = 0; nn < numDOF.extent(0); nn++)
        {
          for (size_type dof = 0; dof < numDOF(nn); dof++)
          {
            local_grad(elem, offsets(nn, dof), 0) += -totaldiff.fastAccessDx(offsets(nn, dof)); //*wts(elem,pt);
          }
        }

        assembler->scatterRes(grad_view, local_grad, assembler->groups[block][grp]->LIDs[set],
                              assembler->groups[block][grp]->phase_LIDs[set]);

        wset->isOnSide = false;
      }
    }

    linalg->exportVectorFromOverlapped(set, grad_tmp, grad_over);
    grad->update(1.0, *grad_tmp, 1.0);
  }

#endif
}

// ========================================================================================
// ========================================================================================

template <class Node>
void PostprocessManager<Node>::computeSensitivities(vector<vector_RCP> &u,
                                                    vector<vector_RCP> &u_stage,
                                                    vector<vector_RCP> &u_prev,
                                                    vector<vector_RCP> &adjoint,
                                                    const ScalarT &current_time,
                                                    const int &tindex,
                                                    const ScalarT &deltat,
                                                    MrHyDE_OptVector &gradient)
{

  Teuchos::TimeMonitor localtimer(*computeGradientTimer);
  debugger->print(1, "******** Starting PostprocessManager::computeSensitivities ...");

  typedef typename Node::device_type LA_device;
  typedef Tpetra::CrsMatrix<ScalarT, LO, GO, Node> LA_CrsMatrix;
  typedef Teuchos::RCP<LA_CrsMatrix> matrix_RCP;

  if (save_adjoint_solution) {
    for (size_t set = 0; set < soln.size(); ++set) {
      adj_soln[set]->store(adjoint[set], current_time, 0);
    }
  }
  DFAD obj_sens = 0.0;
  if (response_type != "discrete") {
    this->computeObjectiveGradParam(u, current_time, deltat, obj_sens);
  }

  size_t set = 0; // hard coded for now

  auto u_kv = u[set]->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  auto adjoint_kv = adjoint[set]->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);

  // KokkosTools::print(adjoint[0],"adjoint");

  if (params->num_active_params > 0) {

    params->sacadoizeParams(true);
    params->updateDynamicParams(tindex - 1);

    // vector<ScalarT> localsens(params->num_active_params);
    auto sgrad = gradient.getParameter();
    ROL::Ptr<std::vector<ScalarT>> scalar_grad;
    if (gradient.haveDynamicScalar()) {
      scalar_grad = sgrad[tindex - 1]->getVector();
    }
    else {
      scalar_grad = sgrad[0]->getVector();
    }
    vector<ScalarT> local_grad(scalar_grad->size(), 0.0);
    vector_RCP res = linalg->getNewVector(set, params->num_active_params);
    matrix_RCP J = linalg->getNewMatrix(set);
    vector_RCP res_over = linalg->getNewOverlappedVector(set, params->num_active_params);
    matrix_RCP J_over = linalg->getNewOverlappedMatrix(set);

    auto res_kv = res->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);

    res_over->putScalar(0.0);
    vector<vector_RCP> zero_vec;
    auto paramvec = params->getDiscretizedParamsOver();
    auto paramdot = params->getDiscretizedParamsDotOver();
    assembler->assembleJacRes(set, 0, u, u_stage, u_prev, u, zero_vec, zero_vec, false, true, false, false, 0,
                              res_over, J_over, isTD, current_time, false, false,            // store_adjPrev,
                              params->num_active_params, paramvec, paramdot, false, deltat); // is_final_time, deltat);

    linalg->exportVectorFromOverlapped(set, res, res_over);

    // KokkosTools::print(res,"dres/dp");

    linalg->writeToFile(J_over, res, u[0], "sens_jacobian.mm",
                        "sens_residual.mm", "sens_solution.mm");

    for (size_t paramiter = 0; paramiter < params->num_active_params; paramiter++) {
      // fine-scale
      if (assembler->groups[0][0]->group_data->multiscale) {
        ScalarT subsens = 0.0;
        for (size_t block = 0; block < assembler->groups.size(); ++block) {
          for (size_t grp = 0; grp < assembler->groups[block].size(); ++grp) {
            subsens = -assembler->groups[block][grp]->subgradient(0, paramiter);
            local_grad[paramiter] += subsens;
          }
        }
      }
      else { // coarse-scale

        ScalarT currsens = 0.0;
        for (size_t i = 0; i < res_kv.extent(0); i++) {
          currsens += adjoint_kv(i, 0) * res_kv(i, paramiter);
        }
        local_grad[paramiter] = -currsens;
      }
    }

    ScalarT localval = 0.0;
    ScalarT globalval = 0.0;
    int numderivs = (int)obj_sens.size();
    for (size_t paramiter = 0; paramiter < params->num_active_params; paramiter++) {
      localval = local_grad[paramiter];
      Teuchos::reduceAll(*Comm, Teuchos::REDUCE_SUM, 1, &localval, &globalval);
      // Comm->SumAll(&localval, &globalval, 1);
      ScalarT cobj = 0.0;

      if ((int)paramiter < numderivs) {
        cobj = obj_sens.fastAccessDx(paramiter);
      }
      globalval += cobj;
      (*scalar_grad)[paramiter] += globalval;
    }
    params->sacadoizeParams(false);
    params->updateDynamicParams(tindex - 1);
  }

  int numDiscParams = params->getNumParams(4);

  if (numDiscParams > 0) {

    auto disc_grad = gradient.getField();
    vector_RCP curr_grad;
    if (gradient.haveDynamicField()) {
      curr_grad = disc_grad[tindex - 1]->getVector();
    }
    else {
      curr_grad = disc_grad[0]->getVector();
    }
    
    auto sens = this->computeDiscreteSensitivities(u, adjoint, current_time, tindex, deltat);
    params->toControl(*sens, *curr_grad, true);

    vector_RCP sens_over = linalg->getNewOverlappedParamVector();
    auto sens_kv = sens_over->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
    
    for (size_t i = 0; i < params->paramOwnedAndShared.size(); i++) {
      ScalarT cobj = 0.0;
      if ((int)(i + params->num_active_params) < obj_sens.size()) {
        cobj = obj_sens.fastAccessDx(i + params->num_active_params);
      }
      sens_kv(i, 0) += cobj;
    }
    
    vector_RCP sensr = linalg->getNewParamVector();
    linalg->exportParamVectorFromOverlapped(sensr, sens_over);
    params->toControl(*sensr, *curr_grad, true);

  }
  //this->saveObjectiveGradientData(gradient);

  debugger->print(1, "******** Finished PostprocessManager::computeSensitivities ...");
}

// ========================================================================================
// ========================================================================================

template <class Node>
Teuchos::RCP<Tpetra::MultiVector<ScalarT, LO, GO, Node>>
PostprocessManager<Node>::computeDiscreteSensitivities(vector<vector_RCP> &u,
                                                       vector<vector_RCP> &adjoint,
                                                       const ScalarT &current_time,
                                                       const int &tindex,
                                                       const ScalarT &deltat)
{

  Teuchos::TimeMonitor localtimer(*computeDiscreteGradientTimer);
  debugger->print(1, "******** Starting PostprocessManager::computeDiscreteSensitivities ...");

  int set = 0; // hard-coded for now

  typedef Tpetra::CrsMatrix<ScalarT, LO, GO, Node> LA_CrsMatrix;
  typedef Teuchos::RCP<LA_CrsMatrix> matrix_RCP;
  
  vector_RCP gradient = linalg->getNewParamVector();
  vector_RCP res_over = linalg->getNewOverlappedVector(set);
  
  matrix_RCP J;
  bool reuse_jacobian = linalg->getParamStateJacobianReuse(set);
  if (reuse_jacobian) {
    J = linalg->getNewParamStateMatrix(set);
  }
  else {
    J = linalg->getNewParamStateMatrix(set);
    matrix_RCP J_over = linalg->getNewOverlappedParamStateMatrix(set);
    
    res_over->putScalar(0.0);
    J->setAllToScalar(0.0);
    J_over->setAllToScalar(0.0);
    vector<vector_RCP> zero_vec;
    params->sacadoizeParams(false);
    params->updateDynamicParams(tindex - 1);
    
    auto Psol = params->getDiscretizedParamsOver();
    auto Pdot = params->getDiscretizedParamsDotOver();
    
    assembler->assembleJacRes(set, 0, u, zero_vec, zero_vec, u, zero_vec, zero_vec, true, false, true, false, 0,
                              res_over, J_over, isTD, current_time, false, false,    // store_adjPrev,
                              params->num_active_params, Psol, Pdot, false, deltat); // is_final_time, deltat);
    
    
    linalg->fillCompleteParamState(set, J_over);
    
    linalg->exportParamStateMatrixFromOverlapped(set, J, J_over);
    
    linalg->fillCompleteParamState(set, J);
  }
  vector_RCP adj = linalg->getNewVector(set);
  adj->doExport(*(adjoint[set]), *(linalg->exporter[set]), Tpetra::REPLACE);
  J->apply(*adj, *gradient);

  debugger->print(1, "******** Finished PostprocessManager::computeDiscreteSensitivities ...");
  
  return gradient;
}


// ========================================================================================
// Expression walk and value probe of the explicit split objectives and regularizations
// ========================================================================================

template <class Node>
string PostprocessManager<Node>::checkExplicitForms(vector_RCP & E_over, vector_RCP & B_over, vector_RCP & p_over,
                                                   const ScalarT & eps, const ScalarT & mu, const bool & adjoint,
                                                   const bool & print)
{
  
  debugger->print(1, "******** Starting PostprocessManager::checkExplicitForms ...");
  
  typedef typename Node::device_type LA_device;
  typedef typename Node::execution_space LA_exec;
  bool data_avail = Kokkos::SpaceAccessibility<LA_exec, AssemblyDevice::memory_space>::accessible;
  TEUCHOS_TEST_FOR_EXCEPTION(!data_avail, std::runtime_error,
                             "Error: checkExplicitForms requires the LA and assembly devices to share memory.");
  explicit_forms_checked = true;
  
  typedef Kokkos::View<ScalarT*,AssemblyDevice> SliceT;
  auto slice = [](vector_RCP & v) {
    auto kv = v->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
    return SliceT(Kokkos::subview(kv, Kokkos::ALL(), 0));
  };
  vector_RCP E0 = linalg->getNewOverlappedVector(0), B0 = linalg->getNewOverlappedVector(1);
  E0->putScalar(0.0);
  B0->putScalar(0.0);
  SliceT E_v = slice(E_over), B_v = slice(B_over), E0_v = slice(E0), B0_v = slice(B0), P_v, P0_v, D_v;
  const bool have_params = (params->num_discretized_params > 0);
  if (have_params) {
    vector_RCP P = params->getDiscretizedParamsOver(), P0 = linalg->getNewOverlappedParamVector();
    P0->putScalar(0.0);
    P_v = slice(P);
    P0_v = slice(P0);
    D_v = Teuchos::is_null(p_over) ? P0_v : slice(p_over);
  }
  
  const ScalarT tol = 1.0e-12, inf = std::numeric_limits<ScalarT>::infinity();
  const int nrank = Comm->getSize(), rank = Comm->getRank();
  const string pname = params->discretized_param_names.empty() ? "p" : params->discretized_param_names[0];
  
  vector<string> names, keys;
  for (size_t r = 0; r < objectives.size(); ++r) {
    if (objectives[r].type == "integrated control" && objectives[r].weight != 0.0 &&
        std::find(names.begin(), names.end(), objectives[r].name) == names.end()) {
      names.push_back(objectives[r].name);
    }
    for (size_t g = 0; adjoint && g < objectives[r].regularizations.size(); ++g) {
      const regularization & reg = objectives[r].regularizations[g];
      const string key = objectives[r].name + "/" + reg.name;
      if (reg.weight != 0.0 && (reg.name == "l2reg" || reg.name == "curlreg") &&
          std::find(keys.begin(), keys.end(), key) == keys.end()) {
        keys.push_back(key);
      }
    }
  }
  const size_t nn = names.size(), nk = keys.size();
  // Per name: failing rank, degree in E and in B, rel diff of each part; per key: failing rank, rel diff
  vector<ScalarT> local(5*nn + 2*nk, 0.0), global(5*nn + 2*nk, 0.0);
  vector<string> lines(nn + nk);
  for (size_t n = 0; n < nn; ++n) {
    local[5*n+1] = -1.0;
    local[5*n+2] = -1.0;
  }
  
  auto evalAt = [&](const size_t & block, const size_t & grp, const string & fname, SliceT e, SliceT b, SliceT p) {
    assembler->performGather(0, block, grp, e, 0, 0);
    assembler->performGather(1, block, grp, b, 0, 0);
    if (have_params) {
      assembler->performGather(0, block, grp, p, 4, 0);
    }
    assembler->updateWorkset(block, grp, 0, 0, true);
    return assembler->function_managers[block]->evaluate(fname, "ip");
  };
  auto copyOf = [&](Vista<ScalarT> f, const size_type & numelem, const size_type & numip) {
    View_Sc2 c("explicit forms f(0)", numelem, numip);
    parallel_for("explicit forms copy", RangePolicy<AssemblyExec>(0,numelem), MRHYDE_LAMBDA (const int elem ) {
      for (size_type pt=0; pt<numip; ++pt) {
        c(elem,pt) = f(elem,pt);
      }
    });
    return c;
  };
  // Largest |f - f0 - 0.5 c |u|^2| / (|f - f0| + 0.5 c |u|^2) over the group, u = sum_j u_j basis_j
  auto maxRel = [&](CompressedView<View_Sc4> basis, LIDView LIDs, Kokkos::View<int**,AssemblyDevice> off, SliceT u,
                    const ScalarT c, Vista<ScalarT> f, View_Sc2 f0) {
    size_type numdof = basis.extent(1), numip = basis.extent(2), dim = basis.extent(3);
    ScalarT m = 0.0;
    parallel_reduce("explicit forms probe", RangePolicy<AssemblyExec>(0,LIDs.extent(0)),
                    MRHYDE_LAMBDA (const int elem, ScalarT & lm) {
      for (size_type pt=0; pt<numip; ++pt) {
        ScalarT v[3] = {0.0, 0.0, 0.0};
        for (size_type j=0; j<numdof; ++j) {
          ScalarT uj = u(LIDs(elem,off(0,j)));
          for (size_type d=0; d<dim; ++d) {
            v[d] += uj*basis(elem,j,pt,d);
          }
        }
        ScalarT ref = 0.0;
        for (size_type d=0; d<dim; ++d) {
          ref += 0.5*c*v[d]*v[d];
        }
        ScalarT dif = Kokkos::abs(f(elem,pt) - f0(elem,pt) - ref);
        ScalarT den = Kokkos::abs(f(elem,pt) - f0(elem,pt)) + Kokkos::abs(ref);
        ScalarT rel = den > 0.0 ? dif/den : (dif == 0.0 ? 0.0 : inf);
        rel = (rel == rel) ? rel : inf;
        lm = rel > lm ? rel : lm;
      }
    }, Kokkos::Max<ScalarT>(m));
    return m;
  };
  
  const vector<vector<string> > eb = {{"E[x]", "E[y]", "E[z]"}, {"B[x]", "B[y]", "B[z]"}};
  const vector<string> eb_inputs = {"E[x]", "E[y]", "E[z]", "B[x]", "B[y]", "B[z]", "x", "y", "z"};
  for (size_t r = 0; r < objectives.size(); ++r) {
    const size_t n = std::find(names.begin(), names.end(), objectives[r].name) - names.begin();
    const size_t block = objectives[r].block;
    if (n == nn || objectives[r].type != "integrated control" || assembler->groups[block].size() == 0) {
      continue;
    }
    const string & name = objectives[r].name;
    FunctionInputs in = assembler->function_managers[block]->inputs(name, "ip", eb);
    string leaf;
    for (const string & l : in.leaves) {
      if (leaf.empty() && std::find(eb_inputs.begin(), eb_inputs.end(), l) == eb_inputs.end()) {
        leaf = l;
      }
    }
    string line;
    if (!leaf.empty()) {
      line = "\n  objectives that read only E[x/y/z], B[x/y/z], x, y, z and constants, but '" + name + "' reads '" +
             leaf + "'";
    }
    else if (!in.nonpoly.empty()) {
      line = "\n  objectives that are sums of products of E[x/y/z] and B[x/y/z] with coefficients free of them, but '" +
             name + "' applies '" + in.nonpoly + "' to E or B";
    }
    else if (in.degree[0] > 2 || in.degree[1] > 2) {
      const size_t s = in.degree[0] > 2 ? 0 : 1;
      line = "\n  objectives at most quadratic in E and in B with no product of E and B, but '" + name +
             "' has degree " + std::to_string(in.degree[s]) + " in " + (s == 0 ? "E" : "B");
    }
    else if (in.cross) {
      line = "\n  objectives at most quadratic in E and in B with no product of E and B, but '" + name +
             "' multiplies E by B";
    }
    if (lines[n].empty()) {
      lines[n] = line;
    }
    for (size_t s = 0; s < 2; ++s) {
      local[5*n+1+s] = std::max(local[5*n+1+s], in.degree[s] < 0 ? 99.0 : (ScalarT)in.degree[s]);
    }
    
    auto wset = assembler->wkset[block];
    for (size_t grp = 0; grp < assembler->groups[block].size(); ++grp) {
      auto LIDs = assembler->groups[block][grp]->LIDs;
      Vista<ScalarT> f = evalAt(block, grp, name, E0_v, B0_v, P_v);
      View_Sc2 f0 = copyOf(f, LIDs[0].extent(0), wset->numip);
      Vista<ScalarT> fE = evalAt(block, grp, name, E_v, B0_v, P_v);
      local[5*n+3] = std::max(local[5*n+3], maxRel(wset->basis[wset->set_usebasis[0][0]], LIDs[0],
                                                   wset->set_offsets[0], E_v, eps, fE, f0));
      if (adjoint) {
        Vista<ScalarT> fB = evalAt(block, grp, name, E0_v, B_v, P_v);
        local[5*n+4] = std::max(local[5*n+4], maxRel(wset->basis[wset->set_usebasis[1][0]], LIDs[1],
                                                     wset->set_offsets[1], B_v, 1.0/mu, fB, f0));
      }
    }
  }
  
  for (size_t r = 0; r < objectives.size(); ++r) {
    const size_t block = objectives[r].block;
    if (assembler->groups[block].size() == 0) {
      continue;
    }
    for (size_t g = 0; g < objectives[r].regularizations.size(); ++g) {
      const regularization & reg = objectives[r].regularizations[g];
      const string key = objectives[r].name + "/" + reg.name;
      const size_t k = std::find(keys.begin(), keys.end(), key) - keys.begin();
      if (k == nk || reg.weight == 0.0) {
        continue;
      }
      const bool curl = (reg.name == "curlreg");
      const string field = curl ? "curl(" + pname + ")" : pname;
      FunctionInputs in = assembler->function_managers[block]->inputs(reg.name, "ip",
                                                                     {{field + "[x]", field + "[y]", field + "[z]"}});
      const vector<string> inputs = {field + "[x]", field + "[y]", field + "[z]", "x", "y", "z"};
      string leaf;
      for (const string & l : in.leaves) {
        if (leaf.empty() && std::find(inputs.begin(), inputs.end(), l) == inputs.end()) {
          leaf = l;
        }
      }
      string line;
      if (!leaf.empty()) {
        line = "\n  regularizations that read only " + pname + "[x/y/z] (l2reg) or curl(" + pname +
               ")[x/y/z] (curlreg), x, y, z and constants, but '" + key + "' reads '" + leaf + "'";
      }
      else if (!in.nonpoly.empty()) {
        line = "\n  regularizations that are sums of products of " + pname + "[x/y/z] (l2reg) or curl(" + pname +
               ")[x/y/z] (curlreg) with coefficients free of them, but '" + key + "' applies '" + in.nonpoly +
               "' to " + field;
      }
      else if (in.degree[0] > 2) {
        line = "\n  regularizations at most quadratic in " + pname + " (l2reg) or curl(" + pname + ") (curlreg), but '" +
               key + "' has degree " + std::to_string(in.degree[0]) + " in " + field;
      }
      if (lines[nn+k].empty()) {
        lines[nn+k] = line;
      }
      
      auto wset = assembler->wkset[block];
      const int pb = wset->paramusebasis[0];
      for (size_t grp = 0; grp < assembler->groups[block].size(); ++grp) {
        auto pLIDs = assembler->groups[block][grp]->paramLIDs;
        Vista<ScalarT> f = evalAt(block, grp, reg.name, E0_v, B0_v, P0_v);
        View_Sc2 r0 = copyOf(f, pLIDs.extent(0), wset->numip);
        Vista<ScalarT> rd = evalAt(block, grp, reg.name, E0_v, B0_v, D_v);
        local[5*nn+2*k+1] = std::max(local[5*nn+2*k+1],
                                     maxRel(curl ? wset->basis_curl[pb] : wset->basis[pb], pLIDs,
                                            wset->paramoffsets, D_v, 1.0, rd, r0));
      }
    }
  }
  
  for (size_t i = 0; i < nn + nk; ++i) {
    local[i < nn ? 5*i : 5*nn+2*(i-nn)] = lines[i].empty() ? 0.0 : (ScalarT)(nrank - rank);
  }
  if (!local.empty()) {
    Teuchos::reduceAll(*Comm, Teuchos::REDUCE_MAX, (int)local.size(), local.data(), global.data());
  }
  // The lowest rank that found a line sends it, so every rank throws the same message
  for (size_t i = 0; adjoint && i < nn + nk; ++i) {
    const ScalarT code = global[i < nn ? 5*i : 5*nn+2*(i-nn)];
    if (code > 0.0) {
      const int root = nrank - (int)code;
      int len = (int)lines[i].size();
      Teuchos::broadcast(*Comm, root, 1, &len);
      vector<char> buf(lines[i].begin(), lines[i].end());
      buf.resize(len);
      Teuchos::broadcast(*Comm, root, len, buf.data());
      lines[i].assign(buf.begin(), buf.end());
    }
  }
  
  auto sci = [](const ScalarT & v) {
    std::ostringstream ss;
    ss << std::scientific << std::setprecision(1) << v;
    return ss.str();
  };
  string fail;
  for (size_t n = 0; n < nn; ++n) {
    const bool walked = (global[5*n] == 0.0);
    ExplicitPart part[2] = {ExplicitPart::Other, ExplicitPart::Other};
    string clause;
    for (size_t s = 0; s < (adjoint ? 2 : 1); ++s) {
      const ScalarT deg = global[5*n+1+s], rel = global[5*n+3+s];
      // Without the adjoint only the E part is used: only a defect in a term with E (degree -1) counts
      const bool ok = adjoint ? walked : deg <= 2.0;
      part[s] = (ok && rel <= tol) ? ExplicitPart::Energy : (deg == 0.0 ? ExplicitPart::Zero : ExplicitPart::Other);
      clause += string(s == 0 ? "E" : "; B") + " part " +
                (part[s] == ExplicitPart::Energy ? "energy, rel diff " + sci(rel) :
                 part[s] == ExplicitPart::Zero ? string("zero") : "other, rel diff " + sci(rel));
    }
    for (size_t r = 0; r < objectives.size(); ++r) {
      if (objectives[r].name == names[n]) {
        objectives[r].explicit_part[0] = part[0];
        objectives[r].explicit_part[1] = part[1];
      }
    }
    if (print) {
      cout << "[EXPLICIT-FORMS] objective '" << names[n] << "': " << clause << endl;
    }
    if (adjoint && !walked) {
      fail += lines[n];
    }
    else if (adjoint && (part[0] != ExplicitPart::Energy || part[1] != ExplicitPart::Energy)) {
      fail += "\n  the EM energy 0.5*permittivity*|E|^2 + 0.5/permeability*|B|^2 as the function of every objective "
              "with a nonzero weight (the adjoint differentiates this form, not the function), but at a random (E, B) '" +
              names[n] + "' differs from it by " + sci(global[5*n+3]) + " (E part) and " + sci(global[5*n+4]) +
              " (B part) relative, each must be <= 1e-12";
    }
  }
  for (size_t k = 0; k < nk; ++k) {
    const ScalarT rel = global[5*nn+2*k+1];
    if (print) {
      cout << "[EXPLICIT-FORMS] regularization '" << keys[k] << "': rel diff " << sci(rel) << endl;
    }
    if (global[5*nn+2*k] > 0.0) {
      fail += lines[nn+k];
    }
    else if (!(rel <= tol)) {
      fail += "\n  l2reg = 0.5*|" + pname + "|^2 and curlreg = 0.5*|curl(" + pname + ")|^2 (the adjoint reads the name, "
              "not the function), but at a random " + pname + " '" + keys[k] + "' differs from it by " + sci(rel) +
              " relative, must be <= 1e-12";
    }
  }
  
  debugger->print(1, "******** Finished PostprocessManager::checkExplicitForms");
  
  return fail;
}

// ========================================================================================
// AD-free state gradient of the EM-energy objective (explicit split adjoint)
// ========================================================================================

template <class Node>
void PostprocessManager<Node>::addEnergyObjectiveGradState(const size_t & set, vector_RCP & sol,
                                                           const ScalarT & scale, vector_RCP & grad)
{
  
  debugger->print(1, "******** Starting PostprocessManager::addEnergyObjectiveGradState ...");
  
  typedef typename Node::device_type LA_device;
  typedef typename Node::execution_space LA_exec;
  bool data_avail = Kokkos::SpaceAccessibility<LA_exec, AssemblyDevice::memory_space>::accessible;
  TEUCHOS_TEST_FOR_EXCEPTION(!data_avail, std::runtime_error,
                             "Error: addEnergyObjectiveGradState requires the LA and assembly devices to share memory.");
  TEUCHOS_TEST_FOR_EXCEPTION(!explicit_forms_checked, std::runtime_error,
                             "Error: the explicit split objective kernels ran before checkExplicitForms.");
  
  vector_RCP grad_over = linalg->getNewOverlappedVector(set);
  grad_over->putScalar(0.0);
  
  auto sol_kv = sol->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  auto g_kv = grad_over->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  auto u_vec = Kokkos::subview(sol_kv, Kokkos::ALL(), 0);
  auto g_vec = Kokkos::subview(g_kv, Kokkos::ALL(), 0);
  
  for (size_t r = 0; r < objectives.size(); ++r) {
    // Regularizations are handled by addRegularizationGradParam; a zero weight carries only those
    if (objectives[r].type == "integrated control" && objectives[r].weight != 0.0 &&
        objectives[r].explicit_part[set] == ExplicitPart::Energy) {

      size_t block = objectives[r].block;
      if (assembler->groups[block].size() == 0) { // no elements of this block on this rank
        continue;
      }
      auto wset = assembler->wkset[block];
      TEUCHOS_TEST_FOR_EXCEPTION(wset->set_varlist[set].size() != 1, std::runtime_error,
                                 "Error: addEnergyObjectiveGradState requires one variable in the physics set.");
      ScalarT wt = objectives[r].weight*scale;
      
      for (size_t grp = 0; grp < assembler->groups[block].size(); ++grp) {
        
        assembler->updateWorkset(block, grp, 0, 0, true);
        
        auto basis = wset->basis[wset->set_usebasis[set][0]];
        auto wts = wset->wts;
        auto off = Kokkos::subview(wset->set_offsets[set], 0, Kokkos::ALL());
        auto LIDs = assembler->groups[block][grp]->LIDs[set];
        size_type numdof = basis.extent(1);
        size_type numip = basis.extent(2);
        size_type dim = basis.extent(3);
        
        // grad_i += wt*int u.v_i, u = sum_j u_j v_j
        parallel_for("explicit adjoint energy objective grad",
                     RangePolicy<AssemblyExec>(0,LIDs.extent(0)),
                     MRHYDE_LAMBDA (const int elem ) {
          for (size_type pt=0; pt<numip; ++pt) {
            ScalarT u[3] = {0.0, 0.0, 0.0};
            for (size_type j=0; j<numdof; ++j) {
              ScalarT uj = u_vec(LIDs(elem,off(j)));
              for (size_type d=0; d<dim; ++d) {
                u[d] += uj*basis(elem,j,pt,d);
              }
            }
            for (size_type i=0; i<numdof; ++i) {
              ScalarT val = 0.0;
              for (size_type d=0; d<dim; ++d) {
                val += u[d]*basis(elem,i,pt,d);
              }
              Kokkos::atomic_add(&(g_vec(LIDs(elem,off(i)))), wt*val*wts(elem,pt));
            }
          }
        });
      }
    }
  }
  
  vector_RCP g_owned = linalg->getNewVector(set);
  if (linalg->getHaveOverlapped()) {
    linalg->exportVectorFromOverlapped(set, g_owned, grad_over);
  }
  else {
    g_owned->assign(*grad_over);
  }
  grad->update(1.0, *g_owned, 1.0);
  
  debugger->print(1, "******** Finished PostprocessManager::addEnergyObjectiveGradState");
}

// ========================================================================================
// AD-free end-point term of the EM-energy objective (explicit split, second order)
// ========================================================================================

template <class Node>
void PostprocessManager<Node>::addEnergyEndTerm(const size_t & set, vector_RCP & sol, const ScalarT & scale)
{
  
  debugger->print(1, "******** Starting PostprocessManager::addEnergyEndTerm ...");
  
  typedef typename Node::device_type LA_device;
  typedef typename Node::execution_space LA_exec;
  bool data_avail = Kokkos::SpaceAccessibility<LA_exec, AssemblyDevice::memory_space>::accessible;
  TEUCHOS_TEST_FOR_EXCEPTION(!data_avail, std::runtime_error,
                             "Error: addEnergyEndTerm requires the LA and assembly devices to share memory.");
  TEUCHOS_TEST_FOR_EXCEPTION(!explicit_forms_checked, std::runtime_error,
                             "Error: the explicit split objective kernels ran before checkExplicitForms.");
  
  auto sol_kv = sol->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  auto u_vec = Kokkos::subview(sol_kv, Kokkos::ALL(), 0);
  
  // The same objectives and integrand as addEnergyObjectiveGradState: weight*scale*int |u|^2/2
  vector<ScalarT> local(objectives.size(), 0.0), global(objectives.size(), 0.0);
  for (size_t r = 0; r < objectives.size(); ++r) {
    // An objective whose E part is not the energy keeps the rectangle rule on E
    if (objectives[r].type == "integrated control" && objectives[r].weight != 0.0 &&
        objectives[r].explicit_part[0] == ExplicitPart::Energy) {

      size_t block = objectives[r].block;
      if (assembler->groups[block].size() == 0) { // no elements of this block on this rank
        continue;
      }
      auto wset = assembler->wkset[block];
      TEUCHOS_TEST_FOR_EXCEPTION(wset->set_varlist[set].size() != 1, std::runtime_error,
                                 "Error: addEnergyEndTerm requires one variable in the physics set.");
      
      for (size_t grp = 0; grp < assembler->groups[block].size(); ++grp) {
        
        assembler->updateWorkset(block, grp, 0, 0, true);
        
        auto basis = wset->basis[wset->set_usebasis[set][0]];
        auto wts = wset->wts;
        auto off = Kokkos::subview(wset->set_offsets[set], 0, Kokkos::ALL());
        auto LIDs = assembler->groups[block][grp]->LIDs[set];
        size_type numdof = basis.extent(1);
        size_type numip = basis.extent(2);
        size_type dim = basis.extent(3);
        
        Kokkos::View<ScalarT[1], AssemblyDevice> usum("energy end term sum");
        parallel_for("explicit split energy end term",
                     RangePolicy<AssemblyExec>(0,LIDs.extent(0)),
                     MRHYDE_LAMBDA (const int elem ) {
          ScalarT val = 0.0;
          for (size_type pt=0; pt<numip; ++pt) {
            ScalarT u[3] = {0.0, 0.0, 0.0};
            for (size_type j=0; j<numdof; ++j) {
              ScalarT uj = u_vec(LIDs(elem,off(j)));
              for (size_type d=0; d<dim; ++d) {
                u[d] += uj*basis(elem,j,pt,d);
              }
            }
            for (size_type d=0; d<dim; ++d) {
              val += u[d]*u[d]*wts(elem,pt);
            }
          }
          Kokkos::atomic_add(&(usum(0)), val);
        });
        auto usum_host = Kokkos::create_mirror_view(usum);
        Kokkos::deep_copy(usum_host, usum);
        local[r] += 0.5*objectives[r].weight*scale*usum_host(0);
      }
    }
  }
  if (!objectives.empty()) {
    Teuchos::reduceAll(*Comm, Teuchos::REDUCE_SUM, (int)objectives.size(), local.data(), global.data());
  }
  for (size_t r = 0; r < objectives.size(); ++r) {
    objectives[r].objective_end_term += global[r];
  }
  
  debugger->print(1, "******** Finished PostprocessManager::addEnergyEndTerm");
}

// ========================================================================================
// AD-free control transpose F^T mu_E (explicit split adjoint)
// ========================================================================================

template <class Node>
void PostprocessManager<Node>::computeControlTranspose(vector_RCP & muE, const ScalarT & scale,
                                                      const vector<bool> & control_block, vector_RCP & sens)
{
  
  debugger->print(1, "******** Starting PostprocessManager::computeControlTranspose ...");
  
  typedef typename Node::device_type LA_device;
  typedef typename Node::execution_space LA_exec;
  bool data_avail = Kokkos::SpaceAccessibility<LA_exec, AssemblyDevice::memory_space>::accessible;
  TEUCHOS_TEST_FOR_EXCEPTION(!data_avail, std::runtime_error,
                             "Error: computeControlTranspose requires the LA and assembly devices to share memory.");
  TEUCHOS_TEST_FOR_EXCEPTION(params->discretized_param_names.size() != 1, std::runtime_error,
                             "Error: the explicit split adjoint requires exactly one discretized parameter.");
  
  vector_RCP p_over = linalg->getNewOverlappedParamVector();
  p_over->putScalar(0.0);
  
  auto mu_kv = muE->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  auto p_kv = p_over->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  auto mu_vec = Kokkos::subview(mu_kv, Kokkos::ALL(), 0);
  auto p_vec = Kokkos::subview(p_kv, Kokkos::ALL(), 0);
  
  for (size_t block=0; block<blocknames.size(); ++block) {
    if (!control_block[block]) {
      continue;
    }
    auto wset = assembler->wkset[block];
    for (size_t grp = 0; grp < assembler->groups[block].size(); ++grp) {
      
      assembler->updateWorkset(block, grp, 0, 0, true);
      
      auto ebasis = wset->basis[wset->set_usebasis[0][0]];
      auto pcurl = wset->basis_curl[wset->paramusebasis[0]];
      auto wts = wset->wts;
      auto eoff = Kokkos::subview(wset->set_offsets[0], 0, Kokkos::ALL());
      auto poff = Kokkos::subview(wset->paramoffsets, 0, Kokkos::ALL());
      auto LIDs = assembler->groups[block][grp]->LIDs[0];
      auto pLIDs = assembler->groups[block][grp]->paramLIDs;
      size_type numedof = ebasis.extent(1);
      size_type numpdof = pcurl.extent(1);
      size_type numip = ebasis.extent(2);
      size_type dim = ebasis.extent(3);
      ScalarT wt = scale;
      
      // p_k += scale*int curl(phi_k).mu_E
      parallel_for("explicit adjoint control transpose",
                   RangePolicy<AssemblyExec>(0,LIDs.extent(0)),
                   MRHYDE_LAMBDA (const int elem ) {
        for (size_type pt=0; pt<numip; ++pt) {
          ScalarT m[3] = {0.0, 0.0, 0.0};
          for (size_type j=0; j<numedof; ++j) {
            ScalarT mj = mu_vec(LIDs(elem,eoff(j)));
            for (size_type d=0; d<dim; ++d) {
              m[d] += mj*ebasis(elem,j,pt,d);
            }
          }
          for (size_type k=0; k<numpdof; ++k) {
            ScalarT val = 0.0;
            for (size_type d=0; d<dim; ++d) {
              val += m[d]*pcurl(elem,k,pt,d);
            }
            Kokkos::atomic_add(&(p_vec(pLIDs(elem,poff(k)))), wt*val*wts(elem,pt));
          }
        }
      });
    }
  }
  
  linalg->exportParamVectorFromOverlapped(sens, p_over);

  debugger->print(1, "******** Finished PostprocessManager::computeControlTranspose");
}

// ========================================================================================
// AD-free gradient of the l2reg/curlreg regularizations (explicit split adjoint)
// ========================================================================================

template <class Node>
void PostprocessManager<Node>::addRegularizationGradParam(vector_RCP & p_over, const ScalarT & scale, vector_RCP & grad)
{

  Teuchos::TimeMonitor localtimer(*regGradParamTimer);

  debugger->print(1, "******** Starting PostprocessManager::addRegularizationGradParam ...");

  typedef typename Node::device_type LA_device;
  typedef typename Node::execution_space LA_exec;
  bool data_avail = Kokkos::SpaceAccessibility<LA_exec, AssemblyDevice::memory_space>::accessible;
  TEUCHOS_TEST_FOR_EXCEPTION(!data_avail, std::runtime_error,
                             "Error: addRegularizationGradParam requires the LA and assembly devices to share memory.");

  // The objectives (and their regularizations) are the same on every rank, so this return is rank-uniform
  bool have_regs = false;
  for (size_t r = 0; r < objectives.size(); ++r) {
    have_regs = have_regs || (objectives[r].regularizations.size() > 0);
  }
  if (!have_regs) {
    return;
  }

  // Work vectors kept across calls: this runs once per time slot in every adjoint and incremental sweep
  if (Teuchos::is_null(reg_grad_over)) {
    reg_grad_over = linalg->getNewOverlappedParamVector();
    reg_grad_owned = linalg->getNewParamVector();
  }
  reg_grad_over->putScalar(0.0);

  // The regularization gradient is linear in p with a fixed operator, so its element matrices are built on
  // the first call and reused: K_e(k,j) = int (wl2 phi_j.phi_k + wcurl curl(phi_j).curl(phi_k)), where wl2
  // and wcurl sum the weights of the objective's l2reg and curlreg. The time weight (scale) is applied per call.
  if (!have_reg_elem_mats) {
    reg_elem_mats = vector<vector<View_Sc3>>(objectives.size());
    for (size_t r = 0; r < objectives.size(); ++r) {
      if (objectives[r].regularizations.size() == 0) {
        continue;
      }

      ScalarT wl2 = 0.0, wcurl = 0.0;
      for (size_t reg = 0; reg < objectives[r].regularizations.size(); ++reg) {
        auto & thisreg = objectives[r].regularizations[reg];
        TEUCHOS_TEST_FOR_EXCEPTION(thisreg.type != "integrated" || thisreg.location != "volume", std::runtime_error,
                                   "Error: the explicit split adjoint only supports integrated volume regularizations (" + thisreg.name + ").");
        TEUCHOS_TEST_FOR_EXCEPTION(thisreg.name != "l2reg" && thisreg.name != "curlreg", std::runtime_error,
                                   "Error: the explicit split adjoint only supports the regularizations 'l2reg' (0.5*|p|^2) and 'curlreg' (0.5*|curl p|^2), not " + thisreg.name + ".");
        if (thisreg.name == "curlreg") {
          wcurl += thisreg.weight;
        }
        else {
          wl2 += thisreg.weight;
        }
      }
      bool use_l2 = (wl2 != 0.0), use_curl = (wcurl != 0.0);
      if (!use_l2 && !use_curl) {
        continue;
      }

      size_t block = objectives[r].block;
      if (assembler->groups[block].size() == 0) { // no elements of this block on this rank
        continue;
      }
      auto wset = assembler->wkset[block];
      int pb = wset->paramusebasis[0];

      for (size_t grp = 0; grp < assembler->groups[block].size(); ++grp) {

        // A group that stores its basis (or uses the basis database) holds the parameter basis, its curl and
        // the weights already; otherwise updateWorkset computes them.
        auto group = assembler->groups[block][grp];
        CompressedView<View_Sc4> pbasis, pcurl;
        CompressedView<View_Sc2> wts;
        if (group->storeAll || group->group_data->use_basis_database) {
          if (use_l2) pbasis = group->basis[pb];
          if (use_curl) pcurl = group->basis_curl[pb];
          wts = group->wts;
        }
        else {
          assembler->updateWorkset(block, grp, 0, 0, true);
          if (use_l2) pbasis = wset->basis[pb];
          if (use_curl) pcurl = wset->basis_curl[pb];
          wts = wset->wts;
        }

        auto & refbasis = use_l2 ? pbasis : pcurl;
        size_type numelem = group->paramLIDs.extent(0);
        size_type numpdof = refbasis.extent(1);
        size_type numip = refbasis.extent(2);
        size_type dim = refbasis.extent(3);

        View_Sc3 Kmat("regularization element matrices", numelem, numpdof, numpdof);
        parallel_for("explicit adjoint regularization element matrices",
                     RangePolicy<AssemblyExec>(0,numelem),
                     MRHYDE_LAMBDA (const int elem ) {
          for (size_type k=0; k<numpdof; ++k) {
            for (size_type j=0; j<numpdof; ++j) {
              ScalarT val = 0.0;
              for (size_type pt=0; pt<numip; ++pt) {
                ScalarT ip_val = 0.0;
                for (size_type d=0; d<dim; ++d) {
                  if (use_l2) ip_val += wl2*pbasis(elem,j,pt,d)*pbasis(elem,k,pt,d);
                  if (use_curl) ip_val += wcurl*pcurl(elem,j,pt,d)*pcurl(elem,k,pt,d);
                }
                val += ip_val*wts(elem,pt);
              }
              Kmat(elem,k,j) = val;
            }
          }
        });
        reg_elem_mats[r].push_back(Kmat);
      }
    }
    have_reg_elem_mats = true;
  }

  auto p_kv = p_over->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  auto g_kv = reg_grad_over->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  auto p_vec = Kokkos::subview(p_kv, Kokkos::ALL(), 0);
  auto g_vec = Kokkos::subview(g_kv, Kokkos::ALL(), 0);

  for (size_t r = 0; r < reg_elem_mats.size(); ++r) {
    if (reg_elem_mats[r].size() == 0) { // no regularization, or no elements of this block on this rank
      continue;
    }
    size_t block = objectives[r].block;
    auto poff = Kokkos::subview(assembler->wkset[block]->paramoffsets, 0, Kokkos::ALL());

    for (size_t grp = 0; grp < reg_elem_mats[r].size(); ++grp) {
      auto Kmat = reg_elem_mats[r][grp];
      auto pLIDs = assembler->groups[block][grp]->paramLIDs;
      size_type numpdof = Kmat.extent(1);
      ScalarT sc = scale;

      // g_k += scale * sum_j K_e(k,j) p_j
      parallel_for("explicit adjoint regularization grad",
                   RangePolicy<AssemblyExec>(0,Kmat.extent(0)),
                   MRHYDE_LAMBDA (const int elem ) {
        for (size_type k=0; k<numpdof; ++k) {
          ScalarT val = 0.0;
          for (size_type j=0; j<numpdof; ++j) {
            val += Kmat(elem,k,j)*p_vec(pLIDs(elem,poff(j)));
          }
          Kokkos::atomic_add(&(g_vec(pLIDs(elem,poff(k)))), sc*val);
        }
      });
    }
  }

  linalg->exportParamVectorFromOverlapped(reg_grad_owned, reg_grad_over);
  grad->update(1.0, *reg_grad_owned, 1.0);

  debugger->print(1, "******** Finished PostprocessManager::addRegularizationGradParam");
}
