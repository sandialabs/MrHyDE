/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for
 large-scale multiphysics and multiscale systems.
 
 Questions? Contact Tim Wildey (tmwilde@sandia.gov)
************************************************************************/

// ========================================================================================
// ========================================================================================

template<class Node>
void AssemblyManager<Node>::getWeightedMass(const size_t & set,
                                            matrix_RCP & mass,
                                            vector_RCP & diagMass,
                                            const bool use_unit_weights,
                                            const bool store_element_mass) {
  
  Teuchos::TimeMonitor localtimer(*set_init_timer);
  
  using namespace std;

  debugger->print("**** Starting AssemblyManager::getWeightedMass ...");
  
  typedef typename Node::execution_space LA_exec;
  bool use_atomics_ = false;
  if (LA_exec().concurrency() > 1) {
    use_atomics_ = true;
  }
  bool compute_matrix = true;
  if (lump_mass || matrix_free) {
    compute_matrix = false;
  }
  bool use_jacobi = true;
  if (lump_mass) {
    use_jacobi = false;
  }
  
  typedef typename Tpetra::CrsMatrix<ScalarT, LO, GO, Node >::local_matrix_device_type local_matrix;
  local_matrix localMatrix;
  
  // TMW TODO: This probably won't work if the LA_device is not the AssemblyDevice
  
  if (compute_matrix) {
    localMatrix = mass->getLocalMatrixDevice();
  }
  
  auto diag_view = diagMass->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  // Can the LA_device execution_space access the AssemblyDevice data?
  bool data_avail = true;
  if (!Kokkos::SpaceAccessibility<LA_exec, AssemblyDevice::memory_space>::accessible) {
    data_avail = false;
  }
  
  for (size_t block=0; block<groups.size(); ++block) {
    
    auto offsets = wkset[block]->offsets;
    auto numDOF = groupData[block]->num_dof;
    bool sparse_mass = groupData[block]->use_sparse_mass;

    // Unit weights give the unweighted basis mass matrix.
    vector<ScalarT> unit_wts(numDOF.extent(0), Teuchos::ScalarTraits<ScalarT>::one());

    // Averaged loss: the element mass of variable lvar is scaled by 1 + lwts(elem)
    int lvar = -1;
    if (!use_unit_weights && (int)set == averaged_loss_set) {
      lvar = averaged_loss_varnum[block];
    }
    if (lvar >= 0 && !data_avail) {
      throw std::runtime_error("Error: averaged loss requires the LA device to access assembly data");
    }

    // Create mirrors on LA_Device
    // This might be unnecessary, but it only happens once per block
    auto offsets_ladev = create_mirror(LA_exec(),offsets);
    deep_copy(offsets_ladev,offsets);
    
    auto numDOF_ladev = create_mirror(LA_exec(),numDOF);
    deep_copy(numDOF_ladev,numDOF);
    
    for (size_t grp=0; grp<groups[block].size(); ++grp) {
      
      auto LIDs = groups[block][grp]->LIDs[set];
      View_Sc1 lwts;
      if (lvar >= 0) {
        lwts = averaged_loss_wts[block][grp];
      }

      if (sparse_mass) {
        auto curr_mass = groupData[block]->sparse_database_mass[set];
        if (!curr_mass->getStatus()) {
          curr_mass->setLocalColumns(offsets,numDOF);
        }
        auto values = curr_mass->getValues();
        auto local_columns = curr_mass->getLocalColumns();
        auto nnz = curr_mass->getNNZPerRow();
        auto index = groups[block][grp]->basis_index;

        parallel_for("assembly insert Jac",
                       RangePolicy<LA_exec>(0,LIDs.extent(0)),
                       MRHYDE_LAMBDA (const int elem ) {
          
            LO eindex = index(elem);
            for (size_type n=0; n<numDOF.extent(0); ++n) {
              for (int j=0; j<numDOF(n); j++) {
                LO localrow = offsets(n,j);
                LO globalrow = LIDs(elem,localrow);

                ScalarT val = 0.0;
                if (use_jacobi) {
                  for (size_type k=0; k<nnz(eindex,localrow); k++ ) {
                    LO localcol = offsets(n,local_columns(eindex,localrow,k));
                    LO globalcol = LIDs(elem,localcol);
                    if (globalrow == globalcol) {
                      val = values(eindex,localrow,k);
                    }
                  }
                }
                else {
                  for (size_type k=0; k<nnz(eindex,localrow); k++ ) {
                    val += values(eindex,localrow,k);
                  }
                }
                if ((int)n == lvar) {
                  val *= 1.0 + lwts(elem);
                }
                
                if (use_atomics_) {
                  Kokkos::atomic_add(&(diag_view(globalrow,0)), val);
                }
                else {
                  diag_view(globalrow,0) += val;
                }
                
              }
            }
        });
      }
      else {
        auto & wts = use_unit_weights ? unit_wts : physics->mass_wts[set][block];
        auto localmass = this->getWeightedMass(block, grp, wts, store_element_mass);
      
        if (data_avail) {
        
          // Build the diagonal of the mass matrix
          // Mostly for Jacobi preconditioning
        
          parallel_for("assembly insert Jac",
                       RangePolicy<LA_exec>(0,LIDs.extent(0)),
                       MRHYDE_LAMBDA (const int elem ) {
          
            int row = 0;
            LO rowIndex = 0;
          
            for (size_type n=0; n<numDOF.extent(0); ++n) {
              for (int j=0; j<numDOF(n); j++) {
                row = offsets(n,j);
                rowIndex = LIDs(elem,row);
              
                ScalarT val = 0.0;
                if (use_jacobi) {
                  val = localmass(elem,row,row);
                }
                else {
                  for (int k=0; k<numDOF(n); k++) {
                    int col = offsets(n,k);
                    val += abs(localmass(elem,row,col));
                  }
                }
                if ((int)n == lvar) {
                  val *= 1.0 + lwts(elem);
                }
              
                if (use_atomics_) {
                  Kokkos::atomic_add(&(diag_view(rowIndex,0)), val);
                }
                else {
                  diag_view(rowIndex,0) += val;
                }
                
              }
            }
          });
        
          // Build the mass matrix if requested
          if (compute_matrix) {
            parallel_for("assembly insert Jac",
                         RangePolicy<LA_exec>(0,LIDs.extent(0)),
                         MRHYDE_LAMBDA (const int elem ) {
              
              int row = 0;
              LO rowIndex = 0;
            
              int col = 0;
              LO cols[1028];
              ScalarT vals[1028];
              for (size_type n=0; n<numDOF.extent(0); ++n) {
                const size_type numVals = numDOF(n);
                ScalarT fac = ((int)n == lvar) ? 1.0 + lwts(elem) : 1.0;
                for (int j=0; j<numDOF(n); j++) {
                  row = offsets(n,j);
                  rowIndex = LIDs(elem,row);
                  for (int k=0; k<numDOF(n); k++) {
                    col = offsets(n,k);
                    vals[k] = fac*localmass(elem,row,col);
                    cols[k] = LIDs(elem,col);
                  }
                
                  localMatrix.sumIntoValues(rowIndex, cols, numVals, vals, false, use_atomics_);
                }
              }
            });
          }
        
        }
      
      else {
        auto localmass_ladev = create_mirror(LA_exec(),localmass.getView());
        deep_copy(localmass_ladev,localmass.getView());
        
        auto LIDs_ladev = create_mirror(LA_exec(),LIDs);
        deep_copy(LIDs_ladev,LIDs);
        
        // Build the diagonal of the mass matrix
        // Mostly for Jacobi preconditioning
        
        parallel_for("assembly insert Jac",
                     RangePolicy<LA_exec>(0,LIDs_ladev.extent(0)),
                     MRHYDE_LAMBDA (const int elem ) {
          
          int row = 0;
          LO rowIndex = 0;
          
          for (size_type n=0; n<numDOF_ladev.extent(0); ++n) {
            for (int j=0; j<numDOF_ladev(n); j++) {
              row = offsets_ladev(n,j);
              rowIndex = LIDs_ladev(elem,row);
              
              ScalarT val = 0.0;
              if (use_jacobi) {
                val = localmass_ladev(elem,row,row);
              }
              else {
                for (int k=0; k<numDOF_ladev(n); k++) {
                  int col = offsets_ladev(n,k);
                  val += localmass_ladev(elem,row,col);
                }
              }
              
              if (use_atomics_) {
                Kokkos::atomic_add(&(diag_view(rowIndex,0)), val);
              }
              else {
                diag_view(rowIndex,0) += val;
              }
              
            }
          }
        });
        
        // Build the mass matrix if requested
        if (compute_matrix) {
          parallel_for("assembly insert Jac",
                       RangePolicy<LA_exec>(0,LIDs_ladev.extent(0)),
                       MRHYDE_LAMBDA (const int elem ) {
            
            int row = 0;
            LO rowIndex = 0;
            
            int col = 0;
            LO cols[1028];
            ScalarT vals[1028];
            for (size_type n=0; n<numDOF_ladev.extent(0); ++n) {
              const size_type numVals = numDOF_ladev(n);
              for (int j=0; j<numDOF_ladev(n); j++) {
                row = offsets_ladev(n,j);
                rowIndex = LIDs_ladev(elem,row);
                for (int k=0; k<numDOF_ladev(n); k++) {
                  col = offsets_ladev(n,k);
                  vals[k] = localmass_ladev(elem,row,col);
                  cols[k] = LIDs_ladev(elem,col);
                }
                
                localMatrix.sumIntoValues(rowIndex, cols, numVals, vals, false, use_atomics_);
              }
            }
          });
        }
        
      }
      
      }
      
    }
  }
  
  if (compute_matrix) {
    mass->fillComplete();
  }
  
  debugger->print("**** Finished AssemblyManager::getWeightedMass ...");
  
}

// ========================================================================================
// Per-element weights for the averaged loss, scale*cbar_e/mwt, where cbar_e is the element
// average of the "averaged loss coefficient" function. getWeightedMass and
// applyMassMatrixFree multiply the element mass of the loss variable by 1 + these weights,
// which gives M + scale*M_c with M_c = sum_e cbar_e*M_e (the full element mass).
// ========================================================================================

template<class Node>
void AssemblyManager<Node>::setAveragedLossWeights(const size_t & set, const string & var,
                                                   const ScalarT & scale) {

  debugger->print("**** Starting AssemblyManager::setAveragedLossWeights ...");

  averaged_loss_set = set;
  averaged_loss_varnum = vector<int>(groups.size(),-1);
  averaged_loss_wts = vector<vector<View_Sc1> >(groups.size());

  for (size_t block=0; block<groups.size(); ++block) {

    // Find the loss variable on this block (it may not be active everywhere)
    int varnum = -1;
    for (size_t j=0; j<physics->var_list[set][block].size(); ++j) {
      if (physics->var_list[set][block][j] == var) {
        varnum = j;
      }
    }
    averaged_loss_varnum[block] = varnum;
    if (varnum < 0) {
      continue;
    }

    ScalarT mwt = physics->mass_wts[set][block][varnum];

    for (size_t grp=0; grp<groups[block].size(); ++grp) {

      auto LIDs = groups[block][grp]->LIDs[set];

      // Element average of the loss coefficient
      this->updateWorkset(block, grp, 0, 0, true);
      auto coeff = this->evaluateFunction(block, "averaged loss coefficient", "ip");
      auto wts = wkset[block]->wts;
      View_Sc1 cavg("averaged loss coefficient per element", LIDs.extent(0));
      parallel_for("averaged loss coeff",
                   RangePolicy<AssemblyExec>(0,LIDs.extent(0)),
                   MRHYDE_LAMBDA (const int elem ) {
        ScalarT num = 0.0, den = 0.0;
        for (size_type pt=0; pt<wts.extent(1); ++pt) {
          num += coeff(elem,pt)*wts(elem,pt);
          den += wts(elem,pt);
        }
        cavg(elem) = scale*num/den/mwt;
      });
      averaged_loss_wts[block].push_back(cavg);
    }
  }

  debugger->print("**** Finished AssemblyManager::setAveragedLossWeights ...");

}

// ========================================================================================
// ========================================================================================

template<class Node>
void AssemblyManager<Node>::getParamMass(matrix_RCP & mass,
                                         vector_RCP & diagMass,
                                         const ScalarT & l2_weight,
                                         const ScalarT & seminorm_weight,
                                         const vector<bool> & include_block,
                                         const bool compute_matrix) {
  
  Teuchos::TimeMonitor localtimer(*set_init_timer);
  
  using namespace std;

  debugger->print("**** Starting AssemblyManager::getParamMass ...");
  
  // The plain mass keeps its own element kernel; the weighted kernel rounds differently under FMA.
  bool combine_terms = (seminorm_weight != 0.0) || (l2_weight != 1.0);
  
  typedef typename Node::execution_space LA_exec;
  bool use_atomics_ = false;
  if (LA_exec().concurrency() > 1) {
    use_atomics_ = true;
  }
  // compute_matrix comes from the caller: the parameter metric does not follow the state's
  // matrix-free setting. A lumped state still gives the lumped diagonal.
  bool use_jacobi = true;
  if (lump_mass) {
    use_jacobi = false;
  }
  
  typedef typename Tpetra::CrsMatrix<ScalarT, LO, GO, Node >::local_matrix_device_type local_matrix;
  local_matrix localMatrix;
  
  // TMW TODO: This probably won't work if the LA_device is not the AssemblyDevice
  
  if (compute_matrix) {
    localMatrix = mass->getLocalMatrixDevice();
  }
  
  auto diag_view = diagMass->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  // Can the LA_device execution_space access the AssemblyDevice data?
  bool data_avail = true;
  if (!Kokkos::SpaceAccessibility<LA_exec, AssemblyDevice::memory_space>::accessible) {
    data_avail = false;
  }
  
  for (size_t block=0; block<groups.size(); ++block) {
    
    if (!include_block[block]) {
      continue;
    }
    
    auto offsets = wkset[block]->paramoffsets;
    auto numDOF = groupData[block]->num_param_dof;
    bool sparse_mass = false; //groupData[block]->use_sparse_mass;

    // Create mirrors on LA_Device
    // This might be unnecessary, but it only happens once per block
    auto offsets_ladev = create_mirror(LA_exec(),offsets);
    deep_copy(offsets_ladev,offsets);
    
    auto numDOF_ladev = create_mirror(LA_exec(),numDOF);
    deep_copy(numDOF_ladev,numDOF);
    
    for (size_t grp=0; grp<groups[block].size(); ++grp) {
      
      auto LIDs = groups[block][grp]->paramLIDs;

      if (sparse_mass) {
        /*
        auto curr_mass = groupData[block]->sparse_database_mass[set];
        if (!curr_mass->getStatus()) {
          curr_mass->setLocalColumns(offsets,numDOF);
        }
        auto values = curr_mass->getValues();
        auto local_columns = curr_mass->getLocalColumns();
        auto nnz = curr_mass->getNNZPerRow();
        auto index = groups[block][grp]->basis_index;

        parallel_for("assembly insert Jac",
                       RangePolicy<LA_exec>(0,LIDs.extent(0)),
                       MRHYDE_LAMBDA (const int elem ) {
          
            LO eindex = index(elem);
            for (size_type n=0; n<numDOF.extent(0); ++n) {
              for (int j=0; j<numDOF(n); j++) {
                LO localrow = offsets(n,j);
                LO globalrow = LIDs(elem,localrow);

                ScalarT val = 0.0;
                if (use_jacobi) {
                  for (size_type k=0; k<nnz(eindex,localrow); k++ ) {
                    LO localcol = offsets(n,local_columns(eindex,localrow,k));
                    LO globalcol = LIDs(elem,localcol);
                    if (globalrow == globalcol) {
                      val = values(eindex,localrow,k);
                    }
                  }
                }
                else {
                  for (size_type k=0; k<nnz(eindex,localrow); k++ ) {
                    val += values(eindex,localrow,k);
                  }
                }
                
                if (use_atomics_) {
                  Kokkos::atomic_add(&(diag_view(globalrow,0)), val);
                }
                else {
                  diag_view(globalrow,0) += val;
                }
                
              }
            }
        });
         */
      }
      else {
        auto localmass = combine_terms ? this->getParamRiesz(block, grp, l2_weight, seminorm_weight)
                                       : this->getParamMass(block, grp);
      
        if (data_avail) {
        
          // Build the diagonal of the mass matrix
          // Mostly for Jacobi preconditioning
        
          parallel_for("assembly insert Jac",
                       RangePolicy<LA_exec>(0,LIDs.extent(0)),
                       MRHYDE_LAMBDA (const int elem ) {
          
            int row = 0;
            LO rowIndex = 0;
          
            for (size_type n=0; n<numDOF.extent(0); ++n) {
              for (int j=0; j<numDOF(n); j++) {
                row = offsets(n,j);
                rowIndex = LIDs(elem,row);
              
                ScalarT val = 0.0;
                if (use_jacobi) {
                  val = localmass(elem,row,row);
                }
                else {
                  for (int k=0; k<numDOF(n); k++) {
                    int col = offsets(n,k);
                    val += abs(localmass(elem,row,col));
                  }
                }
              
                if (use_atomics_) {
                  Kokkos::atomic_add(&(diag_view(rowIndex,0)), val);
                }
                else {
                  diag_view(rowIndex,0) += val;
                }
                
              }
            }
          });
        
          // Build the mass matrix if requested
          if (compute_matrix) {
            parallel_for("assembly insert Jac",
                         RangePolicy<LA_exec>(0,LIDs.extent(0)),
                         MRHYDE_LAMBDA (const int elem ) {
              
              int row = 0;
              LO rowIndex = 0;
            
              int col = 0;
              LO cols[1028];
              ScalarT vals[1028];
              for (size_type n=0; n<numDOF.extent(0); ++n) {
                const size_type numVals = numDOF(n);
                for (int j=0; j<numDOF(n); j++) {
                  row = offsets(n,j);
                  rowIndex = LIDs(elem,row);
                  for (int k=0; k<numDOF(n); k++) {
                    col = offsets(n,k);
                    vals[k] = localmass(elem,row,col);
                    cols[k] = LIDs(elem,col);
                  }
                
                  localMatrix.sumIntoValues(rowIndex, cols, numVals, vals, false, use_atomics_);
                }
              }
            });
          }
        
        }
      
      else {
        auto localmass_ladev = create_mirror(LA_exec(),localmass.getView());
        deep_copy(localmass_ladev,localmass.getView());
        
        auto LIDs_ladev = create_mirror(LA_exec(),LIDs);
        deep_copy(LIDs_ladev,LIDs);
        
        // Build the diagonal of the mass matrix
        // Mostly for Jacobi preconditioning
        
        parallel_for("assembly insert Jac",
                     RangePolicy<LA_exec>(0,LIDs_ladev.extent(0)),
                     MRHYDE_LAMBDA (const int elem ) {
          
          int row = 0;
          LO rowIndex = 0;
          
          for (size_type n=0; n<numDOF_ladev.extent(0); ++n) {
            for (int j=0; j<numDOF_ladev(n); j++) {
              row = offsets_ladev(n,j);
              rowIndex = LIDs_ladev(elem,row);
              
              ScalarT val = 0.0;
              if (use_jacobi) {
                val = localmass_ladev(elem,row,row);
              }
              else {
                for (int k=0; k<numDOF_ladev(n); k++) {
                  int col = offsets_ladev(n,k);
                  val += localmass_ladev(elem,row,col);
                }
              }
              
              if (use_atomics_) {
                Kokkos::atomic_add(&(diag_view(rowIndex,0)), val);
              }
              else {
                diag_view(rowIndex,0) += val;
              }
              
            }
          }
        });
        
        // Build the mass matrix if requested
        if (compute_matrix) {
          parallel_for("assembly insert Jac",
                       RangePolicy<LA_exec>(0,LIDs_ladev.extent(0)),
                       MRHYDE_LAMBDA (const int elem ) {
            
            int row = 0;
            LO rowIndex = 0;
            
            int col = 0;
            LO cols[1028];
            ScalarT vals[1028];
            for (size_type n=0; n<numDOF_ladev.extent(0); ++n) {
              const size_type numVals = numDOF_ladev(n);
              for (int j=0; j<numDOF_ladev(n); j++) {
                row = offsets_ladev(n,j);
                rowIndex = LIDs_ladev(elem,row);
                for (int k=0; k<numDOF_ladev(n); k++) {
                  col = offsets_ladev(n,k);
                  vals[k] = localmass_ladev(elem,row,col);
                  cols[k] = LIDs_ladev(elem,col);
                }
                
                localMatrix.sumIntoValues(rowIndex, cols, numVals, vals, false, use_atomics_);
              }
            }
          });
        }
        
      }
      
      }
      
    }
  }
  
  if (compute_matrix) {
    mass->fillComplete();
  }
  
  debugger->print("**** Finished AssemblyManager::getParamMass ...");
  
}


// ========================================================================================
// ========================================================================================

template<class Node>
void AssemblyManager<Node>::applyMassMatrixFree(const size_t & set, const vector_RCP & x, vector_RCP & y) {
  
  typedef typename Node::execution_space LA_exec;
  bool use_atomics_ = false;
  if (LA_exec().concurrency() > 1) {
    use_atomics_ = true;
  }
  
  auto x_kv = x->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  auto x_slice = Kokkos::subview(x_kv, Kokkos::ALL(), 0);
  
  auto y_kv = y->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  auto y_slice = Kokkos::subview(y_kv, Kokkos::ALL(), 0);
  
  for (size_t block=0; block<groups.size(); ++block) {
    auto offsets = wkset[block]->offsets;
    auto numDOF = groupData[block]->num_dof;

    // Averaged loss: the element mass of variable lvar is scaled by 1 + lwts(elem)
    int lvar = -1;
    if ((int)set == averaged_loss_set) {
      lvar = averaged_loss_varnum[block];
    }
    
    for (size_t grp=0; grp<groups[block].size(); ++grp) {
      
      auto cLIDs = groups[block][grp]->LIDs[set];
      View_Sc1 lwts;
      if (lvar >= 0) {
        lwts = averaged_loss_wts[block][grp];
      }
      
      if (!groups[block][grp]->storeMass) {
        auto twts = groups[block][grp]->wts;
        vector<CompressedView<View_Sc4>> tbasis;
        if (groups[block][grp]->storeAll) { // unlikely case, but enabled
          tbasis = groups[block][grp]->basis;
        }
        else {
          vector<View_Sc4> tmpbasis;
          disc->getPhysicalVolumetricBasis(groupData[block], groups[block][grp]->localElemID, tmpbasis);
          for (size_t i=0; i<tmpbasis.size(); ++i) {
            tbasis.push_back(CompressedView<View_Sc4>(tmpbasis[i]));
          }
        }
        
        for (size_type var=0; var<numDOF.extent(0); var++) {
          int bindex = wkset[block]->usebasis[var];
          CompressedView<View_Sc4> cbasis = tbasis[bindex];
          
          string btype = wkset[block]->basis_types[bindex];
          auto off = subview(offsets,var,ALL());
          ScalarT mwt = physics->mass_wts[set][block][var];
          bool is_loss = ((int)var == lvar);
          
          if (btype.substr(0,5) == "HGRAD" || btype.substr(0,4) == "HVOL") {
            parallel_for("get mass",
                         RangePolicy<AssemblyExec>(0,twts.extent(0)),
                         MRHYDE_LAMBDA (const size_type e ) {
              for (size_type i=0; i<cbasis.extent(1); i++ ) {
                for (size_type j=0; j<cbasis.extent(1); j++ ) {
                  ScalarT massval = 0.0;
                  for (size_type k=0; k<cbasis.extent(2); k++ ) {
                    massval += cbasis(e,i,k,0)*cbasis(e,j,k,0)*twts(e,k)*mwt;
                  }
                  if (is_loss) {
                    massval *= 1.0 + lwts(e);
                  }
                  LO indi = cLIDs(e,off(i));
                  LO indj = cLIDs(e,off(j));
                  if (use_atomics_) {
                    Kokkos::atomic_add(&(y_slice(indi)), massval*x_slice(indj));
                  }
                  else {
                    y_slice(indi) += massval*x_slice(indj);
                  }
                }
              }
            });
          }
          else if (btype.substr(0,4) == "HDIV" || btype.substr(0,5) == "HCURL") {
            parallel_for("get mass",
                         RangePolicy<AssemblyExec>(0,twts.extent(0)),
                         MRHYDE_LAMBDA (const size_type e ) {
              for (size_type i=0; i<cbasis.extent(1); i++ ) {
                for (size_type j=0; j<cbasis.extent(1); j++ ) {
                  ScalarT massval = 0.0;
                  for (size_type k=0; k<cbasis.extent(2); k++ ) {
                    for (size_type dim=0; dim<cbasis.extent(3); dim++ ) {
                      massval += cbasis(e,i,k,dim)*cbasis(e,j,k,dim)*twts(e,k)*mwt;
                    }
                  }
                  if (is_loss) {
                    massval *= 1.0 + lwts(e);
                  }
                  LO indi = cLIDs(e,off(i));
                  LO indj = cLIDs(e,off(j));
                  if (use_atomics_) {
                    Kokkos::atomic_add(&(y_slice(indi)), massval*x_slice(indj));
                  }
                  else {
                    y_slice(indi) += massval*x_slice(indj);
                  }
                }
              }
            });
          }
        }
      }
      else {
        
        if (groupData[block]->use_mass_database) {
          
          bool use_sparse = settings->sublist("Solver").get<bool>("sparse mass format",false);
          if (use_sparse) {
            auto curr_mass = groupData[block]->sparse_database_mass[set];
            auto values = curr_mass->getValues();
            auto nnz = curr_mass->getNNZPerRow();
            auto index = groups[block][grp]->basis_index;

            if (!curr_mass->getStatus()) {
              curr_mass->setLocalColumns(offsets, numDOF);
            }
            
            auto local_columns = curr_mass->getLocalColumns();
            
            parallel_for("get mass",
                         RangePolicy<AssemblyExec>(0,index.extent(0)),
                         MRHYDE_LAMBDA (const size_type elem ) {
              LO eindex = index(elem);
           
              // New code that uses sparse data structures
              for (size_type var=0; var<numDOF.extent(0); var++) {
                ScalarT fac = ((int)var == lvar) ? 1.0 + lwts(elem) : 1.0;
                for (int i=0; i<numDOF(var); i++ ) {
                  LO localrow = offsets(var,i);
                  LO globalrow = cLIDs(elem,localrow);
                  for (size_type k=0; k<nnz(eindex,localrow); k++ ) {
                    LO localcol = offsets(var,local_columns(eindex,localrow,k));
                    LO globalcol = cLIDs(elem,localcol);
                    ScalarT matrixval = fac*values(eindex,localrow,k);
                    if (use_atomics_) {
                      Kokkos::atomic_add(&(y_slice(globalrow)), matrixval*x_slice(globalcol));
                    }
                    else {
                      y_slice(globalrow) += matrixval*x_slice(globalcol);
                    }
                  }
                  
                }
              }
            });
          }
          else {

            auto index = groups[block][grp]->basis_index;

            auto curr_mass = groupData[block]->database_mass[set];

            parallel_for("get mass",
                         RangePolicy<AssemblyExec>(0,index.extent(0)),
                         MRHYDE_LAMBDA (const size_type elem ) {
              LO eindex = index(elem);
              // Old code that assumed dense data structures
              for (size_type var=0; var<numDOF.extent(0); var++) {
                ScalarT fac = ((int)var == lvar) ? 1.0 + lwts(elem) : 1.0;
                for (int i=0; i<numDOF(var); i++ ) {
                  LO localrow = offsets(var,i);
                  LO globalrow = cLIDs(elem,localrow);
                  for (int j=0; j<numDOF(var); j++ ) {
                    LO localcol = offsets(var,j);
                    LO globalcol = cLIDs(elem,localcol);
                    ScalarT matrixval = fac*curr_mass(eindex,localrow,localcol);
                    if (use_atomics_) {
                      Kokkos::atomic_add(&(y_slice(globalrow)), matrixval*x_slice(globalcol));
                    }
                    else {
                      y_slice(globalrow) += matrixval*x_slice(globalcol);
                    }
                  }
                }
              }
            });
          }
          
        }
        else {
          auto curr_mass = groups[block][grp]->local_mass[set];
          parallel_for("get mass",
                       RangePolicy<AssemblyExec>(0,curr_mass.extent(0)),
                       MRHYDE_LAMBDA (const size_type elem ) {
            for (size_type var=0; var<numDOF.extent(0); var++) {
              ScalarT fac = ((int)var == lvar) ? 1.0 + lwts(elem) : 1.0;
              for (int i=0; i<numDOF(var); i++ ) {
                for (int j=0; j<numDOF(var); j++ ) {
                  LO indi = cLIDs(elem,offsets(var,i));
                  LO indj = cLIDs(elem,offsets(var,j));
                  ScalarT matrixval = fac*curr_mass(elem,offsets(var,i),offsets(var,j));
                  if (use_atomics_) {
                    Kokkos::atomic_add(&(y_slice(indi)), matrixval*x_slice(indj));
                  }
                  else {
                    y_slice(indi) += matrixval*x_slice(indj);
                  }
                }
              }
            }
          });
        }
      }
    }
  }
  
}


// ========================================================================================
// ========================================================================================

template<class Node>
bool AssemblyManager<Node>::getElementMassEigs(const size_t & set, vector<ScalarT> & elo, vector<ScalarT> & ehi) {
  Teuchos::TimeMonitor localtimer(*mass_eigs_timer);
  bool shared = false;
  Teuchos::LAPACK<int,ScalarT> lapack;
  auto extremes = [&lapack](vector<ScalarT> & A, const int n, ScalarT & lo, ScalarT & hi) {
    lo = -1.0;
    hi = 0.0;
    vector<ScalarT> s(n), w(n), work(3*n);
    for (int i=0; i<n; ++i) {
      if (!(A[i*n+i] > 0.0)) {
        return;
      }
      s[i] = 1.0/std::sqrt(A[i*n+i]);
    }
    for (int i=0; i<n; ++i) {
      for (int j=0; j<n; ++j) {
        A[i*n+j] *= s[i]*s[j];
      }
    }
    int info = 0;
    lapack.SYEV('N', 'U', n, A.data(), n, w.data(), work.data(), (int)work.size(), &info);
    bool finite = (info == 0);
    for (int i=0; i<n; ++i) {
      finite = finite && std::isfinite(w[i]);
    }
    if (finite) {
      hi = w[n-1];
      lo = w[0] > n*std::numeric_limits<ScalarT>::epsilon()*w[n-1] ? w[0] : -1.0;
    }
  };
  for (size_t block=0; block<groups.size(); ++block) {
    if (groups[block].size() == 0) {
      continue;
    }
    if (groupData[block]->use_mass_database && groupData[block]->use_sparse_mass) {
      // The full padded arrays (padding holds value 0): the host copy of the row counts is not reliable
      auto vals = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), groupData[block]->sparse_database_mass[set]->getValues());
      auto cols = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), groupData[block]->sparse_database_mass[set]->getColumns());
      const int n = vals.extent(1);
      if (n == 0) {
        continue;
      }
      vector<ScalarT> mlo(vals.extent(0)), mhi(vals.extent(0)), A(n*n);
      for (size_t m=0; m<vals.extent(0); ++m) {
        std::fill(A.begin(), A.end(), 0.0);
        for (int i=0; i<n; ++i) {
          for (size_t k=0; k<vals.extent(2); ++k) {
            A[i*n+cols(m,i,k)] += vals(m,i,k);
          }
        }
        extremes(A, n, mlo[m], mhi[m]);
      }
      vector<LO> row(n);
      for (size_t grp=0; grp<groups[block].size(); ++grp) {
        // The sparse diagonal of getWeightedMass assumes distinct global DOFs on each element
        auto LIDs = groups[block][grp]->LIDs_host[set];
        auto index = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), groups[block][grp]->basis_index);
        for (size_t e=0; e<groups[block][grp]->numElem; ++e) {
          for (int i=0; i<n; ++i) {
            row[i] = LIDs(e,i);
          }
          std::sort(row.begin(), row.end());
          shared = shared || std::adjacent_find(row.begin(), row.end()) != row.end();
          elo.push_back(mlo[index(e)]);
          ehi.push_back(mhi[index(e)]);
        }
      }
    }
    else {
      // Sign flips of the oriented basis are a similarity, so database entries give the element eigenvalues
      const ScalarT * entries = nullptr;
      vector<ScalarT> mlo, mhi, A;
      for (size_t grp=0; grp<groups[block].size(); ++grp) {
        const CompressedView<View_Sc3> & cmass = groups[block][grp]->local_mass[set];
        const int n = cmass.getView().extent(1);
        if (n == 0) {
          continue;
        }
        if (cmass.getView().data() != entries) {
          auto mass = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cmass.getView());
          mlo.assign(mass.extent(0), 0.0);
          mhi.assign(mass.extent(0), 0.0);
          A.resize(n*n);
          for (size_t m=0; m<mass.extent(0); ++m) {
            for (int i=0; i<n; ++i) {
              for (int j=0; j<n; ++j) {
                A[i*n+j] = mass(m,i,j);
              }
            }
            extremes(A, n, mlo[m], mhi[m]);
          }
          entries = cmass.getView().data();
        }
        vector<LO> entry(groups[block][grp]->numElem);
        if (cmass.getHaveKey()) {
          auto key = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cmass.getKey());
          for (size_t e=0; e<entry.size(); ++e) {
            entry[e] = key(e);
          }
        }
        else {
          for (size_t e=0; e<entry.size(); ++e) {
            entry[e] = e;
          }
        }
        for (size_t e=0; e<entry.size(); ++e) {
          elo.push_back(mlo[entry[e]]);
          ehi.push_back(mhi[entry[e]]);
        }
      }
    }
  }
  return shared;
}

// ========================================================================================
// ========================================================================================

template<class Node>
void AssemblyManager<Node>::getWeightVector(const size_t & set, vector_RCP & wts) {
  
  Teuchos::TimeMonitor localtimer(*set_init_timer);
  
  typedef typename Node::execution_space LA_exec;
  
  debugger->print("**** Starting AssemblyManager::getWeightVector ...");
  
  auto wts_view = wts->template getLocalView<LA_device>(Tpetra::Access::ReadWrite);
  
  vector<vector<ScalarT> > normwts = physics->norm_wts[set];
  
  for (size_t block=0; block<groups.size(); ++block) {
    
    auto offsets = wkset[block]->offsets;
    auto numDOF = groupData[block]->num_dof;
    
    for (size_t grp=0; grp<groups[block].size(); ++grp) {
      
      for (size_type n=0; n<numDOF.extent(0); ++n) {
        
        ScalarT val = normwts[block][n];
        auto LIDs = groups[block][grp]->LIDs[set];
        parallel_for("assembly insert Jac",
                     RangePolicy<LA_exec>(0,LIDs.extent(0)),
                     MRHYDE_LAMBDA (const int elem ) {
          
          int row = 0;
          LO rowIndex = 0;
          
          for (int j=0; j<numDOF(n); j++) {
            row = offsets(n,j);
            rowIndex = LIDs(elem,row);
            wts_view(rowIndex,0) = val;
          }
          
        });
      }
      
    }
  }
  
  debugger->print("**** Finished AssemblyManager::getWeightVector ...");
  
}

///////////////////////////////////////////////////////////////////////////////////////
// Get the mass matrix
///////////////////////////////////////////////////////////////////////////////////////

template<class Node>
View_Sc3 AssemblyManager<Node>::getMassBoundary(const int & block, const size_t & grp, const size_t & set) {
  
  View_Sc3 mass("local mass", boundary_groups[block][grp]->numElem,
                boundary_groups[block][grp]->LIDs[set].extent(1),
                boundary_groups[block][grp]->LIDs[set].extent(1));
  
  Kokkos::View<string**,HostDevice> bcs = wkset[block]->var_bcs;
  auto offsets = wkset[block]->offsets;
  auto numDOF = groupData[block]->num_dof;
  auto cwts = boundary_groups[block][grp]->wts;
  
  for (size_type n=0; n<numDOF.extent(0); n++) {
    if (bcs(n,boundary_groups[block][grp]->sidenum) == "Dirichlet") { // is this a strong DBC for this variable
      int bind = wkset[block]->usebasis[n];
      auto cbasis = boundary_groups[block][grp]->basis[bind];
      auto off = Kokkos::subview(offsets,n,Kokkos::ALL());
      std::string btype = groupData[block]->basis_types[bind];
      
      if (btype == "HGRAD" || btype == "HVOL" || btype == "HFACE"){
        parallel_for("bgroup compute mass",
                     RangePolicy<AssemblyExec>(0,mass.extent(0)),
                     MRHYDE_LAMBDA (const int e ) {
          for( size_type i=0; i<cbasis.extent(1); i++ ) {
            for( size_type j=0; j<cbasis.extent(1); j++ ) {
              for( size_type k=0; k<cbasis.extent(2); k++ ) {
                mass(e,off(i),off(j)) += cbasis(e,i,k,0)*cbasis(e,j,k,0)*cwts(e,k);
              }
            }
          }
        });
      }
      else if (btype == "HDIV") {
        auto cnormals = boundary_groups[block][grp]->normals;
        View_Sc2 nx, ny, nz;
        nx = cnormals[0];
        if (cnormals.size()>1) {
          ny = cnormals[1];
        }
        if (cnormals.size()>2) {
          nz = cnormals[2];
        }
        parallel_for("bgroup compute mass HDIV",
                     RangePolicy<AssemblyExec>(0,mass.extent(0)),
                     MRHYDE_LAMBDA (const int e ) {
          for( size_type i=0; i<cbasis.extent(1); i++ ) {
            for( size_type j=0; j<cbasis.extent(1); j++ ) {
              for( size_type k=0; k<cbasis.extent(2); k++ ) {
                mass(e,off(i),off(j)) += cbasis(e,i,k,0)*nx(e,k)*cbasis(e,j,k,0)*nx(e,k)*cwts(e,k);
                if (cbasis.extent(3)>1) {
                  mass(e,off(i),off(j)) += cbasis(e,i,k,1)*ny(e,k)*cbasis(e,j,k,1)*ny(e,k)*cwts(e,k);
                }
                if (cbasis.extent(3)>2) {
                  mass(e,off(i),off(j)) += cbasis(e,i,k,2)*nz(e,k)*cbasis(e,j,k,2)*nz(e,k)*cwts(e,k);
                }
              }
            }
          }
        });
      }
      else if (btype == "HCURL"){
        // Tangential mass matrix for HCURL basis functions psi.
        // M_ij = \int_\Gamma [psi_i \cdot psi_j - (psi_i \cdot n)(psi_j \cdot n)] dS
        // This properly accounts for the tangential component only,
        // important for curved elements where psi \cdot n may not be exactly zero.
        auto cnormals = boundary_groups[block][grp]->normals;
        View_Sc2 nx, ny, nz;
        nx = cnormals[0];
        if (cnormals.size()>1) {
          ny = cnormals[1];
        }
        if (cnormals.size()>2) {
          nz = cnormals[2];
        }
        
        parallel_for("bgroup compute mass HCURL tangential",
                     RangePolicy<AssemblyExec>(0,mass.extent(0)),
                     MRHYDE_LAMBDA (const int e ) {
          for( size_type i=0; i<cbasis.extent(1); i++ ) {
            for( size_type j=0; j<cbasis.extent(1); j++ ) {
              for( size_type k=0; k<cbasis.extent(2); k++ ) {
                // Compute psi_i \cdot n
                ScalarT psi_i_n = cbasis(e,i,k,0)*nx(e,k);
                if (cbasis.extent(3)>1) psi_i_n += cbasis(e,i,k,1)*ny(e,k);
                if (cbasis.extent(3)>2) psi_i_n += cbasis(e,i,k,2)*nz(e,k);
                
                // Compute psi_j \cdot n
                ScalarT psi_j_n = cbasis(e,j,k,0)*nx(e,k);
                if (cbasis.extent(3)>1) psi_j_n += cbasis(e,j,k,1)*ny(e,k);
                if (cbasis.extent(3)>2) psi_j_n += cbasis(e,j,k,2)*nz(e,k);
                
                // Compute psi_i \cdot psi_j
                ScalarT psi_dot = cbasis(e,i,k,0)*cbasis(e,j,k,0);
                if (cbasis.extent(3)>1) psi_dot += cbasis(e,i,k,1)*cbasis(e,j,k,1);
                if (cbasis.extent(3)>2) psi_dot += cbasis(e,i,k,2)*cbasis(e,j,k,2);
                
                // Tangential mass: psi_i \cdot psi_j - (psi_i \cdot n)(psi_j \cdot n)
                mass(e,off(i),off(j)) += (psi_dot - psi_i_n*psi_j_n) * cwts(e,k);
              }
            }
          }
        });
      }
    }
  }
  return mass;
}

///////////////////////////////////////////////////////////////////////////////////////
// Get the mass matrix
///////////////////////////////////////////////////////////////////////////////////////

template<class Node>
CompressedView<View_Sc3> AssemblyManager<Node>::getMass(const int & block, const size_t & grp) {
  
  size_t set = wkset[block]->current_set;
  View_Sc3 mass_view("local mass", groups[block][grp]->numElem,
                     groups[block][grp]->LIDs[set].extent(1),
                     groups[block][grp]->LIDs[set].extent(1));
  CompressedView<View_Sc3> mass(mass_view);
  auto offsets = wkset[block]->offsets;
  auto numDOF = groupData[block]->num_dof;
  auto cwts = groups[block][grp]->wts;
  
  vector<CompressedView<View_Sc4>> tbasis;
  if (groups[block][grp]->storeAll) {
    tbasis = groups[block][grp]->basis;
  }
  else { // goes through this more than once, but really shouldn't be used much anyways
    vector<View_Sc4> tmpbasis,tmpbasis_grad, tmpbasis_curl, tmpbasis_nodes;
    vector<View_Sc3> tmpbasis_div;
    disc->getPhysicalVolumetricBasis(groupData[block], groups[block][grp]->localElemID,
                                    tmpbasis, tmpbasis_grad, tmpbasis_curl,
                                    tmpbasis_div, tmpbasis_nodes);
    for (size_t i=0; i<tmpbasis.size(); ++i) {
      tbasis.push_back(CompressedView<View_Sc4>(tmpbasis[i]));
    }
  }
  
  for (size_type n=0; n<numDOF.extent(0); n++) {
    auto cbasis = tbasis[wkset[block]->usebasis[n]];
    string btype = wkset[block]->basis_types[wkset[block]->usebasis[n]];
    auto off = subview(offsets,n,ALL());
    if (btype.substr(0,5) == "HGRAD" || btype.substr(0,4) == "HVOL") {
      parallel_for("Group get mass",
                   RangePolicy<AssemblyExec>(0,mass.extent(0)),
                   MRHYDE_LAMBDA (const size_type e ) {
        for(size_type i=0; i<cbasis.extent(1); i++ ) {
          for(size_type j=0; j<cbasis.extent(1); j++ ) {
            for(size_type k=0; k<cbasis.extent(2); k++ ) {
              mass(e,off(i),off(j)) += cbasis(e,i,k,0)*cbasis(e,j,k,0)*cwts(e,k);
            }
          }
        }
      });
    }
    else if (btype.substr(0,4) == "HDIV" || btype.substr(0,5) == "HCURL") {
      parallel_for("Group get mass",
                   RangePolicy<AssemblyExec>(0,mass.extent(0)),
                   MRHYDE_LAMBDA (const size_type e ) {
        for (size_type i=0; i<cbasis.extent(1); i++ ) {
          for (size_type j=0; j<cbasis.extent(1); j++ ) {
            for (size_type k=0; k<cbasis.extent(2); k++ ) {
              for (size_type dim=0; dim<cbasis.extent(3); dim++ ) {
                mass(e,off(i),off(j)) += cbasis(e,i,k,dim)*cbasis(e,j,k,dim)*cwts(e,k);
              }
            }
          }
        }
      });
    }
  }
  return mass;
}

///////////////////////////////////////////////////////////////////////////////////////
// Get a local weighted mass matrix
// Not currently using weights
///////////////////////////////////////////////////////////////////////////////////////

template<class Node>
CompressedView<View_Sc3> AssemblyManager<Node>::getParamMass(const int & block, const size_t & grp) {
  
  auto numDOF = groupData[block]->num_param_dof;
  
  View_Sc3 mass_view("local mass", groups[block][grp]->numElem,
                     groups[block][grp]->paramLIDs.extent(1),
                     groups[block][grp]->paramLIDs.extent(1));
  CompressedView<View_Sc3> mass;

  //if (groupData[block]->use_mass_database) {
  //  mass = CompressedView<View_Sc3>(groupData[block]->database_mass[set], groups[block][grp]->basis_index);
  //}
  //else {
    auto cwts = groups[block][grp]->wts;
    auto offsets = wkset[block]->paramoffsets;
    vector<CompressedView<View_Sc4>> tbasis;
    mass = CompressedView<View_Sc3>(mass_view);

    if (groups[block][grp]->storeAll || groupData[block]->use_basis_database) {
      tbasis = groups[block][grp]->basis;
    }
    else {
      vector<View_Sc4> tmpbasis;
      disc->getPhysicalVolumetricBasis(groupData[block], groups[block][grp]->localElemID, tmpbasis);
      for (size_t i=0; i<tmpbasis.size(); ++i) {
        tbasis.push_back(CompressedView<View_Sc4>(tmpbasis[i]));
      }
    }

    for (size_type n=0; n<numDOF.extent(0); n++) {
      auto cbasis = tbasis[wkset[block]->paramusebasis[n]];
    
      string btype = wkset[block]->basis_types[wkset[block]->paramusebasis[n]];
      auto off = subview(offsets,n,ALL());
      ScalarT mwt = 1.0; //masswts[n];
    
      if (btype.substr(0,5) == "HGRAD" || btype.substr(0,4) == "HVOL") {
        parallel_for("Group get mass",
                     RangePolicy<AssemblyExec>(0,mass.extent(0)),
                     MRHYDE_LAMBDA (const size_type e ) {
          for (size_type i=0; i<cbasis.extent(1); i++ ) {
            for (size_type j=0; j<cbasis.extent(1); j++ ) {
              for (size_type k=0; k<cbasis.extent(2); k++ ) {
                mass(e,off(i),off(j)) += cbasis(e,i,k,0)*cbasis(e,j,k,0)*cwts(e,k)*mwt;
              }
            }
          }
        });
      }
      else if (btype.substr(0,4) == "HDIV" || btype.substr(0,5) == "HCURL") {
        parallel_for("Group get mass",
                     RangePolicy<AssemblyExec>(0,mass.extent(0)),
                     MRHYDE_LAMBDA (const size_type e ) {
          for (size_type i=0; i<cbasis.extent(1); i++ ) {
            for (size_type j=0; j<cbasis.extent(1); j++ ) {
              for (size_type k=0; k<cbasis.extent(2); k++ ) {
                for (size_type dim=0; dim<cbasis.extent(3); dim++ ) {
                  mass(e,off(i),off(j)) += cbasis(e,i,k,dim)*cbasis(e,j,k,dim)*cwts(e,k)*mwt;
                }
              }
            }
          }
        });
      }
    }
  
  //}
  
  if (groups[block][grp]->storeMass) {
    // This assumes they are computed in order
    groups[block][grp]->local_param_mass = mass;
  }

  return mass;
}

///////////////////////////////////////////////////////////////////////////////////////
// Get a local Riesz matrix on the parameter space: l2_weight*(phi_i,phi_j) plus
// seminorm_weight times the control basis's natural seminorm (curl, grad or div).
///////////////////////////////////////////////////////////////////////////////////////

template<class Node>
CompressedView<View_Sc3> AssemblyManager<Node>::getParamRiesz(const int & block, const size_t & grp,
                                                              const ScalarT & l2_weight,
                                                              const ScalarT & seminorm_weight) {

  auto numDOF = groupData[block]->num_param_dof;

  View_Sc3 riesz_view("local param riesz", groups[block][grp]->numElem,
                      groups[block][grp]->paramLIDs.extent(1),
                      groups[block][grp]->paramLIDs.extent(1));
  CompressedView<View_Sc3> riesz(riesz_view);

  auto cwts = groups[block][grp]->wts;
  auto offsets = wkset[block]->paramoffsets;

  const bool need_semi = (seminorm_weight != 0.0);
  vector<CompressedView<View_Sc4>> tbasis, tbasis_grad, tbasis_curl;
  vector<CompressedView<View_Sc3>> tbasis_div;
  if (groups[block][grp]->storeAll || groupData[block]->use_basis_database) {
    tbasis = groups[block][grp]->basis;
    if (need_semi) {
      tbasis_grad = groups[block][grp]->basis_grad;
      tbasis_curl = groups[block][grp]->basis_curl;
      tbasis_div = groups[block][grp]->basis_div;
    }
  }
  else {
    vector<View_Sc4> tmpbasis, tmpbasis_grad, tmpbasis_curl, tmpbasis_nodes;
    vector<View_Sc3> tmpbasis_div;
    disc->getPhysicalVolumetricBasis(groupData[block], groups[block][grp]->localElemID,
                                     tmpbasis, tmpbasis_grad, tmpbasis_curl,
                                     tmpbasis_div, tmpbasis_nodes);
    for (size_t i=0; i<tmpbasis.size(); ++i) {
      tbasis.push_back(CompressedView<View_Sc4>(tmpbasis[i]));
      if (need_semi) {
        tbasis_grad.push_back(CompressedView<View_Sc4>(tmpbasis_grad[i]));
        tbasis_curl.push_back(CompressedView<View_Sc4>(tmpbasis_curl[i]));
        tbasis_div.push_back(CompressedView<View_Sc3>(tmpbasis_div[i]));
      }
    }
  }

  for (size_type n=0; n<numDOF.extent(0); n++) {

    string btype = wkset[block]->basis_types[wkset[block]->paramusebasis[n]];
    auto off = subview(offsets,n,ALL());
    ScalarT l2wt = l2_weight;

    auto cbasis = tbasis[wkset[block]->paramusebasis[n]];
    if (btype.substr(0,5) == "HGRAD" || btype.substr(0,4) == "HVOL") {
      parallel_for("Group get param riesz l2",
                   RangePolicy<AssemblyExec>(0,riesz.extent(0)),
                   MRHYDE_LAMBDA (const size_type e ) {
        for (size_type i=0; i<cbasis.extent(1); i++ ) {
          for (size_type j=0; j<cbasis.extent(1); j++ ) {
            for (size_type k=0; k<cbasis.extent(2); k++ ) {
              riesz(e,off(i),off(j)) += l2wt*cbasis(e,i,k,0)*cbasis(e,j,k,0)*cwts(e,k);
            }
          }
        }
      });
    }
    else if (btype.substr(0,4) == "HDIV" || btype.substr(0,5) == "HCURL") {
      parallel_for("Group get param riesz l2",
                   RangePolicy<AssemblyExec>(0,riesz.extent(0)),
                   MRHYDE_LAMBDA (const size_type e ) {
        for (size_type i=0; i<cbasis.extent(1); i++ ) {
          for (size_type j=0; j<cbasis.extent(1); j++ ) {
            for (size_type k=0; k<cbasis.extent(2); k++ ) {
              for (size_type dim=0; dim<cbasis.extent(3); dim++ ) {
                riesz(e,off(i),off(j)) += l2wt*cbasis(e,i,k,dim)*cbasis(e,j,k,dim)*cwts(e,k);
              }
            }
          }
        }
      });
    }

    // Sobolev seminorm: curl/grad share the View_Sc4 kernel, div is View_Sc3.
    const std::string semi_op = seminormOpForBasis(btype);
    if (seminorm_weight != 0.0 && (semi_op == "curl" || semi_op == "grad")) {
      auto cder = (semi_op == "curl") ? tbasis_curl[wkset[block]->paramusebasis[n]]
                                      : tbasis_grad[wkset[block]->paramusebasis[n]];
      ScalarT semiwt = seminorm_weight;
      parallel_for("Group get param riesz seminorm",
                   RangePolicy<AssemblyExec>(0,riesz.extent(0)),
                   MRHYDE_LAMBDA (const size_type e ) {
        for (size_type i=0; i<cder.extent(1); i++ ) {
          for (size_type j=0; j<cder.extent(1); j++ ) {
            for (size_type k=0; k<cder.extent(2); k++ ) {
              for (size_type dim=0; dim<cder.extent(3); dim++ ) {
                riesz(e,off(i),off(j)) += semiwt*cder(e,i,k,dim)*cder(e,j,k,dim)*cwts(e,k);
              }
            }
          }
        }
      });
    }
    else if (seminorm_weight != 0.0 && semi_op == "div") {
      auto cdiv = tbasis_div[wkset[block]->paramusebasis[n]];
      ScalarT semiwt = seminorm_weight;
      parallel_for("Group get param riesz div",
                   RangePolicy<AssemblyExec>(0,riesz.extent(0)),
                   MRHYDE_LAMBDA (const size_type e ) {
        for (size_type i=0; i<cdiv.extent(1); i++ ) {
          for (size_type j=0; j<cdiv.extent(1); j++ ) {
            for (size_type k=0; k<cdiv.extent(2); k++ ) {
              riesz(e,off(i),off(j)) += semiwt*cdiv(e,i,k)*cdiv(e,j,k)*cwts(e,k);
            }
          }
        }
      });
    }

  }

  return riesz;
}

///////////////////////////////////////////////////////////////////////////////////////
// Get a weighted mass matrix
///////////////////////////////////////////////////////////////////////////////////////

template<class Node>
CompressedView<View_Sc3> AssemblyManager<Node>::getWeightedMass(const int & block, const size_t & grp, vector<ScalarT> & masswts,
                                                                 const bool store) {
  
  size_t set = wkset[block]->current_set;
  auto numDOF = groupData[block]->num_dof;
  
  View_Sc3 mass_view("local mass", groups[block][grp]->numElem,
                     groups[block][grp]->LIDs[set].extent(1),
                     groups[block][grp]->LIDs[set].extent(1));
  CompressedView<View_Sc3> mass;

  if (groupData[block]->use_mass_database) {
    mass = CompressedView<View_Sc3>(groupData[block]->database_mass[set], groups[block][grp]->basis_index);
  }
  else {
    auto cwts = groups[block][grp]->wts;
    auto offsets = wkset[block]->offsets;
    vector<CompressedView<View_Sc4>> tbasis;
    mass = CompressedView<View_Sc3>(mass_view);

    if (groups[block][grp]->storeAll || groupData[block]->use_basis_database) {
      tbasis = groups[block][grp]->basis;
    }
    else {
      vector<View_Sc4> tmpbasis;
      disc->getPhysicalVolumetricBasis(groupData[block], groups[block][grp]->localElemID, tmpbasis);
      for (size_t i=0; i<tmpbasis.size(); ++i) {
        tbasis.push_back(CompressedView<View_Sc4>(tmpbasis[i]));
      }
    }

    for (size_type n=0; n<numDOF.extent(0); n++) {
      auto cbasis = tbasis[wkset[block]->usebasis[n]];
    
      string btype = wkset[block]->basis_types[wkset[block]->usebasis[n]];
      auto off = subview(offsets,n,ALL());
      ScalarT mwt = masswts[n];
    
      if (btype.substr(0,5) == "HGRAD" || btype.substr(0,4) == "HVOL") {
        parallel_for("Group get mass",
                     RangePolicy<AssemblyExec>(0,mass.extent(0)),
                     MRHYDE_LAMBDA (const size_type e ) {
          for (size_type i=0; i<cbasis.extent(1); i++ ) {
            for (size_type j=0; j<cbasis.extent(1); j++ ) {
              for (size_type k=0; k<cbasis.extent(2); k++ ) {
                mass(e,off(i),off(j)) += cbasis(e,i,k,0)*cbasis(e,j,k,0)*cwts(e,k)*mwt;
              }
            }
          }
        });
      }
      else if (btype.substr(0,4) == "HDIV" || btype.substr(0,5) == "HCURL") {
        parallel_for("Group get mass",
                     RangePolicy<AssemblyExec>(0,mass.extent(0)),
                     MRHYDE_LAMBDA (const size_type e ) {
          for (size_type i=0; i<cbasis.extent(1); i++ ) {
            for (size_type j=0; j<cbasis.extent(1); j++ ) {
              for (size_type k=0; k<cbasis.extent(2); k++ ) {
                for (size_type dim=0; dim<cbasis.extent(3); dim++ ) {
                  mass(e,off(i),off(j)) += cbasis(e,i,k,dim)*cbasis(e,j,k,dim)*cwts(e,k)*mwt;
                }
              }
            }
          }
        });
      }
    }
  
  }
  
  if (store && groups[block][grp]->storeMass && groups[block][grp]->local_mass.size() <= set) {
    // This assumes they are computed in order (the explicit mass of a set can be rebuilt,
    // e.g. for the averaged loss, which must not append it again)
    groups[block][grp]->local_mass.push_back(mass);
  }

  return mass;
}


///////////////////////////////////////////////////////////////////////////////////////
// Get the mass matrix
///////////////////////////////////////////////////////////////////////////////////////

template<class Node>
CompressedView<View_Sc3> AssemblyManager<Node>::getMassFace(const int & block, const size_t & grp) {
  
  size_t set = wkset[block]->current_set;
  
  View_Sc3 mass_view("local mass", groups[block][grp]->numElem,
                     groups[block][grp]->LIDs[set].extent(1),
                     groups[block][grp]->LIDs[set].extent(1));
  CompressedView<View_Sc3> mass(mass_view);

  auto offsets = wkset[block]->offsets;
  auto numDOF = groupData[block]->num_dof;

  // loop over faces of the reference element
  for (size_t face=0; face<groupData[block]->num_sides; face++) {

    this->updateWorksetFace<ScalarT>(block, grp, face);
    auto cwts = wkset[block]->wts_side; // face weights get put into wts_side after update
    for (size_type n=0; n<numDOF.extent(0); n++) {
      
      auto cbasis = wkset[block]->basis_side[wkset[block]->usebasis[n]]; // face basis put here after update
      string btype = wkset[block]->basis_types[wkset[block]->usebasis[n]]; // TODO does this work in general?
      auto off = subview(offsets,n,ALL());

      if (btype.substr(0,5) == "HFACE") {
        // loop over mesh elements
        parallel_for("Group get mass",
                     RangePolicy<AssemblyExec>(0,mass.extent(0)),
                     MRHYDE_LAMBDA (const size_type e ) {
          for(size_type i=0; i<cbasis.extent(1); i++ ) {
            for(size_type j=0; j<cbasis.extent(1); j++ ) {
              for(size_type k=0; k<cbasis.extent(2); k++ ) {
                mass(e,off(i),off(j)) += cbasis(e,i,k,0)*cbasis(e,j,k,0)*cwts(e,k);
              }
            }
          }
        });
      }
      else {
        // TODO ERROR
        cout << "Group::getMassFace() called with non-HFACE basis type!" << endl;
      }
    }
  }
  return mass;
}

