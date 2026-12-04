/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for 
 large-scale multiphysics and multiscale systems.
 
 Questions? Contact Tim Wildey (tmwilde@sandia.gov) 
************************************************************************/

//////////////////////////////////////////////////////////////////////////////////////
// Print out the function information (mostly for debugging)
//////////////////////////////////////////////////////////////////////////////////////

template<class EvalT>
void FunctionManager<EvalT>::printFunctions() {
  
  cout << endl;
  cout << "===========================================================" << endl;
  cout << "Printing functions on block: " << blockname_ << endl;
  cout << "-----------------------------------------------------------" << endl;
  
  for (size_t k=0; k<forests_.size(); k++) {
    
    cout << "Forest Name:" << forests_[k].location_ << endl;
    cout << "Number of Trees: " << forests_[k].trees_.size() << endl;
    for (size_t t=0; t<forests_[k].trees_.size(); t++) {
      cout << "    Tree: " << forests_[k].trees_[t].name_ << endl;
      cout << "    Number of branches: " << forests_[k].trees_[t].branches_.size() << endl;
      for (size_t b=0; b<forests_[k].trees_[t].branches_.size(); b++) {
        cout << "        " << forests_[k].trees_[t].branches_[b].expression_ << endl;
      }
    }
    
    cout << "-----------------------------------------------------------" << endl;
    
  }
  
}

//////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////

template<class EvalT>
bool FunctionManager<EvalT>::hasFunction(const std::string & fname, const std::string & location) {
  
  // Find the forest corresponding to the location
  for (size_t k=0; k<forests_.size(); k++) {
    if (forests_[k].location_ == location) {
      // Search for the function name in this forest's trees
      for (size_t t=0; t<forests_[k].trees_.size(); t++) {
        if (forests_[k].trees_[t].name_ == fname) {
          return true;
        }
      }
    }
  }
  return false;
}

//////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////

template<class EvalT>
bool FunctionManager<EvalT>::readsAny(const std::string & fname, const std::string & location,
                                     const std::vector<std::string> & names) {
  for (size_t k=0; k<forests_.size(); k++) {
    if (forests_[k].location_ == location) {
      for (size_t t=0; t<forests_[k].trees_.size(); t++) {
        if (forests_[k].trees_[t].name_ == fname) {
          if (!forests_[k].trees_[t].branches_[0].is_decomposed_) {
            this->decomposeFunctions();
          }
          return this->readsAny(k, t, names, 0);
        }
      }
    }
  }
  return true;
}

//////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////

template<class EvalT>
bool FunctionManager<EvalT>::readsAny(const size_t & findex, const size_t & tindex,
                                     const std::vector<std::string> & names, const size_t & depth) {
  if (depth > forests_[findex].trees_.size()) {
    return true;
  }
  for (size_t b=0; b<forests_[findex].trees_[tindex].branches_.size(); b++) {
    const Branch<EvalT> & branch = forests_[findex].trees_[tindex].branches_[b];
    if (branch.is_func_) {
      if (this->readsAny(findex, branch.func_index_, names, depth+1)) {
        return true;
      }
    }
    else {
      for (size_t n=0; n<names.size(); n++) {
        if (branch.expression_.find(names[n]) != std::string::npos) {
          return true;
        }
      }
    }
  }
  return false;
}
