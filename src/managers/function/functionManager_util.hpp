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
          return this->readsAny(k, t, names);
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
                                     const std::vector<std::string> & names) {
  for (size_t b=0; b<forests_[findex].trees_[tindex].branches_.size(); b++) {
    const Branch<EvalT> & branch = forests_[findex].trees_[tindex].branches_[b];
    if (branch.is_func_) {
      if (this->readsAny(findex, branch.func_index_, names)) {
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

//////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////

template<class EvalT>
FunctionInputs FunctionManager<EvalT>::inputs(const std::string & fname, const std::string & location,
                                              const std::vector<std::vector<std::string> > & sets) {
  FunctionInputs out;
  for (size_t k=0; k<forests_.size(); k++) {
    if (forests_[k].location_ == location) {
      for (size_t t=0; t<forests_[k].trees_.size(); t++) {
        if (forests_[k].trees_[t].name_ == fname) {
          if (!forests_[k].trees_[t].branches_[0].is_decomposed_) {
            this->decomposeFunctions();
          }
          std::vector<int> degree;
          bool cross = false, foreign = false;
          this->inputs(k, t, 0, sets, out, degree, cross, foreign);
          out.degree = degree;
          out.cross = cross;
          return out;
        }
      }
    }
  }
  out.leaves.push_back(fname);
  out.degree.assign(sets.size(), -1);
  return out;
}

//////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////

template<class EvalT>
void FunctionManager<EvalT>::inputs(const size_t & findex, const size_t & tindex, const size_t & bindex,
                                    const std::vector<std::vector<std::string> > & sets, FunctionInputs & out,
                                    std::vector<int> & degree, bool & cross, bool & foreign) {
  const Branch<EvalT> & branch = forests_[findex].trees_[tindex].branches_[bindex];
  const size_t nsets = sets.size();
  degree.assign(nsets, 0);
  cross = false;
  foreign = false;
  if (branch.is_constant_) {
    return;
  }
  if (branch.is_func_) {
    this->inputs(findex, branch.func_index_, 0, sets, out, degree, cross, foreign);
    return;
  }
  auto isFree = [](const std::vector<int> & d) {
    return std::all_of(d.begin(), d.end(), [](const int v) { return v == 0; });
  };
  if (branch.is_leaf_ || branch.dep_list_.empty()) {
    const std::string & leaf = branch.expression_;
    if (std::find(out.leaves.begin(), out.leaves.end(), leaf) == out.leaves.end()) {
      out.leaves.push_back(leaf);
    }
    for (size_t s=0; s<nsets; s++) {
      if (std::find(sets[s].begin(), sets[s].end(), leaf) != sets[s].end()) {
        degree[s] = 1;
      }
    }
    foreign = isFree(degree) && leaf != "x" && leaf != "y" && leaf != "z";
    return;
  }
  std::vector<int> d;
  bool c = false, f = false;
  for (size_t k=0; k<branch.dep_list_.size(); k++) {
    const Branch<EvalT> & arg = forests_[findex].trees_[tindex].branches_[branch.dep_list_[k]];
    this->inputs(findex, tindex, branch.dep_list_[k], sets, out, d, c, f);
    const std::string & op = branch.dep_ops_[k];
    const bool dfree = isFree(d);
    const ScalarT n = arg.is_constant_ ? arg.data_Sc_ : -1.0;
    if (op == "") {
      degree = d;
      cross = c;
    }
    else if (op == "plus" || op == "minus" || op == "times") {
      for (size_t s=0; s<nsets; s++) {
        for (size_t r=0; r<nsets; r++) {
          cross = cross || (op == "times" && r != s && degree[s] != 0 && d[r] != 0);
        }
      }
      cross = cross || c;
      for (size_t s=0; s<nsets; s++) {
        const bool tainted = op == "times" && ((foreign && d[s] != 0) || (f && degree[s] != 0));
        degree[s] = (tainted || degree[s] < 0 || d[s] < 0) ? -1 :
                    (op == "times" ? std::min(degree[s] + d[s], 1000) : std::max(degree[s], d[s]));
      }
    }
    else if (op == "divide" && dfree) {
      for (size_t s=0; s<nsets; s++) {
        degree[s] = (f && degree[s] != 0) ? -1 : degree[s];
      }
    }
    else if (op == "power" && dfree && n >= 0.0 && n <= 1000.0 && n == std::floor(n)) {
      const int e = static_cast<int>(n);
      cross = cross || (e > 1 && std::count_if(degree.begin(), degree.end(), [](const int v) { return v != 0; }) > 1);
      for (size_t s=0; s<nsets; s++) {
        degree[s] = degree[s] < 0 ? -1 : std::min(degree[s]*e, 1000);
      }
    }
    else if (dfree && (k == 0 || isFree(degree))) {
      degree.assign(nsets, 0);
    }
    else {
      if (out.nonpoly.empty()) {
        const std::map<std::string, std::string> sym = {{"divide","/"}, {"power","^"}, {"lt","<"}, {"lte","<="},
                                                        {"gt",">"}, {"gte",">="}};
        out.nonpoly = sym.count(op) ? sym.at(op) : op;
      }
      for (size_t s=0; s<nsets; s++) {
        degree[s] = ((k > 0 && degree[s] != 0) || d[s] != 0) ? -1 : 0;
      }
    }
    foreign = foreign || f;
  }
}
