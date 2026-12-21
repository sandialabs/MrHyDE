/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for 
 large-scale multiphysics and multiscale systems.
************************************************************************/

#ifndef MRHYDE_SCOPE_GUARDS_HPP
#define MRHYDE_SCOPE_GUARDS_HPP

#include "preferences.hpp"

namespace MrHyDE {

  // Sets the flag to v for the scope and restores the value it found on exit (including on throw).
  struct BoolFlagGuard {
    bool & flag_;
    bool saved_;
    BoolFlagGuard(bool & f, bool v = true) : flag_(f), saved_(f) { flag_ = v; }
    ~BoolFlagGuard() { flag_ = saved_; }
    BoolFlagGuard(const BoolFlagGuard &) = delete;
    BoolFlagGuard & operator=(const BoolFlagGuard &) = delete;
  };

  // RAII: set a scalar param to 0 (or to value) on entry and restore the value it had on exit (including throw),
  // so a guard without value opened while the param is already 0 leaves it at 0. quiet: no "Updated Params" lines.
  // With dynamic scalar params, getParam and setParam act on the slice of the current time index
  // only; a guard held while the time index moves restores its saved value into the later slice.
  // setParam changes paramvals only. sacadoizeParams copies them into the device views of every time
  // slice, and updateDynamicParams copies the current slice into the view the assembly reads, so the
  // new value takes effect at once, not only after the next time step selects its slice.
  template<class ParamsPtr>
  struct ScalarParamGuard {
    ParamsPtr & params_;
    string name_;
    bool print_;
    vector<ScalarT> saved_;
    ScalarParamGuard(ParamsPtr & p, const string & name, const bool & quiet = false,
                     const vector<ScalarT> & value = vector<ScalarT>())
      : params_(p), name_(name), print_(!quiet), saved_(p->getParam(name)) {
      vector<ScalarT> off(saved_.size(), 0.0);
      params_->setParam(value.empty() ? off : value, name_, print_);
      params_->sacadoizeParams(false);
      params_->updateDynamicParams(params_->dynamic_timeindex);
    }
    ~ScalarParamGuard() {
      params_->setParam(saved_, name_, print_);
      params_->sacadoizeParams(false);
      params_->updateDynamicParams(params_->dynamic_timeindex);
    }
    ScalarParamGuard(const ScalarParamGuard &) = delete;
    ScalarParamGuard & operator=(const ScalarParamGuard &) = delete;
  };

} // namespace MrHyDE

#endif
