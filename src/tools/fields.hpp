/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for 
 large-scale multiphysics and multiscale systems.
 
 Questions? Contact Tim Wildey (tmwilde@sandia.gov) 
************************************************************************/

#ifndef MRHYDE_FIELDS_H
#define MRHYDE_FIELDS_H

#include "trilinos.hpp"
#include "preferences.hpp"

namespace MrHyDE {
  
  // ========================================================================================
  // ========================================================================================

  template<class EvalT>
  class SolutionField {
    
    //friend class Workset<EvalT>;
    //friend class FunctionManager;

    typedef Kokkos::View<EvalT**,ContLayout,AssemblyDevice> View_EvalT2;
  
  public:
    
    // ========================================================================================
    // ========================================================================================
  
    SolutionField() {};
  
    // ========================================================================================
    // ========================================================================================
  
    ~SolutionField() {};
    
    // ========================================================================================
    // ========================================================================================
  
    SolutionField(const string & expression,
                  const size_t & set_index,
                  const string & vartype,
                  const size_t & varindex) {
                  
      expression_ = expression;
      variable_type_ = vartype; // solution, aux, param
      set_index_ = set_index;
      variable_index_ = varindex;
      
      // defaults
      derivative_type_ = ""; // grad, curl, div, time
      component_ = 0; //component_; // x, y, z
      phase_component_ = 0; // u, v, w
      is_updated_ = false;
      is_initialized_ = false;
      
      // Check if the field is a component of a vector
      {
        size_t xfound = expression_.find("[x]");
        if (xfound!=std::string::npos) {
          component_ = 0;
        }
        
        size_t yfound = expression_.find("[y]");
        if (yfound!=std::string::npos) {
          component_ = 1;
        }
        
        size_t zfound = expression_.find("[z]");
        if (zfound!=std::string::npos) {
          component_ = 2;
        }
        
        size_t ufound = expression_.find("[u]");
        if (ufound!=std::string::npos) {
          phase_component_ = 0;
        }
        
        size_t vfound = expression_.find("[v]");
        if (vfound!=std::string::npos) {
          phase_component_ = 1;
        }
        
        size_t wfound = expression_.find("[w]");
        if (wfound!=std::string::npos) {
          phase_component_ = 2;
        }
      }
    
      // Check if the field is a derivative
      {
        size_t tfound = expression_.find("_t");
        if (tfound!=std::string::npos) {
          derivative_type_ = "time";
        }
        
        size_t gfound = expression_.find("grad");
        if (gfound!=std::string::npos) {
          if (derivative_type_ == "time") {
            derivative_type_ = "gradtime";
          }
          else {
            derivative_type_ = "grad";
          }
        }
        
        size_t dfound = expression_.find("div");
        if (dfound!=std::string::npos) {
          if (derivative_type_ == "time") {
            derivative_type_ = "divtime";
          }
          else {
            derivative_type_ = "div";
          }
        }
        
        size_t cfound = expression_.find("curl");
        if (cfound!=std::string::npos) {
          if (derivative_type_ == "time") {
            derivative_type_ = "curltime";
          }
          else {
            derivative_type_ = "curl";
          }
        }
        
        size_t pgfound = expression_.find("phasegrad");
        if (pgfound!=std::string::npos) {
          if (derivative_type_ == "time") {
            derivative_type_ = "phasegradtime";
          }
          else {
            derivative_type_ = "phasegrad";
          }
        }
        
        size_t pdfound = expression_.find("phasediv");
        if (pdfound!=std::string::npos) {
          if (derivative_type_ == "time") {
            derivative_type_ = "phasedivtime";
          }
          else {
            derivative_type_ = "phasediv";
          }
        }
        
        size_t pcfound = expression_.find("phasecurl");
        if (pcfound!=std::string::npos) {
          if (derivative_type_ == "time") {
            derivative_type_ = "phasecurltime";
          }
          else {
            derivative_type_ = "phasecurl";
          }
        }
        
        
      }
      
    }
  
    // ========================================================================================
    // ========================================================================================
  
    void initialize(const int & dim0, const int & dim1) {
      data_ = View_EvalT2("solution field for " + expression_, dim0, dim1);
      is_initialized_ = true;
    }
    
    // ========================================================================================
    // ========================================================================================
  
    void reset() {
      Kokkos::deep_copy(data_, 0.0);
    }
    
    // ========================================================================================
    // ========================================================================================
  
  //private:
    string expression_, variable_type_, basis_type_, derivative_type_;
    size_t set_index_, variable_index_, component_, phase_component_;
    bool is_updated_, is_initialized_;
    View_EvalT2 data_;
    
  };
  
  // ========================================================================================
  // ========================================================================================

  class ScalarField {

  public:
    
    // ========================================================================================
    // ========================================================================================
  
    ScalarField() {};
  
    // ========================================================================================
    // ========================================================================================
  
    ~ScalarField() {};
  
    // ========================================================================================
    // ========================================================================================
  
    ScalarField(const string & expression) {
                
      expression_ = expression;
      is_updated_ = false;
      is_initialized_ = false;
      
    }
    

    // ========================================================================================
    // ========================================================================================
  
    void initialize(const int & dim0, const int & dim1) {
      data_ = View_Sc2("scalar field for " + expression_, dim0, dim1);
      is_initialized_ = true;
    }
    
    // ========================================================================================
    // ========================================================================================
  
    void reset() {
      Kokkos::deep_copy(data_, 0.0);
    }
    
    // ========================================================================================
    // ========================================================================================
  
    string expression_;
    bool is_updated_, is_initialized_;
    View_Sc2 data_;
    
  };
  
}

#endif
