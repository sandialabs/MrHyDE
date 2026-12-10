/***********************************************************************
 MrHyDE - Iteration counts, and optionally residual histories, of the
 inner Krylov solves that 'inner krylov solver' wraps around a split.

 Questions? Contact Alexey Voronin
 ************************************************************************/

#ifndef MRHYDE_BLOCK_PREC_INNER_KRYLOV_HPP
#define MRHYDE_BLOCK_PREC_INNER_KRYLOV_HPP

#include "block_prec/BlockTypes.hpp"

#include <Teuchos_CommHelpers.hpp>
#include <Teuchos_FancyOStream.hpp>
#include <Teuchos_oblackholestream.hpp>
#include <Thyra_LinearOpWithSolveBase.hpp>
#include <Thyra_MultiVectorStdOps.hpp>

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <map>
#include <ostream>
#include <sstream>
#include <string>

namespace MrHyDE {
namespace block_prec {

// Inner-solve counts of one context's wrapped splits, for the current outer solve and sweep.
struct InnerKrylovLog {
  struct Tally {
    int solves = 0;
    long iters = 0;
    int max = 0;
    int unconverged = 0;

    void add(const int n, const bool converged) {
      ++solves;
      iters += n;
      max = std::max(max, n);
      if (!converged) ++unconverged;
    }
    double mean() const { return solves > 0 ? static_cast<double>(iters) / solves : 0.0; }
  };

  struct Split {
    std::string name;
    int cap = 0;          // inner krylov max iters
    Tally solve, sweep;
  };

  std::map<size_t, Split> splits;   // wrapped splits only, by split index
  int sweep_kind = 0;               // 0 forward, 1 adjoint
  int sweeps[2] = {0, 0};
  int solve_index = 0;              // outer solves so far in this sweep
  std::map<std::string, Teuchos::RCP<Teuchos::FancyOStream> > history_files;

  void registerSplit(const size_t r, const std::string & name, const int cap) {
    splits[r].name = name;
    splits[r].cap = cap;
  }

  void beginSweep(const bool adjoint) {
    sweep_kind = adjoint ? 1 : 0;
    ++sweeps[sweep_kind];
    solve_index = 0;
    for (auto & entry : splits) entry.second.sweep = Tally();
  }

  void beginSolve() {
    ++solve_index;
    for (auto & entry : splits) entry.second.solve = Tally();
  }

  void record(const size_t r, const int iters, const bool converged) {
    Split & s = splits.at(r);
    s.solve.add(iters, converged);
    s.sweep.add(iters, converged);
  }

  std::string sweepLabel() const {
    return std::string(sweep_kind == 1 ? "adjoint" : "forward") + " sweep "
           + std::to_string(sweeps[sweep_kind]);
  }

  void printHistoryHeader(std::ostream & os, const size_t r) const {
    const Split & s = splits.at(r);
    os << "[InnerKrylov] " << sweepLabel() << ", solve " << solve_index << ", split " << s.name
       << ", inner solve " << s.solve.solves + 1 << std::endl;
  }

  void printSolve(std::ostream & os, const int outerIters) const {
    if (splits.empty()) return;
    std::ostringstream line;
    line << std::fixed << std::setprecision(2)
         << "[InnerKrylov] " << sweepLabel() << ", solve " << solve_index << ": outer " << outerIters;
    for (const auto & entry : splits) {
      const Tally & t = entry.second.solve;
      line << " | " << entry.second.name << " " << t.solves << " solves";
      if (t.solves > 0) line << ", " << t.mean() << " its/solve, max " << t.max;
      if (t.unconverged > 0) line << ", " << t.unconverged << " unconverged";
    }
    os << line.str() << std::endl;
  }

  void printSweep(std::ostream & os) const {
    if (splits.empty() || solve_index == 0) return;
    static const char * head[] = {"solves", "its/solve", "max", "unconverged", "cap"};
    static const int w[] = {8, 12, 8, 13, 8};
    size_t name_width = std::string("split").size();
    for (const auto & entry : splits) name_width = std::max(name_width, entry.second.name.size());
    const int nw = static_cast<int>(name_width) + 2;
    std::ostringstream out;
    out << "[InnerKrylov] " << sweepLabel() << ": " << solve_index << " solves\n  "
        << std::left << std::setw(nw) << "split" << std::right;
    for (int c = 0; c < 5; ++c) out << std::setw(w[c]) << head[c];
    out << "\n" << std::fixed << std::setprecision(2);
    for (const auto & entry : splits) {
      const Tally & t = entry.second.sweep;
      out << "  " << std::left << std::setw(nw) << entry.second.name << std::right
          << std::setw(w[0]) << t.solves << std::setw(w[1]) << t.mean() << std::setw(w[2]) << t.max
          << std::setw(w[3]) << t.unconverged << std::setw(w[4]) << entry.second.cap << "\n";
    }
    os << out.str() << std::flush;
  }

  // One stream per file for the whole run, written on rank 0. Thyra's own 'Output File'
  // reopens, and so truncates, the file on every preconditioner rebuild.
  Teuchos::RCP<Teuchos::FancyOStream> history(const std::string & file, const Teuchos::Comm<int> & comm) {
    Teuchos::RCP<Teuchos::FancyOStream> & os = history_files[file];
    if (!os.is_null()) return os;
    int opened = 1;
    if (comm.getRank() == 0) {
      Teuchos::RCP<std::ofstream> f = Teuchos::rcp(new std::ofstream(file.c_str()));
      opened = f->good() ? 1 : 0;
      os = Teuchos::fancyOStream(Teuchos::rcp_implicit_cast<std::ostream>(f));
    }
    else {
      os = Teuchos::fancyOStream(Teuchos::rcp(new Teuchos::oblackholestream()));
    }
    int openedAll = 0;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, opened, Teuchos::outArg(openedAll));
    TEUCHOS_TEST_FOR_EXCEPTION(openedAll == 0, std::runtime_error,
      "inner krylov history file: cannot open '" << file << "' for writing.");
    return os;
  }
};

// Applies inv(op(lows)) as Thyra::DefaultInverseLinearOp does, but keeps the Belos iteration
// count that Thyra drops.
class InnerKrylovOp : public Thyra::LinearOpBase<ScalarT> {
public:
  InnerKrylovOp(const Teuchos::RCP<const Thyra::LinearOpWithSolveBase<ScalarT> > & lows,
                const Teuchos::RCP<InnerKrylovLog> & log, const size_t split,
                const Teuchos::RCP<Teuchos::FancyOStream> & history)
    : lows_(lows), log_(log), split_(split), history_(history) {}

  Teuchos::RCP<const Thyra::VectorSpaceBase<ScalarT> > range() const override { return lows_->range(); }
  Teuchos::RCP<const Thyra::VectorSpaceBase<ScalarT> > domain() const override { return lows_->domain(); }

protected:
  bool opSupportedImpl(Thyra::EOpTransp M_trans) const override {
    return Thyra::solveSupports(*lows_, M_trans);
  }

  void applyImpl(const Thyra::EOpTransp M_trans, const Thyra::MultiVectorBase<ScalarT> & X,
                 const Teuchos::Ptr<Thyra::MultiVectorBase<ScalarT> > & Y,
                 const ScalarT alpha, const ScalarT beta) const override {
    Teuchos::RCP<Thyra::MultiVectorBase<ScalarT> > T;
    if (beta == 0.0) {
      T = Teuchos::rcpFromPtr(Y);
    }
    else {
      T = Thyra::createMembers(Y->range(), Y->domain()->dim());
      Thyra::scale(beta, Y);
    }
    Thyra::assign(T.ptr(), 0.0);
    if (!history_.is_null()) log_->printHistoryHeader(*history_, split_);
    const Thyra::SolveStatus<ScalarT> status = Thyra::solve<ScalarT>(*lows_, M_trans, X, T.ptr());
    log_->record(split_, status.extraParameters.is_null()
                   ? 0 : status.extraParameters->get<int>("Belos/Iteration Count", 0),
                 status.solveStatus == Thyra::SOLVE_STATUS_CONVERGED);
    if (beta == 0.0) {
      Thyra::scale(alpha, Y);
    }
    else {
      Thyra::update(alpha, *T, Y);
    }
  }

private:
  Teuchos::RCP<const Thyra::LinearOpWithSolveBase<ScalarT> > lows_;
  Teuchos::RCP<InnerKrylovLog> log_;
  size_t split_;
  Teuchos::RCP<Teuchos::FancyOStream> history_;
};

} // namespace block_prec
} // namespace MrHyDE

#endif
