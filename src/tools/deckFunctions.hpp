/***********************************************************************
 MrHyDE - a framework for solving Multi-resolution Hybridized
 Differential Equations and enabling beyond forward simulation for 
 large-scale multiphysics and multiscale systems.
************************************************************************/

#ifndef MRHYDE_DECK_FUNCTIONS_HPP
#define MRHYDE_DECK_FUNCTIONS_HPP

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>
#include "Teuchos_ParameterList.hpp"
#include "Teuchos_TestForException.hpp"

namespace MrHyDE {

  // The functions of one block as PhysicsInterface::defineFunctions builds them: top-level entries,
  // then every sublist whose name contains the block name, in list order.
  inline Teuchos::ParameterList blockFunctions(const Teuchos::ParameterList & functions,
                                               const std::string & block) {
    Teuchos::ParameterList fs;
    for (auto it = functions.begin(); it != functions.end(); ++it) {
      if (!functions.isSublist(it->first)) {
        fs.setEntry(it->first, it->second);
      }
    }
    for (auto it = functions.begin(); it != functions.end(); ++it) {
      if (functions.isSublist(it->first) && it->first.find(block) != std::string::npos) {
        const Teuchos::ParameterList & slist = functions.sublist(it->first);
        for (auto jt = slist.begin(); jt != slist.end(); ++jt) {
          fs.setEntry(jt->first, jt->second);
        }
      }
    }
    return fs;
  }

  // True when name occurs in s as a whole identifier.
  inline bool hasIdentifier(const std::string & s, const std::string & name) {
    auto ident = [](char c) {
      return (c>='a'&&c<='z') || (c>='A'&&c<='Z') || (c>='0'&&c<='9') || c=='_';
    };
    for (size_t p = s.find(name); p != std::string::npos; p = s.find(name, p + 1)) {
      const size_t q = p + name.size();
      if ((p == 0 || !ident(s[p-1])) && (q == s.size() || !ident(s[q]))) return true;
    }
    return false;
  }

  // True when a string value anywhere in plist names `name` as a whole identifier.
  inline bool inputUsesName(const Teuchos::ParameterList & plist, const std::string & name) {
    for (auto it = plist.begin(); it != plist.end(); ++it) {
      if (plist.isSublist(it->first)) {
        if (inputUsesName(plist.sublist(it->first), name)) return true;
      }
      else if (plist.entry(it).isType<std::string>()) {
        if (hasIdentifier(plist.entry(it).getValue<std::string>(nullptr), name)) return true;
      }
    }
    return false;
  }

  // Per block, whether current x/y/z = curl(pname)[x/y/z]; any other use of pname in a current throws,
  // or, when fail is given, is appended to it as one line and the block counts as no control block.
  inline std::vector<bool> curlControlBlocks(const Teuchos::ParameterList & functions,
                                             const std::vector<std::string> & blocks,
                                             const std::string & pname,
                                             std::string * fail = nullptr) {
    const std::vector<std::string> comps = {"x", "y", "z"};
    std::vector<bool> is_control(blocks.size(), false);
    for (size_t block=0; block<blocks.size(); ++block) {
      Teuchos::ParameterList fs = blockFunctions(functions, blocks[block]);
      size_t nmatch = 0, nuse = 0;
      for (size_t c=0; c<comps.size(); ++c) {
        std::string cur = fs.get<std::string>("current " + comps[c], "0.0");
        cur.erase(std::remove(cur.begin(), cur.end(), ' '), cur.end());
        if (cur == "curl(" + pname + ")[" + comps[c] + "]") {
          nmatch++;
        }
        if (hasIdentifier(cur, pname) || hasIdentifier(cur, pname + "_t")) {
          nuse++;
        }
      }
      const bool bad = (nuse != nmatch || (nmatch != 0 && nmatch != comps.size()));
      const std::string need = "'current x/y/z' = curl(" + pname + ")[x/y/z] wherever " + pname + " is used (block " + blocks[block] + ")";
      if (bad && fail != nullptr) {
        *fail += "\n  " + need;
        continue;
      }
      TEUCHOS_TEST_FOR_EXCEPTION(bad, std::runtime_error, "Error: the explicit split adjoint requires " + need + ".");
      is_control[block] = (nmatch == comps.size());
    }
    return is_control;
  }

} // namespace MrHyDE

#endif
