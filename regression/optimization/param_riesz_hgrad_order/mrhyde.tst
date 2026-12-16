#!/usr/bin/env python3

import sys
sys.path.append("../../scripts")
sys.path.append("../../../scripts/data_processing")
from mrhyde_test_support import *
from parse_log import Results, STEP_RTOL, solve_iterations, step_difference, trust_region_rows

its = mrhyde_test_support(''' With an order-2 control, RefMaxwell's H(grad) at the control's order (the
default) and at 'hgrad order: 1' converge every solve and take the same trust-region step; the default
needs fewer Riesz CG iterations. ''')
its.opts.verbose = True

#TESTING active
#TESTING -n 3
#TESTING -k maxwell,optimization,riesz,hcurl,parameter

DECKS = ['control', 'one']
RIESZ_LIMIT = 500   # the Riesz CG's iteration limit; only the Riesz solves print a Belos final summary

res = Results()
status = 0
lines = {}
for name in DECKS:
  log = 'mrhyde_%s.log' % name
  status += its.call('mpiexec -n 3 ../../mrhyde input_%s.yaml >& %s' % (name, log))
  its.clean_log(log)   # advisory IOSS filter; its sed call returns nonzero on BSD
  lines[name] = open(log, errors='replace').read().splitlines()

# A state solve short of its tolerance would make the step comparison meaningless.
for name in DECKS:
  missed = sum(1 for l in lines[name] if 'did not converge' in l)
  res.add(missed == 0, '%s: %d linear solves missed their tolerance' % (name, missed))

steps = dict((name, trust_region_rows(lines[name])) for name in DECKS)
cg = dict((name, solve_iterations(lines[name], RIESZ_LIMIT)) for name in DECKS)
if [] in steps.values() or [] in cg.values():
  res.add(False, 'could not read iteration 1 and the Riesz solves from every log')
else:
  res.add(len(cg['control']) == len(cg['one']),
          'Riesz solves: %d with the default, %d with hgrad order 1' % (len(cg['control']), len(cg['one'])))

  # Strictly fewer also shows the key reached the solver.
  mc = float(sum(cg['control'])) / len(cg['control'])
  mo = float(sum(cg['one'])) / len(cg['one'])
  res.add(mc < mo, 'Riesz CG per solve: %.2f with the default, %.2f with hgrad order 1' % (mc, mo))

  rel = step_difference(steps['one'][0], steps['control'][0])
  res.add(rel < STEP_RTOL,
          'iteration 1 value, gnorm and snorm within %.1e of hgrad order 1 (< %.0e)' % (rel, STEP_RTOL))

bad = res.write()
if its.opts.clean and not (status or bad):
  its.call('rm -f mrhyde_control.log mrhyde_one.log')
sys.exit(status + bad)
