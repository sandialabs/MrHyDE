#!/usr/bin/env python3

import sys
sys.path.append("../../scripts")
sys.path.append("../../../scripts/data_processing")
from mrhyde_test_support import *
from parse_log import Results, STEP_RTOL, solve_iterations, step_difference, trust_region_rows

its = mrhyde_test_support(''' One trust-region step with the iterative Riesz map, varying 'slabs per solve'
(1, 2, auto) and 'ranks' (mesh, all, 1, and 'min rows per rank: 100'): every deck takes the same step,
a batched solve needs about as many CG iterations as its slowest slab alone, and moving the rows raises
no CG count. ''')
its.opts.verbose = True

#TESTING active
#TESTING -n 3
#TESTING -k maxwell,optimization,riesz,hcurl,parameter

DECKS = ['slab1', 'pairs', 'batch', 'mesh', 'one', 'rows']
GROUPS = {'pairs': 2, 'batch': 4}   # slabs per solve in one four-slab apply
RIESZ_LIMIT = 500   # the Riesz CG's iteration limit; no other solve in these runs has it
CG_WINDOW = 3
NAN = float('nan')

res = Results()
status = 0
logs = {}
for name in DECKS:
  log = 'mrhyde_%s.log' % name
  status += its.call('mpiexec -n 3 ../../mrhyde input_%s.yaml >& %s' % (name, log))
  its.clean_log(log)   # advisory IOSS filter; its sed call returns nonzero on BSD
  logs[name] = open(log, errors='replace').read()

steps = dict((name, (trust_region_rows(logs[name].splitlines()) or [None])[0]) for name in DECKS)
cg = dict((name, solve_iterations(logs[name].splitlines(), RIESZ_LIMIT)) for name in DECKS)
# Ranks holding control rows, from the [RieszMap] layout line (verbosity 5).
holders = dict((name, extract_scalar(logs[name], '[RieszMap] control rows on') or NAN) for name in DECKS)
peak = dict((name, extract_scalar(logs[name], 'ranks, at most') or NAN) for name in DECKS)

for name in ['pairs', 'batch']:
  k = GROUPS[name]
  want = [max(cg['slab1'][i:i + k]) for i in range(0, len(cg['slab1']), k)]
  ok = len(want) > 0 and len(cg['slab1']) % 4 == 0 and len(cg[name]) == len(want)
  off = max(abs(x - y) for x, y in zip(cg[name], want)) if ok else -1
  res.add(ok and off <= CG_WINDOW,
          '%s Riesz CG per solve: %d solves, at most %d from its slowest slab alone (window %d)'
          % (name, len(cg[name]), off, CG_WINDOW))

for name in DECKS[1:]:
  rel = step_difference(steps['slab1'], steps[name]) if steps['slab1'] and steps[name] else NAN
  res.add(rel < STEP_RTOL, '%s iteration 1 value, gnorm and snorm within %.1e of one slab per solve (< %.0e)'
          % (name, rel, STEP_RTOL))

for name, want in [('batch', 3), ('one', 1), ('rows', 2)]:
  res.add(holders[name] == want, '%s: control rows on %.0f of 3 ranks, expected %d' % (name, holders[name], want))
  # A coordinate or nullspace entry moved to the wrong row weakens RefMaxwell and raises the CG count.
  over = max(x - y for x, y in zip(cg[name], cg['mesh'])) if cg['mesh'] and len(cg[name]) == len(cg['mesh']) else None
  res.add(over is not None and over <= CG_WINDOW,
          '%s: Riesz CG at most %s over the mesh layout (window %d)' % (name, over, CG_WINDOW))
res.add(peak['batch'] < peak['mesh'],
        'batch: at most %.0f rows per rank, mesh layout %.0f' % (peak['batch'], peak['mesh']))

bad = res.write()
if its.opts.clean and not (status or bad):
  its.call('rm -f ' + ' '.join('mrhyde_%s.log' % name for name in DECKS))
sys.exit(status + bad)
