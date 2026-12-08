#!/usr/bin/env python3

import sys, re, math
sys.path.append("../../scripts")
sys.path.append("../../../scripts/data_processing")
from mrhyde_test_support import *
from parse_log import Results

its = mrhyde_test_support(''' Integrated quantities that read a discretized control, on 1 and 3 ranks: zero at the
zero initial control, finite, and the same on both rank counts after one line-search step. A function of t
is evaluated at the step time. ''')
its.opts.verbose = True

#TESTING active
#TESTING -n 3
#TESTING -k maxwell,optimization,riesz,hcurl,parameter,postprocess

res = Results()
status = 0

# (ENERGY_CONTROL, CTRL_SQ, CTRL_LEFT) per block and record, in print order.
NAMES = ('ENERGY_CONTROL', 'CTRL_SQ', 'CTRL_LEFT')
IQ = re.compile(r'Integrated quantities:' + ''.join(r'\s+%s = (\S+)' % n for n in NAMES))
rows = {}
for n in (1, 3):
  log = 'mrhyde_np%d.log' % n
  status += its.call('mpiexec -n %d ../../mrhyde input_np%d.yaml >& %s' % (n, n, log))
  its.clean_log(log)
  rows[n] = [tuple(float(v) for v in m.groups()) for m in IQ.finditer(open(log, errors='replace').read())]

# 9 blocks x 5 records per forward solve: the first at the zero initial control, the last after the step.
SOLVE = 45
ok = len(rows[1]) == len(rows[3]) and len(rows[1]) >= 2 * SOLVE and len(rows[1]) % SOLVE == 0
res.add(ok, 'same number of records on 1 and 3 ranks (%d, %d)' % (len(rows[1]), len(rows[3])))
res.add(ok and all(math.isfinite(v) for n in rows for r in rows[n] for v in r), 'every value finite')
res.add(ok and all(v == 0.0 for n in rows for r in rows[n][:SOLVE] for v in r), 'zero at zero control')

# The window is 1e-3 of each column's largest value; a misread ghost entry is off by O(1) or inf.
for c, name in enumerate(NAMES):
  top = max([abs(r[c]) for r in rows[1][-SOLVE:]] or [0.0])
  dev = max([abs(a[c] - b[c]) for a, b in zip(rows[1][-SOLVE:], rows[3][-SOLVE:])] or [0.0])
  res.add(ok and top > 0.0 and dev <= 1.0e-3 * top,
          '%s after the step: nonzero, 3 ranks = 1 rank (%.1e of max)' % (name, dev / top if top else 0.0))

# t at the step time grows 1:2:3:4 over the four steps; the last stage time (c = 1/2) would give 1:3:5:7.
NB = 9
TQ = re.compile(r'Integrated quantities:.*\sT_INT = (\S+)')
tq = [float(v) for v in TQ.findall(open('mrhyde_np1.log', errors='replace').read())][:SOLVE]
ok = len(tq) == SOLVE and all(tq[NB:])
dev = max(abs(tq[k * NB + b] / tq[NB + b] - k) / k for b in range(NB) for k in range(1, SOLVE // NB)) if ok else float('nan')
res.add(ok and dev <= 1.0e-3, 't at the step time: T_INT grows 1:2:3:4 over the steps (%.1e off)' % dev)

bad = res.write()
if its.opts.clean and not (status or bad):
  its.call('rm -f mrhyde_np*.log')
sys.exit(status + bad)
