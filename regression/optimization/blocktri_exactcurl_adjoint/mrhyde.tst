#!/usr/bin/env python3

import os, re, sys, random
sys.path.append("../../scripts")
sys.path.append("../../../scripts/data_processing")
from mrhyde_test_support import *
from parse_log import Results, inner_krylov_history, rol_rows, timer_calls, trust_region_rows

its = mrhyde_test_support(''' Exact-curl block-triangular state solves, upper triangle and
'triangle: full' block LU, must give the direct solver's gradient and trust-region step; adjoint
sweeps rely on 'split residual scaling'. The ckpt decks repeat direct and exact-curl with the
forward states recomputed from Revolve checkpoints in the gradient and Hessian sweeps. ''')
its.opts.verbose = True

#TESTING active
#TESTING -n 4
#TESTING -k maxwell,optimization,blocktri,exact-curl,adjoint

res = Results()
status = 0

# Random control per time slab: a constant one lies in the misfit's kernel and skips the adjoint.
NSP, NSLABS, SEED = 224, 8, 11
rng = random.Random(SEED)
for s in range(NSLABS):
  with open('v.field.%d.mm' % s, 'w') as f:
    f.write('%%%%MatrixMarket matrix array real general\n%d 1\n' % NSP)
    for _ in range(NSP):
      f.write('%.17e\n' % (1.0e-3 * rng.gauss(0.0, 1.0)))

DECKS = ['direct', 'exactcurl', 'lu', 'ckpt', 'ckpt_exactcurl']
logs = {}
for name in DECKS:
  log = 'mrhyde_%s.log' % name
  status += its.call('mpiexec -n 4 ../../mrhyde input_%s.yaml >& %s' % (name, log))
  its.clean_log(log)   # advisory IOSS filter; its sed call returns nonzero on BSD
  logs[name] = open(log, errors='replace').read()

lines = dict((n, logs[n].splitlines()) for n in DECKS)
step1 = dict((n, (trust_region_rows(lines[n]) or [{}])[0]) for n in DECKS)
gnorm0 = dict((n, (rol_rows(lines[n]) or [(None, None)])[0][1]) for n in DECKS)
for name in DECKS:
  err = extract_scalar(logs[name], '[GRAD-CHECK] best rel_err =')
  res.add(err is not None and err < 1.0e-3, '%s [GRAD-CHECK] best rel_err < 1e-3' % name,
          'tag not found' if err is None else 'value=%.3e' % err)
  res.add(step1[name].get('flagCG') == 0, '%s CG converged (flag 0)' % name,
          'CG %s flag %s' % (step1[name].get('iterCG'), step1[name].get('flagCG')))

# The preconditioner changes the state solves, not H, so the CG count stays within a few.
for name, label in [('exactcurl', 'exact-curl'), ('lu', 'block LU'), ('ckpt', 'checkpointed direct'),
                    ('ckpt_exactcurl', 'checkpointed exact-curl')]:
  cg, cg0 = step1[name].get('iterCG'), step1['direct'].get('iterCG')
  res.add(None not in (cg, cg0) and abs(cg - cg0) <= 3, '|CG %s - CG direct| <= 3' % label,
          '%s vs %s' % (cg, cg0))
  g, g0 = gnorm0[name], gnorm0['direct']
  if None in (g, g0) or g0 == 0.0:
    res.add(False, '%s gradient norm matches direct to 1e-5' % label,
            'could not read the iteration-0 gradient norm from both logs')
  else:
    rel = abs(g - g0) / g0
    res.add(rel < 1.0e-5, '%s gradient norm matches direct to 1e-5' % label,
            '%.7e vs %.7e (rel %.2e)' % (g, g0, rel))

# Inner solves are CG and the Riesz map is factored, so ICGS calls = outer solves + outer iterations.
for name in ('ckpt', 'ckpt_exactcurl'):
  used = re.findall(r'forward solves used\s*:\s*(\d+)\s*\(predicted (\d+)\)', logs[name])
  stored = re.findall(r'states in full storage\s*:\s*(\d+)', logs[name])
  second = logs[name].count('Checkpointed second-order adjoint complete')
  res.add(second > 0 and len(used) > second and all(a == b for a, b in used) and all(s == '0' for s in stored),
          '%s gradient and Hessian sweeps recompute from checkpoints' % name,
          '%d sweeps, %d second-order' % (len(used), second))
ortho = timer_calls(lines['lu'], 'Belos: ICGS[2]: Orthogonalization')
solves = timer_calls(lines['lu'], 'MrHyDE::LinearAlgebraInterface::linearSolver*()')
if not ortho or not solves:
  res.add(False, 'outer GMRES iterations per solve < 1.5',
          'could not read the outer GMRES and solve counts from mrhyde_lu.log')
else:
  outer = float(ortho - solves) / solves
  # The upper triangle alone needs 2 per solve.
  res.add(outer < 1.5, 'outer GMRES iterations per solve < 1.5: %.2f over %d solves' % (outer, solves))

# The preconditioner is rebuilt every sweep; the history file must keep every inner solve of every sweep.
hist_lines = open('inner_lu.log', errors='replace').read().splitlines() if os.path.exists('inner_lu.log') else []
hist = inner_krylov_history(hist_lines)
for k, name in [(0, 'B'), (1, 'E')]:
  calls = timer_calls(lines['lu'], 'BlockTri split %d (%s) inner: PseudoBlockCGSolMgr total solve time' % (k, name))
  got = sum(1 for h in hist if h['split'] == name)
  res.add(calls is not None and got == calls, 'history has every %s inner solve' % name,
          '%d headers, %s Belos solves' % (got, calls))
blocks = sum(1 for l in hist_lines if 'Belos Iterative Solver' in l)
res.add(hist and blocks == len(hist), 'one Belos history per header', '%d histories, %d headers' % (blocks, len(hist)))
sweeps = set(h['sweep'] for h in hist)
fwd = sorted(n for kind, n in sweeps if kind == 'forward')
adj = sorted(n for kind, n in sweeps if kind == 'adjoint')
contiguous = lambda x: x == list(range(1, len(x) + 1))
res.add(len(fwd) > 1 and len(adj) > 0 and contiguous(fwd) and contiguous(adj),
        'history keeps all sweeps', '%d forward, %d adjoint sweeps' % (len(fwd), len(adj)))

bad = res.write()
if its.opts.clean and not (status or bad):
  its.call('rm -f mrhyde_direct.log mrhyde_exactcurl.log mrhyde_lu.log mrhyde_ckpt.log mrhyde_ckpt_exactcurl.log '
           'inner_lu.log v.field.*.mm')
sys.exit(status + bad)
