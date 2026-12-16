#!/usr/bin/env python3
#-------------------------------------------------------------------------------

import sys, os, re
sys.path.append("../../scripts")
from mrhyde_test_support import *
import subprocess as sp

def sh(cmd):
  """Run a shell command and return its exit status (its.call always returns 0)."""
  print('---> ' + cmd)
  sys.stdout.flush()
  return sp.call(cmd, shell=True)

# ==============================================================================

desc = ''' AD-free adjoint of the fully explicit E/B split (3D Maxwell, 9-block z-slab on
4 ranks, HCURL control in two blocks, absorbing sigma at both ends, EM-energy objective
plus L2 and curl regularization, 25 steps; a current pulse in the middle block, multiplied
by src_gate). Four decks:
  flag         explicit split second order: true, PEC z ends
  fwe_pec      first-order split, PEC z ends
  fwe_natural  first-order split, no Dirichlet condition
  fwe_pec_rows fwe_pec with the control on the regularized blocks' rows only; its
               riesz.mm must have fewer control rows than parameter rows
Each must pass, at round-off:
  [GRAD-CHECK] (central differences)       best rel_err <= 1e-8 at a step h > 0
  [HV-ZERO]                                || H*0 || == 0
  [HV-BILINEARITY], [SECANT-IDENTITY]      relative <= 1e-12
  [HV-RAYLEIGH]                            both > 0
  [EXPLICIT-ADJOINT-CHECK] lines           every relative difference <= 1e-12
    (transpose identities of each step, half step, tangent test)
  forward E step lines                     |dE| > 0, also at zero control (the source is on)
  [EXPLICIT-SRC-GATE]                      printed once: with src_gate = 0 the residual at
                                           zero state and control vanished at every step
A fifth deck, guard_srcgate, is fwe_pec with the source not multiplied by src_gate; it
must stop with the message of that check.
The objective is quadratic in the control, so the secant identity checks hessVec
exactly; the finite-difference Hessian-vector table and the Hessian symmetry check are
left to the longer version of this test in
sandbox/testCases/optimization_checks/maxwell/explicit_split_adjoint_checks.
The state is about 1% of the gradient check's directional derivative (the rest is the
regularization), so that check resolves the state gradient to about 1e-6; the
[EXPLICIT-ADJOINT-CHECK] tangent test checks it to 1e-12. '''

its = mrhyde_test_support(desc)
its.opts.verbose = True

#TESTING active
#TESTING -n 4
#TESTING -k maxwell,explicit,leapfrog,adjoint,optimization,hessvec,HCURL,HDIV

# ==============================================================================
status = 0
NUM = r'([-+]?[0-9.]+(?:e[-+]?[0-9]+)?|nan|-?inf)'

def fl(s):
  try:
    return float(s)
  except ValueError:
    return float('nan')

def bar(text):
  fails, info = [], {}
  def one(tag, rx, limit):
    m = re.search(rx, text)
    if not m:
      fails.append(tag + ' missing')
      return None
    v = fl(m.group(1))
    info[tag] = v
    if not (abs(v) <= limit):
      fails.append('%s %.2e > %.0e' % (tag, v, limit))
    return m
  # When every finite-difference value is NaN, the best error stays at its initial 0 with h = 0.
  m = one('GRAD-CHECK', r'\[GRAD-CHECK\] best rel_err = ' + NUM + r'\s+at h = ' + NUM, 1e-8)
  if m and not fl(m.group(2)) > 0:
    fails.append('GRAD-CHECK at h = %s (no finite difference was finite)' % m.group(2))
  one('HV-ZERO', r'\[HV-ZERO\] \|\| H\*0 \|\| = ' + NUM, 0.0)
  one('HV-BILINEARITY', r'\[HV-BILINEARITY\].*relative = ' + NUM, 1e-12)
  one('SECANT-IDENTITY', r'\[SECANT-IDENTITY\].*relative = ' + NUM, 1e-12)
  m = re.search(r'\[HV-RAYLEIGH\] <v1, H v1> = ' + NUM + r'\s+<v2, H v2> = ' + NUM, text)
  if not m or not (fl(m.group(1)) > 0 and fl(m.group(2)) > 0):
    fails.append('HV-RAYLEIGH not positive' if m else 'HV-RAYLEIGH missing')
  op = [l for l in text.splitlines() if l.startswith('[EXPLICIT-ADJOINT-CHECK]')]
  if not op:
    fails.append('no [EXPLICIT-ADJOINT-CHECK] lines')
  worst = 0.0
  for l in op:
    if 'averaged loss' in l or 'CFL number' in l:
      continue                       # reported quantities, not identities
    if 'forward E step' in l or 'forward B step' in l:
      m = re.search(r'= ' + NUM + r'\s+\|d[EB]\| = ' + NUM, l)
      v = (fl(m.group(1)) / fl(m.group(2)) if fl(m.group(2)) > 0 else fl(m.group(1))) if m else float('nan')
    elif 'half step' in l:
      m = re.search(r'= ' + NUM + r'\s+\|B\^0 - B\(0\)\| = ' + NUM, l)
      v = (fl(m.group(1)) / fl(m.group(2)) if fl(m.group(2)) > 0 else fl(m.group(1))) if m else float('nan')
    else:
      m = re.search(r'rel diff ' + NUM, l)
      v = fl(m.group(1)) if m else float('nan')
    if not v <= 1e-12:
      fails.append('operator check %.2e: %s' % (v, l.strip()[:100]))
    worst = max(worst, v) if v == v else worst
  nde = [fl(m.group(1)) for m in re.finditer(r'forward E step .*\|dE\| = ' + NUM, text)]
  if not nde or not all(v > 0 for v in nde):
    fails.append('forward E step |dE| not > 0 in every line (source off?): %s' % nde)
  ngate = text.count('[EXPLICIT-SRC-GATE] residual at zero state and control is 0')
  if ngate != 1:
    fails.append('%d [EXPLICIT-SRC-GATE] lines, expected 1' % ngate)
  info['operator lines'] = len(op)
  info['operator worst'] = worst
  return fails, info

sh('rm -f riesz.mm')
for name in ('flag', 'fwe_pec', 'fwe_natural', 'fwe_pec_rows'):
  log = 'mrhyde_%s.log' % name
  rc = sh('mpiexec -n 4 ../../mrhyde input_%s.yaml > %s 2>&1' % (name, log))
  fails, info = bar(open(log, errors='replace').read())
  if rc != 0:
    fails.insert(0, 'exit %d' % rc)
  print('%s  %-12s %s' % ('pass' if not fails else 'FAIL', name,
                          '  '.join('%s %.2e' % (k, v) if isinstance(v, float) else '%s %s' % (k, v)
                                    for k, v in info.items())))
  for f in fails:
    print('      ' + f)
  if fails:
    status += 1

rows = [l.split() for l in open('riesz.mm').read().splitlines() if l and not l.startswith('%')] if os.path.exists('riesz.mm') else []
ndim = int(rows[0][0]) if rows else 0
nctrl = sum(1 for r in rows[1:] if r[0] == r[1] and float(r[2]) != 0.0)
ok = 0 < nctrl < ndim
print('%s  fwe_pec_rows control rows: %d of %d' % ('pass' if ok else 'FAIL', nctrl, ndim))
if not ok:
  status += 1

msg = 'with src_gate = 0 the residual of physics set Eeqn at zero state and control is not zero'
rc = sh('mpiexec -n 4 ../../mrhyde input_guard_srcgate.yaml > mrhyde_guard_srcgate.log 2>&1')
text = open('mrhyde_guard_srcgate.log', errors='replace').read()
ok = rc != 0 and msg in text
print('%s  guard_srcgate: exit %d, message %s' % ('pass' if ok else 'FAIL', rc, 'found' if msg in text else 'missing'))
if not ok:
  status += 1

if its.opts.clean and not status:
  status += its.call('rm -f mrhyde_*.log riesz.mm')

# ==============================================================================
if status == 0: print('Success.')
else:           print('Failure.')
sys.exit(status)
