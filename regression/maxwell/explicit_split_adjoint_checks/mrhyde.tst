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
by src_gate). Fifteen decks:
  flag         explicit split second order: true, PEC z ends
  fwe_pec      first-order split, PEC z ends
  fwe_natural  first-order split, no Dirichlet condition
  fwe_pec_rows fwe_pec with the control on the regularized blocks' rows only; its
               riesz.mm must have fewer control rows than parameter rows
  fwe_pec_rows_wide
               fwe_pec_rows with the regularization also on eblock-0_0_4, where
               the control does not act
  fwe_pec_toplevel
               fwe_pec with permittivity, permeability and the control current at
               the top level of Functions
  fwe_pec_p    fwe_pec with the control named p, while eblock-0_0_4's current calls exp;
               the forward also takes the zero AD derivative of EM Energy in p, since
               FunctionManager::readsAny matches p inside 'permittivity'
  fwe_pec_noreg
               fwe_pec with both regularization weights 0
  fwe_pec_lumped
               fwe_pec with 'lump mass: true', which lumps the state mass
  fwe_pec_cheb fwe_pec with 'mass inverse: Chebyshev' at 'linear TOL: 1.0e-7'
               (degree 1 on the diagonal E mass, 13 on B)
  flag_cheb4   flag with the Chebyshev mass inverse of degree 4 and the Gauss E
               mass, so the fixed-DOF mask acts inside the recurrence
  fwe_pec_curl fwe_pec with 'exact B update: true' (B <- B - dt C_h E, C_h the discrete curl)
  flag_curl    flag with 'exact B update: true', half step included
  fwe_pec_curlcheb
               fwe_pec_curl with the Chebyshev mass inverse at 'linear TOL: 1.0e-7'
  fwe_pec_helper
               fwe_pec with the EM energy as two helper functions, 'eE + eB'
Each must pass, at round-off:
  [GRAD-CHECK] (central differences)       best rel_err <= 1e-8 (fwe_pec_noreg: 1e-11)
                                           at a step h > 0
  [HV-ZERO]                                || H*0 || == 0
  [HV-BILINEARITY], [SECANT-IDENTITY]      relative <= 1e-12
  [HV-RAYLEIGH]                            both > 0
  [EXPLICIT-ADJOINT-CHECK] lines           every relative difference <= 1e-12
    (transpose identities of each step, half step, tangent test)
  forward E step lines                     |dE| > 0, also at zero control (the source is on)
  [EXPLICIT-SRC-GATE]                      printed once: with src_gate = 0 the residual at
                                           zero state and control vanished at every step
  [EXPLICIT-MASS] degree per set as listed in DEGREES, and every
  [EXPLICIT-MASS-CHECK] residual at most its printed bound (Chebyshev decks)
  [EXPLICIT-CURL] printed once, C_h with 1744 entries, 436 B and 440 E DOFs, probe
  <= 1e-12; forward |dE|, |dB| and the objective check within 1e-9 of the deck without
  the flag (exact B update decks)
  [EXPLICIT-FORMS] one line for the objective (E part and B part energy), one per
  regularization (none for fwe_pec_noreg) and one for the control transpose, each
  rel diff <= 1e-12
  every check line of fwe_pec_helper identical to fwe_pec
Two forward runs of flag check the end terms of the second-order split: flag_fwd, and
flag_fwd_split with the EM energy as an 'E part' and a 'B part' objective. The probe
must find the E part of 'E part' energy and that of 'B part' zero, and the J of the two
must agree to 1e-11 (the objective file holds 12 digits).
Twenty-one guard decks are fwe_pec with one input the explicit adjoint cannot handle; each
must exit nonzero within 300 s and print its message:
  guard_srcgate    the source not multiplied by src_gate
  guard_objective  an integrated-response objective
  guard_scalar     an active scalar parameter
  guard_masstol    consistent-mass solves at 'linear TOL: 1.0e-7'
  guard_belosmass  consistent-mass solves with Belos ('matrix free: false',
                   'use custom PCG: false')
  guard_rows       a regularizer Riesz map whose blocks leave out the control block
                   eblock-0_0_5
  guard_cheblump   the Chebyshev mass inverse with 'lump mass: true'
  guard_chebsparse the Chebyshev mass inverse with an assembled mass and the sparse
                   mass database
  guard_chebname   'mass inverse: chebyshev' in lower case
  guard_tetsparse  the sparsifying mass quadrature on tetrahedra
  guard_tetlump    'lump mass: true' on tetrahedra, with the sparsifying mass quadrature
                   off
  guard_curllump   'exact B update' with 'lump mass: true'
  guard_curlleap   'exact B update' with 'use leap frog: true' on B
  guard_curlmassw  'exact B update' with B mass weight 2 (the probe stops the run)
  guard_objfunc    an objective with the E[x] term of the EM energy only
  guard_objtime    the EM energy switched on at t = 50 fs
  guard_objdeg     the EM energy plus a quartic term in E[x]
  guard_regfunc    an l2reg with the x component only
  guard_ctrlalias  the control current of eblock-0_0_5 through helper functions
  guard_ctrlhelper the control current of eblock-0_0_3 and eblock-0_0_5 through helper
                   functions
  guard_wfreq      'write frequency: 5' in Postprocess
The objective is quadratic in the control, so the secant identity checks hessVec
exactly; the finite-difference Hessian-vector table and the Hessian symmetry check are
left to the longer version of this test in
sandbox/testCases/optimization_checks/maxwell/explicit_split_adjoint_checks.
The state is about 1% of the gradient check's directional derivative (the rest is the
regularization), so that check resolves the state gradient to about 1e-6; the
[EXPLICIT-ADJOINT-CHECK] tangent test checks it to 1e-12, and the gradient check of
fwe_pec_noreg, which sees the state alone, to 1e-11. '''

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

def bar(text, grad_tol=1e-8, nreg=2):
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
  m = one('GRAD-CHECK', r'\[GRAD-CHECK\] best rel_err = ' + NUM + r'\s+at h = ' + NUM, grad_tol)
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
  obj = re.findall(r"\[EXPLICIT-FORMS\] objective '[^']*': E part energy, rel diff " + NUM +
                   r"; B part energy, rel diff " + NUM, text)
  reg = re.findall(r"\[EXPLICIT-FORMS\] regularization '[^']*': rel diff " + NUM, text)
  ctl = re.findall(r"\[EXPLICIT-FORMS\] control transpose: rel diff " + NUM, text)
  if (len(obj), len(reg), len(ctl), text.count('[EXPLICIT-FORMS]')) != (1, nreg, 1, 2 + nreg):
    fails.append('[EXPLICIT-FORMS] lines: %d objective, %d regularization, %d control, %d in all; '
                 'expected 1, %d, 1' % (len(obj), len(reg), len(ctl), text.count('[EXPLICIT-FORMS]'), nreg))
  forms = [fl(v) for t in obj for v in t] + [fl(v) for v in reg + ctl]
  if not all(v <= 1e-12 for v in forms):
    fails.append('[EXPLICIT-FORMS] rel diff %s > 1e-12' % [v for v in forms if not v <= 1e-12])
  info['forms worst'] = max(forms) if forms else float('nan')
  return fails, info

DEGREES = {'fwe_pec_cheb': {'Eeqn': 1, 'Beqn': 13}, 'flag_cheb4': {'Eeqn': 4, 'Beqn': 4},
           'fwe_pec_curlcheb': {'Eeqn': 1}}

def cheb_checks(name, text):
  """Chebyshev decks: the degree per set, and every [EXPLICIT-MASS-CHECK] residual within its printed bound."""
  fails = []
  deg = {m.group(1): int(m.group(2)) for m in
         re.finditer(r'\[EXPLICIT-MASS\] Chebyshev mass inverse on set (\w+): .*degree (\d+)', text)}
  if deg != DEGREES[name]:
    fails.append('degrees %s, expected %s' % (deg, DEGREES[name]))
  seen = set()
  for m in re.finditer(r'\[EXPLICIT-MASS-CHECK\] set (\w+): .* = ' + NUM + r'\s+bound ' + NUM, text):
    seen.add(m.group(1))
    if not fl(m.group(2)) <= fl(m.group(3))*(1 + 1e-6):   # both printed to 10 digits
      fails.append('mass check %s: %s > bound %s' % (m.group(1), m.group(2), m.group(3)))
  if seen != set(DEGREES[name]):
    fails.append('[EXPLICIT-MASS-CHECK] lines for %s, expected %s' % (sorted(seen), sorted(DEGREES[name])))
  return fails

CURL_LINE = re.compile(r'\[EXPLICIT-CURL\] exact B update: C_h has (\d+) entries for (\d+) B and (\d+) E DOFs; '
                       r'\|r_B \+ M_B C_h E\| / \|r_B\| = ' + NUM)
FWD = re.compile(r'\[EXPLICIT-ADJOINT-CHECK\] (?:forward E step .*\|dE\| = |forward B step .*\|dB\| = |objective grad : )' + NUM)
CURL_REF = {'fwe_pec_curl': 'fwe_pec', 'flag_curl': 'flag', 'fwe_pec_curlcheb': 'fwe_pec'}

def curl_checks(name, text):
  """Exact B update decks: one probe line for the slab's C_h, and the forward of the reference deck."""
  fails = []
  lines = CURL_LINE.findall(text)
  if len(lines) != 1:
    fails.append('%d [EXPLICIT-CURL] lines, expected 1' % len(lines))
  else:
    nnz, nb, ne, rel = lines[0]
    if (int(nnz), int(nb), int(ne)) != (1744, 436, 440):
      fails.append('C_h has %s entries for %s B and %s E DOFs, expected 1744, 436, 440' % (nnz, nb, ne))
    if not fl(rel) <= 1e-12:
      fails.append('probe %s > 1e-12' % rel)
  if 'curl transp.' not in text or 'M_B^-1 symm.' in text:
    fails.append('expected the curl transp. line in place of M_B^-1 symm.')
  a = [fl(v) for v in FWD.findall(open('mrhyde_%s.log' % CURL_REF[name], errors='replace').read())]
  b = [fl(v) for v in FWD.findall(text)]
  if not a or len(a) != len(b):
    fails.append('forward values: %d in %s, %d here, expected the same nonzero count' % (len(a), CURL_REF[name], len(b)))
  else:
    fails += ['forward value %.10e vs %.10e in %s' % (y, x, CURL_REF[name]) for x, y in zip(a, b)
              if not abs(x - y) <= 1e-9 * abs(x)]
  return fails

CHECK = re.compile(r'^\[|^ +-?[0-9]\.[0-9]+e[-+][0-9]+ +(-?[0-9]|nan)')
SAME_AS = {'fwe_pec_helper': 'fwe_pec'}

def same_checks(name, text):
  """Every check line identical to the reference deck's."""
  ref = [l for l in open('mrhyde_%s.log' % SAME_AS[name], errors='replace').read().splitlines() if CHECK.search(l)]
  chk = [l for l in text.splitlines() if CHECK.search(l)]
  if not ref or chk != ref:
    return ['%d check lines, %d differ from %s' % (len(chk), sum(a != b for a, b in zip(chk, ref)) +
                                                    abs(len(chk) - len(ref)), SAME_AS[name])]
  return []

GRAD_TOL = {'fwe_pec_noreg': 1e-11}
NREG = {'fwe_pec_noreg': 0}
sh('rm -f riesz.mm obj_flag_fwd.dat obj_flag_fwd_split.dat')
for name in ('flag', 'fwe_pec', 'fwe_natural', 'fwe_pec_rows', 'fwe_pec_rows_wide',
             'fwe_pec_toplevel', 'fwe_pec_p', 'fwe_pec_noreg', 'fwe_pec_lumped', 'fwe_pec_cheb', 'flag_cheb4',
             'fwe_pec_curl', 'flag_curl', 'fwe_pec_curlcheb', 'fwe_pec_helper'):
  log = 'mrhyde_%s.log' % name
  rc = sh('mpiexec -n 4 ../../mrhyde input_%s.yaml > %s 2>&1' % (name, log))
  text = open(log, errors='replace').read()
  fails, info = bar(text, GRAD_TOL.get(name, 1e-8), NREG.get(name, 2))
  if name in DEGREES:
    fails += cheb_checks(name, text)
  if name in CURL_REF:
    fails += curl_checks(name, text)
  if name in SAME_AS:
    fails += same_checks(name, text)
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

FORMS = {'flag_fwd': {'EM Energy': 'energy'}, 'flag_fwd_split': {'E part': 'energy', 'B part': 'zero'}}
J = {}
for name in ('flag_fwd', 'flag_fwd_split'):
  log = 'mrhyde_%s.log' % name
  rc = sh('mpiexec -n 4 ../../mrhyde input_%s.yaml > %s 2>&1' % (name, log))
  text = open(log, errors='replace').read()
  parts = {m.group(1): (m.group(2), fl(m.group(3)) if m.group(3) else 0.0) for m in
           re.finditer(r"\[EXPLICIT-FORMS\] objective '([^']*)': E part (\w+)(?:, rel diff " + NUM + r")?$", text, re.M)}
  fails = [] if rc == 0 else ['exit %d' % rc]
  if {k: v[0] for k, v in parts.items()} != FORMS[name] or text.count('[EXPLICIT-FORMS]') != len(FORMS[name]):
    fails.append('[EXPLICIT-FORMS] E parts %s, expected %s' % (parts, FORMS[name]))
  fails += ['%s rel diff %.2e > 1e-12' % (k, v[1]) for k, v in parts.items() if not v[1] <= 1e-12]
  J[name] = fl(open('obj_%s.dat' % name).read()) if os.path.exists('obj_%s.dat' % name) else float('nan')
  if name == 'flag_fwd_split' and not (J['flag_fwd'] != 0 and abs(J[name] - J['flag_fwd']) <= 1e-11 * abs(J['flag_fwd'])):
    fails.append('J = %.12e, flag_fwd J = %.12e' % (J[name], J['flag_fwd']))
  print('%s  %-14s J %.12e' % ('pass' if not fails else 'FAIL', name, J[name]))
  for f in fails:
    print('      ' + f)
  if fails:
    status += 1

GUARDS = [
  ('guard_srcgate', 'with src_gate = 0 the residual of physics set Eeqn at zero state and control is not zero'),
  ('guard_objective', "type 'integrated control' (the EM energy) for every objective with a nonzero weight, "
                      "but 'Ex response' has type 'integrated response'"),
  ('guard_scalar', 'no active scalar parameters (the sweep gives them no gradient), found 1'),
  ('guard_masstol', "'Solver: linear TOL' <= 1e-12 for the consistent-mass solves, got 1e-07"),
  ('guard_belosmass', "'Solver: use custom PCG: true', 'Solver: matrix free: true' or 'Solver: lump mass: true'"),
  ('guard_rows', "the explicit split adjoint's gradient is nonzero on these other blocks; list them in "
                 "'Postprocess: Objective functions: RegObj: blocks'"),
  ('guard_cheblump', "'Solver: mass inverse: Chebyshev' needs 'Solver: lump mass: false'"),
  ('guard_chebsparse', "'Solver: mass inverse: Chebyshev' with 'Solver: matrix free: false' needs "
                       "'Solver: sparse mass format: false' or 'Solver: use mass database: false'"),
  ('guard_chebname', "'Solver: mass inverse' must be 'solve' or 'Chebyshev', got 'chebyshev'"),
  ('guard_tetsparse', "'Solver: use sparsifying mass quadrature: true' needs hexahedral elements in 3D "
                      "(it integrates the mass with a tensor Gauss-Lobatto rule), but block eblock-0_0_0 has "
                      "Tetrahedron_4 elements; set it to false."),
  ('guard_tetlump', "'Solver: lump mass: true' with 'fully explicit: true' needs hexahedral elements in 3D "
                    "(the row-sum lumped edge mass is not consistent on other cells), but block eblock-0_0_0 has "
                    "Tetrahedron_4 elements; use 'use custom PCG: true' or 'matrix free: true' instead."),
  ('guard_curllump', "'Solver: lump mass: false' (the exact update replaces the consistent-mass solve of B)"),
  ('guard_curlleap', "the module maxwell alone in physics set Beqn, without 'use leap frog', on block eblock-0_0_0"),
  ('guard_curlmassw', "Error: 'Solver: exact B update' needs M_B C_h E = -r_B(E, B), but at a random (E, B)"),
  ('guard_objfunc', "the EM energy 0.5*permittivity*|E|^2 + 0.5/permeability*|B|^2 as the function of every objective "
                    "with a nonzero weight (the adjoint differentiates this form, not the function), but at a random "
                    "(E, B) 'EM Energy' differs from it by"),
  ('guard_objtime', "objectives that read only E[x/y/z], B[x/y/z], x, y, z and constants, but 'EM Energy' reads 't'"),
  ('guard_objdeg', "objectives at most quadratic in E and in B with no product of E and B, but 'EM Energy' has "
                   "degree 4 in E"),
  ('guard_regfunc', "l2reg = 0.5*|ctrl_current|^2 and curlreg = 0.5*|curl(ctrl_current)|^2 (the adjoint reads the "
                    "name, not the function), but at a random ctrl_current 'RegObj/l2reg' differs from it by"),
  ('guard_ctrlalias', "'current x/y/z' = curl(ctrl_current)[x/y/z] written in 'current x/y/z' itself on every control "
                      "block, but at a random (E, ctrl_current) the control transpose and the residual differ by"),
  ('guard_ctrlhelper', "'current x/y/z' = curl(ctrl_current)[x/y/z] written in 'current x/y/z' itself on every control "
                       "block, but no block's 'current x/y/z' names ctrl_current"),
  ('guard_wfreq', "the objective recorded at every time step, but in Postprocess write frequency = 5"),
]
for name, msg in GUARDS:
  log = 'mrhyde_%s.log' % name
  rc = run('mpiexec -n 4 ../../mrhyde input_%s.yaml > %s 2>&1' % (name, log), 300)
  found = expect_error(log, msg)
  ok = rc not in (0, RUN_TIMEOUT) and found
  print('%s  %s: exit %d, message %s' % ('pass' if ok else 'FAIL', name, rc, 'found' if found else 'missing'))
  if not ok:
    status += 1

if its.opts.clean and not status:
  status += its.call('rm -f mrhyde_*.log riesz.mm obj_flag_fwd.dat obj_flag_fwd_split.dat')

# ==============================================================================
if status == 0: print('Success.')
else:           print('Failure.')
sys.exit(status)
