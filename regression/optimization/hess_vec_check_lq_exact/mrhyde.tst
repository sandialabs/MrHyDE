#!/usr/bin/env python3
#-------------------------------------------------------------------------------

import sys, os
sys.path.append("../../scripts")
from mrhyde_test_support import *

# ==============================================================================
# Parsing input

desc = ''' LQ Hessian-vector checks for a small transient Maxwell E-B control
case using the exact HessVec path. Asserts on [HV-*] and Hessian symmetry. '''

its = mrhyde_test_support(desc)

its.opts.verbose = True

root = 'mrhyde'

#TESTING active
#TESTING -n 3
#TESTING -k maxwell,optimization,hessvec,lq

# ==============================================================================
status = 0

if its.opts.preprocess:
  status += its.call('echo "  No preprocessing, yet."')

status += its.call('mpiexec -n 3 ../../mrhyde >& mrhyde.log')
status += its.clean_log()

# Hessian symmetry relative error.
def _hess_sym_rel_err(text):
  m = re.search(r'Hessian symmetry check.*?\n.*?abs error\s*\n\s*'
                r'([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)',
                text, re.DOTALL)
  if m is None:
    return None
  try:
    a, b, err = float(m.group(1)), float(m.group(2)), float(m.group(3))
    ref = max(abs(a), abs(b), 1.0e-300)
    return err / ref
  except ValueError:
    return None

# Minimum Rayleigh value from both directions.
def _rayleigh_min(text):
  m = re.search(r'\[HV-RAYLEIGH\].*?<v1, H v1>\s*=\s*([-+0-9.eE]+).*?'
                r'<v2, H v2>\s*=\s*([-+0-9.eE]+)', text)
  if m is None:
    return None
  try:
    return min(float(m.group(1)), float(m.group(2)))
  except ValueError:
    return None

# Parse "relative =" scalar for a tag.
def _second_scalar(tag):
  def _e(text):
    m = re.search(re.escape(tag) + r'.*?relative\s*=\s*([-+0-9.eE]+)', text)
    if m is None:
      return None
    try:
      return float(m.group(1))
    except ValueError:
      return None
  return _e

checks = [
  # Exact-path homogeneity.
  ('[HV-ZERO] || H*0 || == 0',
   pred_scalar_lt('[HV-ZERO] || H*0 || =', 1.0e-30)),

  # Linearity of v -> H v.
  ('[HV-BILINEARITY] relative < 1e-10',
   pred_scalar_lt('[HV-BILINEARITY]', 1.0e-10, extractor=_second_scalar('[HV-BILINEARITY]'))),

  # Convex LQ: reduced Hessian is PSD.
  ('[HV-RAYLEIGH] min(<vi, H vi>) > 0',
   pred_scalar_gt('[HV-RAYLEIGH]', 0.0, extractor=_rayleigh_min)),

  # Secant identity for LQ.
  ('[SECANT-IDENTITY] relative < 1e-12',
   pred_scalar_lt('[SECANT-IDENTITY]', 1.0e-12, extractor=_second_scalar('[SECANT-IDENTITY]'))),

  # Discrete transpose symmetry check.
  ('Hessian symmetry relative < 1e-10',
   pred_scalar_lt('Hessian symmetry', 1.0e-10, extractor=_hess_sym_rel_err)),

  ('ROL terminates at Iteration Limit',
   pred_contains('Iteration Limit Exceeded')),
]

status += check_predicates('mrhyde.log', checks, verbose=True)

# Same deck with the source not wrapped in src_gate: the exact path must stop.
status += its.call('mpiexec -n 3 ../../mrhyde input_nogate.yaml >& mrhyde_nogate.log', ignore_status=True)
nogate_checks = [
  ('[HESSIAN] reports the exact path',
   pred_contains('[HESSIAN] exact: tangent sweeps with src_gate = 0')),
  ('ungated source stops the run',
   pred_contains('but no expression in the input uses it')),
  ('no ROL iterations after the stop',
   lambda text: ('Iteration Limit Exceeded' not in text, 'stopped before ROL iterated')),
]
status += check_predicates('mrhyde_nogate.log', nogate_checks, verbose=True)

if its.opts.clean and not status:
  status += its.call('rm -f mrhyde.log mrhyde_nogate.log')

# ==============================================================================
if status == 0: print('Success.')
else:           print('Failure.')
sys.exit(status)
