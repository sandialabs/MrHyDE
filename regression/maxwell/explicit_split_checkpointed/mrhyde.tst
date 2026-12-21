#!/usr/bin/env python3
#-------------------------------------------------------------------------------

import sys, os, re, glob
sys.path.append("../../scripts")
from mrhyde_test_support import *
sys.path.append("../../../scripts/data_processing")
from parse_log import trajectory_sweeps
import subprocess as sp

def sh(cmd):
  """Run a shell command and return its exit status (its.call always returns 0)."""
  print('---> ' + cmd)
  sys.stdout.flush()
  return sp.call(cmd, shell=True)

# ==============================================================================

desc = ''' Trajectory checkpointing in the explicit E/B split adjoint. The same ROL2
gradient, hessVec and secant checks run with stored forward states, with 1, 3 and 10
Revolve checkpoints through 'Analysis: forward state recovery type: checkpointing', and
through 'Solver: Trajectory checkpointing' with 'apply to: gradient' and 'hessian' and with 'type: auto'
(second-order split, 25 steps, 4 ranks). Pass:
  1. every check line printed by ROL is identical to the stored run, character for character
     (the source in the middle block is on, and the stored run prints the
     [EXPLICIT-SRC-GATE] line once, so the checkpointed runs must too);
  2. the forward sweep is Revolve's first sweep, so each reverse sweep re-solves
     p(25, c) - 24 steps (276, 41 and 14 for 1, 3 and 10 checkpoints; 0 when auto keeps
     every state) and leaves no state of a checkpointed kind in storage;
  3. a gradient with 3 checkpoints writes the stored run's gradient files, byte for byte;
  4. 'explicit adjoint operator check' runs under 'apply to: hessian' and stops the run
     under the older spelling, which checkpoints both kinds;
  5. 'disk directory' stops the run, since E and B are two physics sets;
  6. with 'exact B update', the Chebyshev mass inverse and 'type: auto' the run finishes,
     and each reverse sweep re-solves what its forward sweep predicted (its check lines are not compared).
The longer version (100 steps, with the finite-difference Hessian-vector table) is in
sandbox/testCases/optimization_checks/maxwell/explicit_split_checkpointed. '''

its = mrhyde_test_support(desc)
its.opts.verbose = True

#TESTING active
#TESTING -n 4
#TESTING -k maxwell,explicit,leapfrog,adjoint,checkpointing,optimization,HCURL,HDIV

# ==============================================================================
status = 0
STEPS = 25
REVOLVE_MIN = {1: 276, 3: 41, 10: 14}   # re-solves per reverse sweep for 25 recorded steps
CHECK = re.compile(r'^\[|^ +-?[0-9]\.[0-9]+e[-+][0-9]+ +(-?[0-9]|nan)')

def run(name):
  log = 'mrhyde_%s.log' % name
  rc = sh('mpiexec -n 4 ../../mrhyde input_%s.yaml > %s 2>&1' % (name, log))
  return rc, open(log, errors='replace').read()

rc, text = run('stored')
ref = [l for l in text.splitlines() if CHECK.search(l)]
ngate = text.count('[EXPLICIT-SRC-GATE] residual at zero state and control is 0')
ok = rc == 0 and len(ref) > 10 and not trajectory_sweeps(text.splitlines()) and ngate == 1
print('%s  stored: exit %d, %d check lines, %d src_gate check lines' % ('pass' if ok else 'FAIL', rc, len(ref), ngate))
if not ok:
  status += 1

def checkpointed(name, kinds, mode, checkpoints, resolves):
  rc, text = run(name)
  msgs = []
  if rc != 0:
    msgs.append('exit %d' % rc)
  chk = [l for l in text.splitlines() if CHECK.search(l)]
  if chk != ref:
    ndiff = sum(1 for a, b in zip(chk, ref) if a != b) + abs(len(chk) - len(ref))
    msgs.append('%d of %d check lines differ from stored' % (ndiff, len(ref)))
  sweeps = trajectory_sweeps(text.splitlines())
  got = sorted(set(s['kind'] for ch, s in sweeps))
  if got != sorted(kinds):
    msgs.append('reverse sweeps of kinds %s, expected %s' % (got, sorted(kinds)))
  for ch, s in sweeps:
    if s['steps'] != STEPS or s['mode'] != mode or s['stored'] != 0 or checkpoints not in (None, s['checkpoints']):
      msgs.append('%s sweep: steps %d, mode %s, checkpoints %d, stored %d'
                  % (s['kind'], s['steps'], s['mode'], s['checkpoints'], s['stored']))
    if ch is None or not (s['resolves'] == s['predicted'] == ch['predicted'] == resolves):
      msgs.append('%s sweep: re-solves %d, predicted %d, expected %d' % (s['kind'], s['resolves'], s['predicted'], resolves))
  print('%s  %s: %d check lines, %d reverse sweeps (%s)' % ('pass' if not msgs else 'FAIL', name, len(chk), len(sweeps),
        ', '.join(sorted(set('%s re-solves %d' % (s['kind'], s['resolves']) for ch, s in sweeps)))))
  for m in msgs:
    print('      ' + m)
  return 1 if msgs else 0

for c in (1, 3, 10):
  status += checkpointed('c%d' % c, ['state', 'tangent'], 'revolve', c, REVOLVE_MIN[c])
# one kind checkpointed, the other stored: only the checkpointed kind's sweeps report
status += checkpointed('gradient', ['state'], 'revolve', 3, REVOLVE_MIN[3])
status += checkpointed('hessian', ['tangent'], 'revolve', 3, REVOLVE_MIN[3])
# a deck budget far above this run keeps every state in RAM
status += checkpointed('auto', ['state', 'tangent'], 'none', None, 0)

# the settings for a large run change the mass inverse and the B update, so the check rows are not compared with the stored run's
rc, text = run('hpc')
sweeps = trajectory_sweeps(text.splitlines())
ok = rc == 0 and len(sweeps) > 0 and all(ch is not None and s['resolves'] == s['predicted'] == ch['predicted']
                                         for ch, s in sweeps)
print('%s  hpc: exit %d, %d reverse sweeps, re-solves equal to the prediction' % ('pass' if ok else 'FAIL', rc, len(sweeps)))
if not ok:
  status += 1

def field_files(prefix):
  return sorted(glob.glob(prefix + '.field.*.mm'), key=lambda f: int(f.split('.')[-2]))

# Outputs of an earlier failed run must not stand in for a run that writes none.
for f in glob.glob('grad_*.field.*.mm'):
  os.remove(f)
rc_s, _ = run('grad_stored')
rc_c, _ = run('grad_c3')
a, b = field_files('grad_stored'), field_files('grad_c3')
ok = rc_s == 0 and rc_c == 0 and len(a) == STEPS and len(b) == len(a) and \
     all(open(x, 'rb').read() == open(y, 'rb').read() for x, y in zip(a, b))
print('%s  grad_c3: %d gradient slabs, %d stored, bitwise equal' % ('pass' if ok else 'FAIL', len(b), len(a)))
if not ok:
  status += 1

rc, text = run('hessian_opcheck')
nop = text.count('[EXPLICIT-ADJOINT-CHECK] C = K^T')
ok = rc == 0 and nop > 0
print('%s  hessian_opcheck: exit %d, %d operator checks' % ('pass' if ok else 'FAIL', rc, nop))
if not ok:
  status += 1

GUARDS = [('guard_opcheck', "'explicit adjoint operator check' reads the stored forward states"),
          ('guard_disk', "'disk directory' supports one physics set, not 2")]
for name, msg in GUARDS:
  rc, text = run(name)
  ok = rc != 0 and msg in text
  print('%s  %s: exit %d, message %s' % ('pass' if ok else 'FAIL', name, rc, 'found' if msg in text else 'missing'))
  if not ok:
    status += 1

if not status:
  for f in glob.glob('grad_*.field.*.mm'):
    os.remove(f)

if its.opts.clean and not status:
  status += its.call('rm -f mrhyde_*.log')

# ==============================================================================
if status == 0: print('Success.')
else:           print('Failure.')
sys.exit(status)
