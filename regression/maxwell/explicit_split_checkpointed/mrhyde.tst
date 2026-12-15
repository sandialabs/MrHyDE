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

desc = ''' Revolve checkpointing in the explicit E/B split adjoint
(forward state recovery type: checkpointing). The same ROL2 gradient, hessVec and secant
checks run with stored forward states and with 1, 3 and 10 checkpoints (second-order
split, 25 steps, 4 ranks). Pass:
  1. every check line printed by ROL is identical to the stored run, character for character
     (the source in the middle block is on, and the stored run prints the
     [EXPLICIT-SRC-GATE] line once, so the checkpointed runs must too);
  2. each [EXPLICIT-CHECKPOINT] line recomputes exactly the Revolve minimum number of steps
     (325, 90 and 63 for 1, 3 and 10 checkpoints) and leaves no E or B state in storage;
  3. checkpointing together with 'explicit adjoint operator check' stops with its message.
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
REVOLVE_MIN = {1: 325, 3: 90, 10: 63}   # recomputed steps per sweep for 25 steps
CHECK = re.compile(r'^\[(?!EXPLICIT-CHECKPOINT)|^ +-?[0-9]\.[0-9]+e[-+][0-9]+ +(-?[0-9]|nan)')
CKPT = re.compile(r'\[EXPLICIT-CHECKPOINT\] (\w+) states: steps (\d+), checkpoints (\d+), steps recomputed (\d+) '
                  r'\(Revolve minimum (\d+)\), states in storage (\d+) E, (\d+) B')

def run(name):
  log = 'mrhyde_%s.log' % name
  rc = sh('mpiexec -n 4 ../../mrhyde input_%s.yaml > %s 2>&1' % (name, log))
  return rc, open(log, errors='replace').read()

rc, text = run('stored')
ref = [l for l in text.splitlines() if CHECK.search(l)]
ngate = text.count('[EXPLICIT-SRC-GATE] residual at zero state and control is 0')
ok = rc == 0 and len(ref) > 10 and not CKPT.search(text) and ngate == 1
print('%s  stored: exit %d, %d check lines, %d src_gate check lines' % ('pass' if ok else 'FAIL', rc, len(ref), ngate))
if not ok:
  status += 1

for c in (1, 3, 10):
  rc, text = run('c%d' % c)
  msgs = []
  if rc != 0:
    msgs.append('exit %d' % rc)
  chk = [l for l in text.splitlines() if CHECK.search(l)]
  if chk != ref:
    ndiff = sum(1 for a, b in zip(chk, ref) if a != b) + abs(len(chk) - len(ref))
    msgs.append('%d of %d check lines differ from stored' % (ndiff, len(ref)))
  sweeps = CKPT.findall(text)
  if not sweeps:
    msgs.append('no [EXPLICIT-CHECKPOINT] line')
  for kind, steps, cc, rec, mn, se, sb in sweeps:
    if int(steps) != STEPS or int(cc) != c:
      msgs.append('%s sweep: steps %s, checkpoints %s' % (kind, steps, cc))
    if rec != mn or int(mn) != REVOLVE_MIN[c]:
      msgs.append('%s sweep: recomputed %s, Revolve minimum printed %s, expected %d' % (kind, rec, mn, REVOLVE_MIN[c]))
    if int(se) or int(sb):
      msgs.append('%s sweep: %s E and %s B states in storage' % (kind, se, sb))
  print('%s  c%d: %d check lines, %d sweeps (%s)' % ('pass' if not msgs else 'FAIL', c, len(chk), len(sweeps),
        ', '.join(sorted(set('%s recomputed %s' % (s[0], s[3]) for s in sweeps)))))
  for m in msgs:
    print('      ' + m)
  if msgs:
    status += 1

msg = "'explicit adjoint operator check' reads the stored forward states"
rc, text = run('guard_opcheck')
ok = rc != 0 and msg in text
print('%s  guard_opcheck: exit %d, message %s' % ('pass' if ok else 'FAIL', rc, 'found' if msg in text else 'missing'))
if not ok:
  status += 1

if its.opts.clean and not status:
  status += its.call('rm -f mrhyde_*.log')

# ==============================================================================
if status == 0: print('Success.')
else:           print('Failure.')
sys.exit(status)
