#!/usr/bin/env python3
#-------------------------------------------------------------------------------

import sys, os, glob, shutil
sys.path.append("../../scripts")
from mrhyde_test_support import *
sys.path.append("../../../scripts/data_processing")
from parse_log import (trajectory_sweeps, trajectory_events, rol_block, rol_without_sections, trust_region_rows,
                       rol_initial_value, gradient_check_fd_column)

# ==============================================================================
# Parsing input

desc = ''' Trajectory checkpointing under ROL2 on the 1D Maxwell control problem of
../checkpointing (2 ranks): the gradient and Hessian-vector checks and one
trust-region step must print the stored run's lines, with the state and the
tangent of the exact hessVec checkpointed in RAM, with only the tangent
checkpointed, and with both on disk. Every reverse sweep must re-solve what the
decision of its own forward sweep predicted, and no forward sweep may begin while
the other kind's checkpointed store still holds the slots. '''

its = mrhyde_test_support(desc)

root = 'mrhyde'
NP = 2
N = 20                      # 'number of steps' in ../checkpointing/input_grad.yaml
DISK = 'ckpt_disk'

#TESTING active
#TESTING -n 2
#TESTING -k maxwell,optimization,hessvec,checkpointing,direct

# ==============================================================================
status = 0
generated = []

if its.opts.preprocess:
  status += its.call('echo "  No preprocessing, yet."')

def variant(src, dst, edits):
  text = open(src).read()
  for old, new in edits:
    if text.count(old) != 1:
      raise RuntimeError('%s: expected one %r' % (src, old))
    text = text.replace(old, new)
  open(dst, 'w').write(text)
  generated.append(dst)
  return dst

if os.path.isdir(DISK):
  shutil.rmtree(DISK)
os.mkdir(DISK)

# its.call exits the script when mpiexec returns nonzero.
def run(deck, log):
  its.call('mpiexec -n %d ../../mrhyde %s > %s 2>&1' % (NP, deck, log))
  its.clean_log(log)   # advisory filter; its sed call returns nonzero on BSD
  return open(log, errors='replace').read().splitlines()

def report(ok, what):
  print('%s  %s' % ('pass' if ok else 'FAIL', what))
  return 0 if ok else 1

# Revolve's forward-step count t(N, c) (Griewank and Walther, Algorithm 799).
def revolve_t(n, c):
  r, reach = 0, 1.0
  while reach < n:
    r += 1
    reach = reach * (r + c) / r
  return r * n - int(round(reach * r / (c + 1.0)))

def check_sweeps(name, lines, kinds, mode, resolves=None, disk=None, steps=N):
  pairs = trajectory_sweeps(lines)
  bad = [(c, s) for c, s in pairs
         if c is None or c['mode'] != mode or s['mode'] != mode or s['steps'] != steps or s['stored'] != 0
         or s['resolves'] != s['predicted'] or s['resolves'] != c['predicted']
         or (resolves is not None and s['resolves'] != resolves)
         or (disk is not None and (s['disk_slots'], s['disk_writes'], s['disk_reads']) != disk)]
  ok = len(pairs) > 0 and not bad and set(s['kind'] for c, s in pairs) == set(kinds)
  return report(ok, '%s: %d reverse sweeps (%s) in mode %s, %sre-solves = the decision\'s prediction%s,'
                ' no stored states%s'
                % (name, len(pairs), ', '.join(sorted(set(s['kind'] for c, s in pairs))), mode,
                   '' if disk is None else '(disk slots, writes, reads) = %s, ' % (disk,),
                   '' if resolves is None else ' = %d' % resolves, '' if not bad else '; first bad: %r' % (bad[0],)))

# No forward sweep may begin while the other kind's checkpointed store holds the slots: a checkpointed state is
# released before each tangent forward sweep and a checkpointed tangent before each state forward sweep.
def check_releases(name, lines, kinds):
  held, count, bad = set(), dict((k, 0) for k in kinds), []
  for event, kind, _ in trajectory_events(lines):
    if event == 'choice' and held - set([kind]):
      bad.append('%s forward sweep began while %s held the slots' % (kind, ', '.join(sorted(held - set([kind])))))
    if event == 'choice':
      held.add(kind)
    if event == 'release' and kind not in held:
      bad.append('%s release with nothing recorded' % kind)
    if event == 'release':
      held.discard(kind)
      count[kind] = count.get(kind, 0) + 1
  ok = not bad and all(count[k] > 0 for k in kinds)
  return report(ok, '%s: releases %s, no forward sweep while the other kind held the slots%s'
                % (name, ', '.join('%s %d' % (k, count[k]) for k in sorted(count)),
                   '' if not bad else '; first: ' + bad[0]))

def check_disk_empty(name):
  left = os.listdir(DISK)
  return report(not left, '%s: trajectory files removed (%d left in %s)' % (name, len(left), DISK))

# ------------------------------------------------------------------------------
# ROL2 checks and one trust-region step: exactly the stored run's ROL lines.

stored = rol_block(run('input_rol.yaml', 'mrhyde_rol_stored.log'))
tr_ref = trust_region_rows(stored)
status += report(len(tr_ref) == 1 and tr_ref[0]['iterCG'] > 1, 'stored trust-region step ran (%s CG iterations)'
                 % (tr_ref[0]['iterCG'] if tr_ref else 'no'))

def j_ratio(block):
  j0 = rol_initial_value(block)
  tr = trust_region_rows(block)
  return tr[0]['value'] / j0 if (tr and j0) else float('nan')

# The later variants skip the Hessian checks the first one compares; the algebraic check draws its directions after
# the others, so it goes too.
ROL_BLOCK = '      type: revolve\n      number of checkpoints: 3\n      apply to: both\n'
NO_HESS_CHECKS = [('        Do exact hessvec check: true\n', '        Do exact hessvec check: false\n'),
                  ('        Do algebraic hessvec check: true\n', '        Do algebraic hessvec check: false\n')]
HESS_SECTIONS = ('Hessian-vector check', 'Hessian symmetry check', 'Algebraic Hessian-vector checks')
rol_cases = [('both', ROL_BLOCK, ['state', 'tangent'], 'revolve', revolve_t(N, 3) - (N - 1)),
             # the state stays in SolutionStorage, as in the stored run
             ('hessian', ROL_BLOCK.replace('both', 'hessian'), ['tangent'], 'revolve', revolve_t(N, 3) - (N - 1)),
             ('disk', '      type: disk\n      disk directory: %s\n      apply to: both\n' % DISK,
              ['state', 'tangent'], 'disk', 0)]
for name, block, kinds, mode, resolves in rol_cases:
  deck, want = 'input_rol_ckpt.yaml', stored
  if block != ROL_BLOCK:
    deck = variant('input_rol_ckpt.yaml', 'input_rol_%s.yaml' % name, [(ROL_BLOCK, block)] + NO_HESS_CHECKS)
    want = rol_without_sections(stored, HESS_SECTIONS)
  lines = run(deck, 'mrhyde_rol_%s.log' % name)
  rol = [l for l in rol_block(lines) if not l.startswith('**** Trajectory checkpointing')]
  diff = [i for i, (x, y) in enumerate(zip(want, rol)) if x != y]
  status += report(len(want) > 0 and len(rol) == len(want) and not diff,
                   '%s: the %d ROL lines of the stored run, unchanged%s'
                   % (name, len(want), '' if not diff else '; first difference: %r' % rol[diff[0]]))
  tr = trust_region_rows(rol)
  if tr and tr_ref:
    status += report(tr[0]['iterCG'] == tr_ref[0]['iterCG'] and j_ratio(rol) == j_ratio(stored),
                     '%s: %d CG iterations, J1/J0 = %.6e (stored %d, %.6e)'
                     % (name, tr[0]['iterCG'], j_ratio(rol), tr_ref[0]['iterCG'], j_ratio(stored)))
  else:
    status += report(False, '%s: no trust-region row' % name)
  fd, fd_ref = gradient_check_fd_column(rol), gradient_check_fd_column(stored)
  status += report(len(fd_ref) > 0 and fd == fd_ref,
                   '%s: gradient-check FD column (%d values) equal to stored' % (name, len(fd)))
  status += check_sweeps('ROL ' + name, lines, kinds, mode, resolves, (N, N, N - 1) if mode == 'disk' else None)
  status += check_releases('ROL ' + name, lines, kinds)
  if mode == 'disk':
    status += check_disk_empty('ROL ' + name)

# ------------------------------------------------------------------------------
if status == 0:
  for f in generated:
    os.remove(f)
  shutil.rmtree(DISK)

if its.opts.clean and not status:
  for f in glob.glob('mrhyde_*.log'):
    os.remove(f)

# ==============================================================================
if status == 0: print('Success.')
else:           print('Failure.')
sys.exit(status)
