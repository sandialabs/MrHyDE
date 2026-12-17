#!/usr/bin/env python3
#-------------------------------------------------------------------------------

import sys, os
import subprocess as sp
import string
import shutil
sys.path.append("../../scripts")
from mrhyde_test_support import *
sys.path.append("../../../scripts/data_processing")
from parse_log import trajectory_summaries

# ==============================================================================
# Parsing input

desc = ''' Revolve checkpointed transient adjoint for the thermal problem.
       Checks that checkpointing gives the same gradient as storing the whole
       trajectory, at the cost Algorithm 799 predicts, without storing it,
       and that it refuses a forward pass whose time step was cut.
       '''

its = mrhyde_test_support(desc)

#-------------------------------------------------------------------------------
# Problem Parameters

root = 'mrhyde'
gradtol = 1.0e-12    # checkpointing recomputes, so the gradient should be exact
num_steps = 20       # must match "number of steps" in the input files
budgets = [2, 3, 5]  # checkpoint budgets to sweep

# These comments are for testing with the runtest.py utility.
#TESTING active
#TESTING -n 4
#TESTING -k thermal,transient,adjoint,checkpointing

# ==============================================================================
status = 0

# ------------------------------
if its.opts.preprocess:
  if its.opts.verbose != 'none': print('---> Preprocessing %s' % (root))
  status += its.call('echo "  No preprocessing, yet."')

# p(m,s) from Griewank & Walther, Algorithm 799 eq. (3): the fewest extra
# forward steps needed to reverse m steps with s checkpoints.
def min_extra_forward_steps(m, s):
  depth = 0
  reachable = 1.0
  while reachable < m:
    depth += 1
    reachable = reachable*(depth + s)/depth
  return depth*m - round(reachable*depth/(s + 1.0))

def read_gradient(filename):
  with open(filename) as f:
    return [float(v) for v in f.read().split()]

# ------------------------------
# Reference: store the whole trajectory.

status += its.call('mpiexec -n 4 ../../mrhyde input_stored.yaml')
reference = read_gradient('grad_stored.scalar.0.dat')

# ------------------------------
# Checkpointed runs must reproduce it exactly.

for budget in budgets:
  status += its.call('mpiexec -n 4 ../../mrhyde input_ckpt%d.yaml > ckpt%d.log' % (budget, budget))

  gradient = read_gradient('grad_ckpt%d.scalar.0.dat' % budget)

  if len(gradient) != len(reference):
    print('  Failure: gradient length differs at %d checkpoints.' % budget)
    status += 1
  else:
    for i in range(len(reference)):
      error = abs(gradient[i] - reference[i])
      scale = max(abs(reference[i]), 1.0)
      if error/scale > gradtol:
        print('  Failure: gradient differs at %d checkpoints (component %d, error %.3e).'
              % (budget, i, error/scale))
        status += 1

  # The forward sweep is the schedule's first sweep, so the reverse sweep re-solves
  # p(num_steps, budget) - (num_steps - 1) steps and keeps nothing in full storage.
  sweeps = trajectory_summaries(open('ckpt%d.log' % budget).read().splitlines())
  expected = min_extra_forward_steps(num_steps, budget) - (num_steps - 1)
  got = [(s['kind'], s['steps'], s['resolves'], s['predicted'], s['stored']) for s in sweeps]
  if got != [('state', num_steps, expected, expected, 0)]:
    print('  Failure: %d checkpoints: sweeps %s, expected one state sweep of %d steps, %d re-solves, none stored.'
          % (budget, got, num_steps, expected))
    status += 1

# ------------------------------
# A cut forward step must stop the checkpointed adjoint on every rank.

msg = 'checkpointed adjoints require a fixed time step (no time step cuts)'
rc = run('mpiexec -n 4 ../../mrhyde input_guard_cut.yaml > ckpt_guard_cut.log 2>&1', 300)
found = expect_error('ckpt_guard_cut.log', msg)
if rc in (0, RUN_TIMEOUT) or not found:
  print('  Failure: input_guard_cut.yaml exited with %d, message %s.' % (rc, 'found' if found else 'missing'))
  status += 1

if status == 0:
  its.call('rm -rf *.dat ckpt*.log')

# ------------------------------
if its.opts.graphics and not status:
  if its.opts.verbose != 'none': print('---> Graphics %s' % (root))
  status += its.call('echo "  No graphics, yet."')

# ------------------------------
if its.opts.clean and not status:
  if its.opts.verbose != 'none': print('---> Clean %s' % (root))
  status += its.call('ichos_clean')

# ==============================================================================
if status == 0: print('Success.')
else:           print('Failure.')
sys.exit(status)
