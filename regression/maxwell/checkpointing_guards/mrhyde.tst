#!/usr/bin/env python3
#-------------------------------------------------------------------------------

import sys, os
sys.path.append("../../scripts")
from mrhyde_test_support import *

# ==============================================================================
# Parsing input

desc = ''' 'Solver: Trajectory checkpointing' decks the setup must refuse, on the 1D
Maxwell control problem of ../checkpointing (2 ranks): each must stop before any
reverse sweep with a message naming the key. '''

its = mrhyde_test_support(desc)

root = 'mrhyde'
NP = 2
SRC = '../checkpointing/'
NOT_A_DIR = 'ckpt_not_a_directory'

#TESTING active
#TESTING -n 2
#TESTING -k maxwell,checkpointing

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

def report(ok, what):
  print('%s  %s' % ('pass' if ok else 'FAIL', what))
  return 0 if ok else 1

CKPT_BLOCK = ('    Trajectory checkpointing:\n      type: revolve\n      number of checkpoints: 2\n'
              '      apply to: gradient\n      report: true\n')
# the variants are written here, so their input-file lines must point at ../checkpointing
IMPORTS = [('%s input file: input_grad.yaml' % k, '%s input file: %sinput_grad.yaml' % (k, SRC))
           for k in ('Mesh', 'Physics', 'Discretization', 'Parameters', 'Functions', 'Solver', 'Analysis', 'Postprocess')]
OLDER_KEYS = ("'type' replaces 'Analysis: forward state recovery type: checkpointing' and "
              "'Analysis: number of checkpoints'")

if os.path.exists(NOT_A_DIR):
  os.remove(NOT_A_DIR)

no_gate = variant(SRC + 'input_grad.yaml', 'input_guard_no_gate.yaml',
                  [('    src_gate:\n      type: scalar\n      value: 1.0\n      usage: inactive\n', ''),
                   ("'src_gate*(gt*", "'(gt*"),
                   ('  Solver:\n', '  Solver:\n    Trajectory checkpointing:\n      type: revolve\n'
                                   '      apply to: hessian\n')])
open(NOT_A_DIR, 'w').close()
guards = [
  ('steady-state', [('  Solver:\n', "  Solver:\n    solver: 'steady-state'\n")],
   "'Solver: solver: steady-state': the steady-state adjoint and Hessian read the stored states"),
  ('bdf2', [('  Solver:\n', '  Solver:\n    transient BDF order: 2\n    transient Butcher tableau: BWE\n')],
   "needs a one-step integrator; 'transient BDF order' 2"),
  ('dirk22', [('  Solver:\n', '  Solver:\n    transient Butcher tableau: DIRK-2,2\n')],
   "needs a one-stage integrator; 'transient Butcher tableau' DIRK-2,2"),
  ('unknown_key', [('      apply to: gradient\n', '      apply to: gradient\n      checkpoint count: 4\n')],
   "unknown key 'checkpoint count'"),
  ('bad_count', [('number of checkpoints: 2', 'number of checkpoints: many')],
   "number of checkpoints 'many' is neither an integer of at least 1 nor auto"),
  # a metric on part of the parameter rows makes the Riesz map setup refuse ROLStoch first; a mass metric covers every row
  ('rolstoch', [('  Analysis:\n', '  Analysis:\n    analysis type: ROLStoch\n'),
                ('  Solver:\n', '  Solver:\n    Parameter Riesz map:\n      type: mass\n')],
   "'Analysis: analysis type: ROLStoch' caches the stored forward states of every sample"),
  ('generate_data', [('  Analysis:\n', '  Analysis:\n    analysis type: ROL2\n    ROL2:\n      General:\n'
                                       '        Generate data: true\n')],
   "'Analysis: ROL2: General: Generate data' copies the stored forward states"),
  ('no_gate', None, "'apply to: hessian' needs the exact hessVec"),
  ('dynamic_scalar', [('      apply to: gradient\n', '      apply to: hessian\n'),
                      ('  Analysis:\n', '  Parameters:\n    dyn_scale:\n      type: scalar\n      value: 1.0\n'
                                       '      usage: active\n      dynamic: true\n  Analysis:\n')],
   "'apply to: hessian' does not support an active scalar parameter with 'dynamic: true'"),
  ('scalar_value', [(CKPT_BLOCK, '    Trajectory checkpointing: revolve\n')],
   "'Solver: Trajectory checkpointing' must be a sublist"),
  ('older_spelling', [('type: revolve', 'type: none'), ('      number of checkpoints: 2\n', ''),
                      ('  Analysis:\n', '  Analysis:\n    forward state recovery type: checkpointing\n'
                                        '    number of checkpoints: 3\n')], OLDER_KEYS),
  ('older_switch', [('      number of checkpoints: 2\n', ''),
                    ('  Analysis:\n', '  Analysis:\n    forward state recovery type: checkpointing\n')], OLDER_KEYS),
  ('older_count', [('  Analysis:\n', '  Analysis:\n    number of checkpoints: 3\n')], OLDER_KEYS),
  ('no_disk_directory', [('type: revolve', 'type: two-level')], "type two-level needs 'disk directory'"),
  ('unwritable_directory', [('      apply to: gradient\n',
                             '      apply to: gradient\n      disk directory: %s/sub\n' % NOT_A_DIR)],
   "cannot write to 'disk directory' '%s/sub'" % NOT_A_DIR),
  ('tiny_budget', [('number of checkpoints: 2', 'number of checkpoints: 1'),
                   ('      apply to: gradient\n', '      apply to: gradient\n      memory budget per rank: 1\n')],
   'type revolve: Revolve with 1 checkpoint(s) needs'),
  ('memory_fraction', [('      apply to: gradient\n', '      apply to: gradient\n      memory fraction: 1.5\n')],
   "'memory fraction' must be in (0, 1]"),
]
for name, edits, message in guards:
  deck = no_gate if edits is None else variant(SRC + 'input_grad_ckpt.yaml', 'input_guard_%s.yaml' % name,
                                               IMPORTS + edits)
  log = 'mrhyde_guard_%s.log' % name
  rc = run('mpiexec -n %d ../../mrhyde %s > %s 2>&1' % (NP, deck, log), 300)
  found = expect_error(log, message)
  swept = expect_error(log, 'Trajectory checkpointing: kind')
  status += report(rc not in (0, RUN_TIMEOUT) and found and not swept,
                   'guard %s: exit %d before any reverse sweep, message %r' % (name, rc, message))
os.remove(NOT_A_DIR)
held = "'memory budget per rank' is 1048576 bytes (1.0 MB), and this rank already holds"
status += report(expect_error('mrhyde_guard_tiny_budget.log', held),
                 'guard tiny_budget: the message names the deck budget and what the rank holds')

# ------------------------------------------------------------------------------
if status == 0:
  for f in generated:
    os.remove(f)

if its.opts.clean and not status:
  status += its.call('rm -f mrhyde_*.log')

# ==============================================================================
if status == 0: print('Success.')
else:           print('Failure.')
sys.exit(status)
