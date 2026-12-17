#!/usr/bin/env python3
#-------------------------------------------------------------------------------

import sys, os, glob, shutil
sys.path.append("../../scripts")
from mrhyde_test_support import *
sys.path.append("../../../scripts/data_processing")
from parse_log import trajectory_sweeps, trajectory_choices

# ==============================================================================
# Parsing input

desc = ''' Trajectory checkpointing against the stored trajectory on a small 1D
Maxwell control problem (E-B order 1, DIRK-1,2, dynamic HCURL control, 2 ranks),
for each storage the chooser can pick: RAM Revolve, disk, two-level and auto.
With direct solves the gradient files must match the stored run bitwise, every
reverse sweep must re-solve what the decision of its own forward sweep predicted,
no state of a checkpointed kind may be left in SolutionStorage, and the disk
directory must be empty after each run. With GMRES the gradient must match to 1e-10.
The ROL checks are in ../checkpointing_rol and the refused decks in ../checkpointing_guards. '''

its = mrhyde_test_support(desc)

root = 'mrhyde'
NP = 2
N = 20                      # 'number of steps' in input_grad.yaml
N_LONG = 120                # the auto cases
GRAD_COUNTS = [1, 2, N - 1, N, N + 1]
ITER_RTOL = 1.0e-10
DISK = 'ckpt_disk'
MB = 1048576.0

#TESTING active
#TESTING -n 2
#TESTING -k maxwell,transient,adjoint,checkpointing,direct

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

CKPT_BLOCK = ('    Trajectory checkpointing:\n      type: revolve\n      number of checkpoints: 2\n'
              '      apply to: gradient\n      report: true\n')

def grad_deck(name, keys, edits=()):
  block = '    Trajectory checkpointing:\n' + ''.join('      %s: %s\n' % kv for kv in keys + [('report', 'true')])
  return variant('input_grad_ckpt.yaml', 'input_grad_%s.yaml' % name,
                 [(CKPT_BLOCK, block), ('gradient storage file: grad_ckpt', 'gradient storage file: grad_%s' % name)]
                 + list(edits))

# Outputs of an earlier failed run must not stand in for a run that writes none.
for f in glob.glob('grad_*.field.*.mm'):
  os.remove(f)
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

def check_disk_empty(name):
  left = os.listdir(DISK)
  return report(not left, '%s: trajectory files removed (%d left in %s)' % (name, len(left), DISK))

def field_files(prefix):
  files = glob.glob(prefix + '.field.*.mm')
  return sorted(files, key=lambda f: int(f.split('.')[-2]))

def numbers(path):
  return [float(v) for v in open(path).read().split('\n', 2)[2].split()]

def bitwise(name, prefix, reference):
  got = field_files(prefix)
  same = len(got) == len(reference) and all(open(a, 'rb').read() == open(b, 'rb').read()
                                            for a, b in zip(reference, got))
  return report(same, '%s: %d gradient slabs bitwise equal to stored' % (name, len(got)))

def first_choice(lines):
  return (trajectory_choices(lines) or [{}])[0]

# auto from the headroom its own decision line prints: RAM store-all is Revolve with c = N - 1 beside the buffers
def auto_rule(name, choice, steps):
  s, h = choice.get('state_bytes', 0), choice.get('headroom', 0)
  extra = 2 * s + 2 * (choice.get('overlapped_bytes') or s)
  want = ('none', 0) if h >= extra + (steps - 1) * s else ('revolve', min((h - extra) // s, steps - 1))
  got = (choice.get('mode'), choice.get('checkpoints'))
  return report(s > 0 and got == want, '%s: %s with %s checkpoints, as headroom %s gives' % (name, got[0], got[1], h))

# ------------------------------------------------------------------------------
# Gradient, direct solves with the kept factorizations: bitwise in every mode.

run('input_grad.yaml', 'mrhyde_grad_stored.log')
ref = field_files('grad_stored')
status += report(len(ref) == N, '%d stored gradient slabs' % len(ref))

for c in GRAD_COUNTS:
  deck = 'input_grad_ckpt.yaml' if c == 2 else grad_deck('c%d' % c, [('type', 'revolve'), ('number of checkpoints', c),
                                                                     ('apply to', 'gradient')])
  lines = run(deck, 'mrhyde_grad_c%d.log' % c)
  status += bitwise('revolve c = %d' % c, 'grad_ckpt' if c == 2 else 'grad_c%d' % c, ref)
  status += check_sweeps('revolve c = %d' % c, lines, ['state'], 'revolve', revolve_t(N, min(c, N - 1)) - (N - 1))

# disk: u_0..u_{N-1} written once, u_N kept in RAM, each of u_{N-2}..u_0 read once
lines = run(grad_deck('disk', [('type', 'disk'), ('disk directory', DISK)]), 'mrhyde_grad_disk.log')
status += bitwise('disk', 'grad_disk', ref)
status += check_sweeps('disk', lines, ['state'], 'disk', 0, (N, N, N - 1))
status += check_disk_empty('disk')
choice = disk_choice = first_choice(lines)
S, O = choice.get('state_bytes', 0), choice.get('overlapped_bytes', 0)
status += report(choice.get('storage') == 'owned' and 0 < choice.get('owned_total', 0) < choice.get('overlapped_total', 0),
                 'owned checkpoints: %s bytes per state over all ranks against %s overlapped'
                 % (choice.get('owned_total'), choice.get('overlapped_total')))

# two-level: 'apply to' defaults to both, so each kind gets half of a disk room for 7 states; 3.5 states give
# 3 segments, which with 2 RAM checkpoints beat 1 and 2 segments
lines = run(grad_deck('two_level', [('type', 'two-level'), ('number of checkpoints', 2), ('disk directory', DISK),
                                    ('disk budget per rank', '%.9f' % (7.0 * S / MB))]),
            'mrhyde_grad_two_level.log')
status += bitwise('two-level', 'grad_two_level', ref)
choice = first_choice(lines)
status += report(choice.get('disk_slots') == 3 and choice.get('checkpoints') == 2,
                 'two-level: %s disk segments, %s RAM checkpoints' % (choice.get('disk_slots'), choice.get('checkpoints')))
status += check_sweeps('two-level', lines, ['state'], 'two-level', None, (3, 3, 2))
status += check_disk_empty('two-level')

# ------------------------------------------------------------------------------
# auto on N_LONG steps: a generous budget keeps every state in RAM. A 'memory fraction' scaled from the disk run's
# headroom then lands inside the range auto answers with Revolve; resident memory moves by MBs between runs.

long_base = variant('input_grad.yaml', 'input_grad_n%d.yaml' % N_LONG,
                    [('number of steps: %d\n' % N, 'number of steps: %d\n' % N_LONG),
                     ('gradient storage file: grad_stored', 'gradient storage file: grad_long_stored')])
long_edits = [('%s input file: input_grad.yaml' % k, '%s input file: %s' % (k, long_base))
              for k in ('Mesh', 'Physics', 'Discretization', 'Parameters', 'Functions', 'Solver', 'Analysis', 'Postprocess')]
run(long_base, 'mrhyde_grad_long_stored.log')
long_ref = field_files('grad_long_stored')

lines = run(grad_deck('long_auto_all', [('type', 'auto'), ('memory budget per rank', 100000)], long_edits),
            'mrhyde_grad_long_auto_all.log')
status += bitwise('auto, generous budget', 'grad_long_auto_all', long_ref)
choice = first_choice(lines)
status += report(choice.get('reason') == 'auto: RAM store-all fits', 'auto, generous budget: %r' % choice.get('reason'))
status += auto_rule('auto, generous budget', choice, N_LONG)
status += check_sweeps('auto, generous budget', lines, ['state'], 'none', 0, None, N_LONG)

# the disk run's first sweep held nothing, so its headroom was 0.9 x 0.5 x the node memory per rank
node_share = disk_choice.get('headroom', 0) / 0.45
# Near the geometric middle of the Revolve range (one checkpoint to store-all), so the memory available
# would have to change about fivefold between the two runs to move the choice out of it.
mid = 2 * S + 2 * O + (N_LONG // 6) * S
lines = run(grad_deck('long_auto_tight', [('type', 'auto'), ('memory fraction', '%.9e' % (mid / (0.9 * node_share)))],
                      long_edits), 'mrhyde_grad_long_auto_tight.log')
status += bitwise('auto, tight budget', 'grad_long_auto_tight', long_ref)
choice = first_choice(lines)
status += report(choice.get('mode') == 'revolve' and 1 <= choice.get('checkpoints', 0) < N_LONG - 1,
                 'auto, tight budget: %s with %s checkpoints (%s)'
                 % (choice.get('mode'), choice.get('checkpoints'), choice.get('reason')))
status += auto_rule('auto, tight budget', choice, N_LONG)
status += check_sweeps('auto, tight budget', lines, ['state'], 'revolve', None, None, N_LONG)

# ------------------------------------------------------------------------------
# Gradient, GMRES: equal to the linear tolerance.

run('input_grad_iter.yaml', 'mrhyde_grad_iter_stored.log')
lines = run('input_grad_iter_ckpt.yaml', 'mrhyde_grad_iter_ckpt.log')
a, b = field_files('grad_iter_stored'), field_files('grad_iter_ckpt')
worst = None
if len(a) == N and len(b) == N:
  worst = 0.0
  for fa, fb in zip(a, b):
    x, y = numbers(fa), numbers(fb)
    scale = max(abs(v) for v in x) or 1.0
    worst = max([worst] + [abs(u - v) / scale for u, v in zip(x, y)])
status += report(worst is not None and worst <= ITER_RTOL,
                 'GMRES gradient: max relative difference %s <= %.0e'
                 % ('n/a' if worst is None else '%.3e' % worst, ITER_RTOL))
status += report(not any('did not converge' in l for l in lines), 'GMRES converged in every solve')
status += check_sweeps('GMRES', lines, ['state'], 'revolve', revolve_t(N, 2) - (N - 1))

# ------------------------------------------------------------------------------
if status == 0:
  for f in generated + glob.glob('grad_*.field.*.mm'):
    os.remove(f)
  shutil.rmtree(DISK)

if its.opts.clean and not status:
  for f in glob.glob('mrhyde_*.log'):
    os.remove(f)

# ==============================================================================
if status == 0: print('Success.')
else:           print('Failure.')
sys.exit(status)
