#!/usr/bin/env python3
#-------------------------------------------------------------------------------

import sys, os, re, math
sys.path.append("../../scripts")
from mrhyde_test_support import *
import subprocess as sp

def sh(cmd):
  """Run a shell command and return its exit status (its.call always returns 0)."""
  print('---> ' + cmd)
  sys.stdout.flush()
  return sp.call(cmd, shell=True)

# ==============================================================================

desc = ''' The "explicit split second order" key of the fully explicit E/B split, on a lossy
MMS slab problem (sigma 1, E(0) = 0, so the B half step is inert):
  1. flag deck == the deck that sets its two E-set keys by hand
     (Eeqn: transient Butcher tableau: FWE-midpoint, averaged loss: true):
     identical E errors at NZ = 10 and 20 (the B errors differ by design: the flag's B
     output is the time-aligned B-hat^n = (B^{n-1} + B^n)/2, the hand-set deck's is B^n);
  2. an Eeqn tableau set in the deck wins over the flag: Eeqn FWE keeps the source at t_n,
     so E drops to first order (NZ = 10, 20, 40, Courant 0.5);
  3. the flag rejects decks it cannot handle, with its own message:
     fully explicit: false; transient BDF order: 2; a B-set tableau other than FWE. '''

its = mrhyde_test_support(desc)
its.opts.verbose = True

#TESTING active
#TESTING -n 1
#TESTING -k maxwell,explicit,leapfrog,second-order,transient,HCURL,HDIV

# ==============================================================================
status = 0
COURANT = 0.5
ERR = re.compile(r'L2 norm of the error for (\w+) = ([-+0-9.eE]+|nan|inf)')

def sub1(pattern, repl, text):
  """Replace the one line that matches pattern; stop if the deck does not have exactly one."""
  text, n = re.subn(pattern, repl, text, flags=re.M)
  if n != 1:
    sys.exit('deck has %d lines matching %r, expected 1' % (n, pattern))
  return text

def level_deck(name, n):
  text = open('input_%s.yaml' % name).read()
  T = float(re.search(r'^    final time: *([-+0-9.eE]+)', text, re.M).group(1))
  steps = int(math.ceil(T / (COURANT / n) - 1e-9))
  dt = T / steps
  text = sub1(r'^    NZ: *\d+', '    NZ: %d' % n, text)
  text = sub1(r'^    number of steps: *\d+', '    number of steps: %d' % steps, text)
  text = sub1(r'^    record start time: *\S+', '    record start time: %.12e' % (T - 0.5 * dt), text)
  deck = 'run_%s_n%d.yaml' % (name, n)
  open(deck, 'w').write(text)
  return deck

def run(name, n):
  log = 'run_%s_n%d.log' % (name, n)
  rc = sh('../../mrhyde %s > %s 2>&1' % (level_deck(name, n), log))
  text = open(log, errors='replace').read()
  return rc, text, [m.group(0) for m in ERR.finditer(text)]

def rate(a, b):
  return math.log(a / b) / math.log(2.0) if a > 0 and b > 0 else float('nan')

# 1. flag == hand-set keys
for n in (10, 20):
  rc1, _, e1 = run('flag', n)
  rc2, _, e2 = run('keys', n)
  e1 = [l for l in e1 if 'for E =' in l]
  e2 = [l for l in e2 if 'for E =' in l]
  ok = rc1 == 0 and rc2 == 0 and len(e1) == 1 and e1 == e2
  print('%s  flag == keys at NZ %d: %s | %s' % ('pass' if ok else 'FAIL', n, e1, e2))
  if not ok:
    status += 1

# 2. Eeqn override keeps c = 0
errs = []
for n in (10, 20, 40):
  rc, text, _ = run('flag_override', n)
  e = dict((m.group(1), float(m.group(2))) for m in ERR.finditer(text))
  errs.append(e.get('E', float('nan')))
  if rc != 0:
    print('FAIL  flag_override NZ %d: exit %d' % (n, rc))
    status += 1
r = rate(errs[-2], errs[-1])
ok = 0.8 <= r <= 1.45
print('%s  flag with Eeqn FWE override: E rate %.2f in [0.80, 1.45] (errors %s)'
      % ('pass' if ok else 'FAIL', r, ' '.join('%.4e' % x for x in errs)))
if not ok:
  status += 1

# 3. guards
GUARDS = {
  'guard_implicit': 'explicit split second order requires fully explicit: true',
  'guard_bdf2':     'explicit split second order requires transient BDF order: 1',
  'guard_bset':     'explicit split second order requires transient Butcher tableau: FWE on the B set',
}
for name, msg in GUARDS.items():
  rc, text, _ = run(name, 10)
  ok = rc != 0 and msg in text
  print('%s  %s: exit %d, message %s' % ('pass' if ok else 'FAIL', name, rc, 'found' if msg in text else 'missing'))
  if not ok:
    status += 1

if not status:
  # The generated decks are not gitignored; after a pass they are no longer needed.
  for f in [f for f in os.listdir('.') if f.startswith('run_') and f.endswith('.yaml')]:
    os.remove(f)
if its.opts.clean and not status:
  status += its.call('rm -f run_*.log')

# ==============================================================================
if status == 0: print('Success.')
else:           print('Failure.')
sys.exit(status)
