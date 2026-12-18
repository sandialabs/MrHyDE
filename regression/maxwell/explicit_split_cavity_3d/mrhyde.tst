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

desc = ''' Fully explicit E/B split (leapfrog) for 3D Maxwell in a PEC cavity
[0,1] x [0,1] x [0,1/2] with a genuinely 3D mode, E_z = sin(pi x) sin(pi y) cos(w t),
w = pi sqrt(2), B from Faraday's law. PEC on every face, E(0) != 0, no source.
Space and time are refined together (Courant number 0.25, N = 4, 8, 16 cells along x)
on 4 ranks split 2 x 2 x 1, so every rank owns PEC faces and interior partition faces.
  fwe   first-order split:                 E ~ h, B ~ h
  flag  explicit split second order: true: E ~ h^2, B ~ h
B is pre-asymptotic at N = 8 -> 16 (rate 1.13; 1.04 at 16 -> 32), hence its band.
Errors are also compared with recorded values (relative 1e-4).
Each case also runs with 'exact B update: true' (B updated by the discrete curl instead of
the B mass solve), against the same bands and recorded errors. Those runs use
verbosity 5 and must print one [EXPLICIT-CURL] probe line at most 1e-12. '''

its = mrhyde_test_support(desc)
its.opts.verbose = True

#TESTING active
#TESTING -n 4
#TESTING -k maxwell,explicit,leapfrog,convergence,transient,PEC,HCURL,HDIV

# ==============================================================================
status = 0
LEVELS = [4, 8, 16]
COURANT = 0.25          # dt = COURANT * h, h = 1/N

CASES = {
  'fwe':  ((0.8, 1.45), (0.8, 1.45)),
  'flag': ((1.8, 2.2),  (0.8, 1.45)),
}

# Recorded L2 errors (E, B) at N = 4, 8, 16, from this deck set
GOLD = {
  'fwe':  [(0.0880482, 0.0969727), (0.0314291, 0.0368166), (0.0126914, 0.0165953)],
  'flag': [(0.047765, 0.0926974), (0.0116526, 0.0361415), (0.00289281, 0.0165035)],
}

ERR = re.compile(r'L2 norm of the error for (\w+) = ([-+0-9.eE]+|nan|inf)')

# Each case also runs with 'exact B update: true' (B <- B - dt C_h E); the errors must match the same records
CURL = r'\1\n    exact B update: true'

def sub1(pattern, repl, text):
  """Replace the one line that matches pattern; stop if the deck does not have exactly one."""
  text, n = re.subn(pattern, repl, text, flags=re.M)
  if n != 1:
    sys.exit('deck has %d lines matching %r, expected 1' % (n, pattern))
  return text

def level_deck(name, n, curl=False):
  text = open('input_%s.yaml' % name).read()
  T = float(re.search(r'^    final time: *([-+0-9.eE]+)', text, re.M).group(1))
  steps = int(math.ceil(T / (COURANT / n) - 1e-9))
  dt = T / steps
  for key, val in (('NX', n), ('NY', n), ('NZ', n // 2)):
    text = sub1(r'^    %s: *\d+' % key, '    %s: %d' % (key, val), text)
  text = sub1(r'^    number of steps: *\d+', '    number of steps: %d' % steps, text)
  text = sub1(r'^    record start time: *\S+', '    record start time: %.12e' % (T - 0.5 * dt), text)
  if curl:
    text = sub1(r'^(    linear TOL: .*)$', CURL, text)
    text = sub1(r'^  verbosity: *\d+', '  verbosity: 5', text)
  deck = 'run_%s%s_n%d.yaml' % (name, '_curl' if curl else '', n)
  open(deck, 'w').write(text)
  return deck

def errors(log):
  e = {}
  for m in ERR.finditer(open(log, errors='replace').read()):
    e[m.group(1)] = float(m.group(2))
  return e

def rate(a, b):
  return math.log(a / b) / math.log(2.0) if a > 0 and b > 0 else float('nan')

for curl in (False, True):
  for name, (bandE, bandB) in CASES.items():
    label = name + (' curl' if curl else '')
    errs = []
    for n in LEVELS:
      deck = level_deck(name, n, curl)
      log = deck[:-len('.yaml')] + '.log'
      rc = sh('mpiexec -n 4 ../../mrhyde %s > %s 2>&1' % (deck, log))
      e = errors(log)
      errs.append((e.get('E', float('nan')), e.get('B', float('nan'))))
      if rc != 0 or 'E' not in e or 'B' not in e:
        print('FAIL  %s N %d: exit %d, error lines %s' % (label, n, rc, sorted(e)))
        status += 1
      if curl:
        probe = re.findall(r'\[EXPLICIT-CURL\] .*= ([-+0-9.eE]+) at a random', open(log, errors='replace').read())
        if len(probe) != 1 or not float(probe[0]) <= 1e-12:
          print('FAIL  %s N %d: [EXPLICIT-CURL] probe values %s, expected one <= 1e-12' % (label, n, probe))
          status += 1
    rE = rate(errs[-2][0], errs[-1][0])
    rB = rate(errs[-2][1], errs[-1][1])
    okE = bandE[0] <= rE <= bandE[1]
    okB = bandB[0] <= rB <= bandB[1]
    print('%s  %-10s E rate %5.2f in [%.2f, %.2f]   B rate %5.2f in [%.2f, %.2f]   errors %s'
          % ('pass' if okE and okB else 'FAIL', label, rE, bandE[0], bandE[1], rB, bandB[0], bandB[1],
             ' '.join('%.4e/%.4e' % x for x in errs)))
    if not (okE and okB):
      status += 1
    if name in GOLD:
      for (eE, eB), (gE, gB), n in zip(errs, GOLD[name], LEVELS):
        for v, g in ((eE, gE), (eB, gB)):
          if not (abs(v - g) <= 1e-4 * abs(g)):
            print('FAIL  %s N %d: error %.6e vs recorded %.6e' % (label, n, v, g))
            status += 1
    else:
      print('      %s: no recorded errors' % label)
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
