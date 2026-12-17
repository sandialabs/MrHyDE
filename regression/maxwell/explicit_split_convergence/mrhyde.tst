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

desc = ''' Fully explicit E/B split (leapfrog) for 3D Maxwell: error against exact solutions
and its rate under refinement in space and time together (fixed Courant number 0.5,
NZ = 10, 20, 40 on a z-slab of 2 x 2 x NZ hexes). Each deck turns on one feature of
the second-order split, on a problem where that feature decides the order of E:
  fwe_mms                 FWE, MMS source, sigma 0                 E ~ h
  midpoint_mms            E set FWE-midpoint (source at t+dt/2)    E ~ h^2
  midpoint_lossy          same, sigma 1, no averaged loss          E ~ h
  midpoint_avgloss_lossy  same, with averaged loss                 E ~ h^2
  fwe_standing            PEC standing wave, E(0) != 0             E ~ h
  flag_standing           explicit split second order (B half step) E ~ h^2
  flag_periodic           traveling wave, periodic in z            E ~ h^2
  flag_lossy              explicit split second order, sigma 1     E ~ h^2
B (Raviart-Thomas, lowest order) is first order in space in every case. E (Nedelec)
is second order in space on this aligned mesh, so its rate shows the time order.
Errors are also compared with recorded values (relative 1e-4; the log prints 6 digits).
Each case runs three times: with the deck's mass solve, with 'mass inverse: Chebyshev' at
B degree 17, and with 'exact B update: true', against the same bands and recorded errors.
The Chebyshev logs must also report degree 1 for E and 17 for B (they run at verbosity 5
to print it). The exact B update logs, also at verbosity 5, must print one
[EXPLICIT-CURL] probe line at most 1e-12. '''

its = mrhyde_test_support(desc)
its.opts.verbose = True

#TESTING active
#TESTING -n 1
#TESTING -k maxwell,explicit,leapfrog,convergence,transient,HCURL,HDIV

# ==============================================================================
status = 0
LEVELS = [10, 20, 40]
COURANT = 0.5           # dt = COURANT * h, h = 1/NZ

# name: (E rate band, B rate band) on the finest pair (20 -> 40)
FIRST = (0.8, 1.45)     # first order; the top leaves room for pre-asymptotic FWE (lossy MMS gives 1.35 at 20 -> 40)
SECOND = (1.8, 2.2)
NOT_SECOND = (0.5, 1.45)  # midpoint_lossy approaches 1 from below (0.50, 0.85 over the two pairs)
BAND_B = (0.8, 1.2)
CASES = {
  'fwe_mms':                (FIRST,  BAND_B),
  'midpoint_mms':           (SECOND, BAND_B),
  'midpoint_lossy':         (NOT_SECOND, BAND_B),
  'midpoint_avgloss_lossy': (SECOND, BAND_B),
  'fwe_standing':           (FIRST,  BAND_B),
  'flag_standing':          (SECOND, BAND_B),
  'flag_periodic':          (SECOND, BAND_B),
  'flag_lossy':             (SECOND, BAND_B),
}

# Recorded L2 errors (E, B) at NZ = 10, 20, 40, from this deck set
GOLD = {
  'fwe_mms':                 [(0.0108576, 0.0201739), (0.00462082, 0.0105024), (0.00205657, 0.00525376)],
  'midpoint_mms':            [(0.00206861, 0.0089412), (0.000508975, 0.0045818), (0.00012742, 0.00228081)],
  'midpoint_lossy':          [(0.00292854, 0.00858237), (0.00207657, 0.00444143), (0.00115473, 0.00221898)],
  'midpoint_avgloss_lossy':  [(0.00203191, 0.00846689), (0.00048882, 0.00445754), (0.000120987, 0.00224953)],
  'fwe_standing':            [(0.00863423, 0.00933891), (0.00411505, 0.00456838), (0.0020097, 0.00227149)],
  'flag_standing':           [(0.000733227, 0.00920669), (0.000182052, 0.00455174), (4.54417e-05, 0.00226941)],
  'flag_periodic':           [(0.00989987, 0.0272464), (0.00244659, 0.0130357), (0.000609784, 0.00643937)],
  'flag_lossy':              [(0.00203191, 0.00453661), (0.00048882, 0.00226766), (0.000120987, 0.00113368)],
}

ERR = re.compile(r'L2 norm of the error for (\w+) = ([-+0-9.eE]+|nan|inf)')

# Each case runs again with the Chebyshev mass inverse at a fixed B degree of 17; 'linear TOL' stays, since it
# also sets the L2 projection of E(0), and the errors must still match the recorded ones
CHEB = r'\1\n    mass inverse: Chebyshev\n    Chebyshev degree: 17'
CHEB_DEGREES = {'Eeqn': 1, 'Beqn': 17}
# Each case also runs with 'exact B update: true' (B <- B - dt C_h E); the errors must match the same records
CURL = r'\1\n    exact B update: true'
VARIANTS = (('', None), ('cheb', CHEB), ('curl', CURL))

def sub1(pattern, repl, text):
  """Replace the one line that matches pattern; stop if the deck does not have exactly one."""
  text, n = re.subn(pattern, repl, text, flags=re.M)
  if n != 1:
    sys.exit('deck has %d lines matching %r, expected 1' % (n, pattern))
  return text

def level_deck(name, n, variant='', extra=None):
  text = open('input_%s.yaml' % name).read()
  T = float(re.search(r'^    final time: *([-+0-9.eE]+)', text, re.M).group(1))
  steps = int(math.ceil(T / (COURANT / n) - 1e-9))
  dt = T / steps
  text = sub1(r'^    NZ: *\d+', '    NZ: %d' % n, text)
  text = sub1(r'^    number of steps: *\d+', '    number of steps: %d' % steps, text)
  text = sub1(r'^    record start time: *\S+', '    record start time: %.12e' % (T - 0.5 * dt), text)
  if extra:
    text = sub1(r'^(    linear TOL: .*)$', extra, text)
  if variant in ('cheb', 'curl'):
    text = sub1(r'^  verbosity: *\d+', '  verbosity: 5', text)
  deck = 'run_%s%s_n%d.yaml' % (name, '_' + variant if variant else '', n)
  open(deck, 'w').write(text)
  return deck

def errors(log):
  e = {}
  for m in ERR.finditer(open(log, errors='replace').read()):
    e[m.group(1)] = float(m.group(2))
  return e

def rate(a, b):
  return math.log(a / b) / math.log(2.0) if a > 0 and b > 0 else float('nan')

for variant, extra in VARIANTS:
  for name, (bandE, bandB) in CASES.items():
    label = name + (' ' + variant if variant else '')
    errs = []
    for n in LEVELS:
      deck = level_deck(name, n, variant, extra)
      log = deck[:-len('.yaml')] + '.log'
      rc = sh('../../mrhyde %s > %s 2>&1' % (deck, log))
      e = errors(log)
      errs.append((e.get('E', float('nan')), e.get('B', float('nan'))))
      if rc != 0 or 'E' not in e or 'B' not in e:
        print('FAIL  %s NZ %d: exit %d, error lines %s' % (label, n, rc, sorted(e)))
        status += 1
      if variant == 'cheb':
        deg = {m.group(1): int(m.group(2)) for m in re.finditer(
          r'\[EXPLICIT-MASS\] Chebyshev mass inverse on set (\w+): .*degree (\d+)', open(log, errors='replace').read())}
        if deg != CHEB_DEGREES:
          print('FAIL  %s NZ %d: degrees %s, expected %s' % (label, n, deg, CHEB_DEGREES))
          status += 1
      if variant == 'curl':
        probe = re.findall(r'\[EXPLICIT-CURL\] .*= ([-+0-9.eE]+) at a random', open(log, errors='replace').read())
        if len(probe) != 1 or not float(probe[0]) <= 1e-12:
          print('FAIL  %s NZ %d: [EXPLICIT-CURL] probe values %s, expected one <= 1e-12' % (label, n, probe))
          status += 1
    rE = rate(errs[-2][0], errs[-1][0])
    rB = rate(errs[-2][1], errs[-1][1])
    okE = bandE[0] <= rE <= bandE[1]
    okB = bandB[0] <= rB <= bandB[1]
    print('%s  %-24s E rate %5.2f in [%.2f, %.2f]   B rate %5.2f in [%.2f, %.2f]   errors %s'
          % ('pass' if okE and okB else 'FAIL', label, rE, bandE[0], bandE[1], rB, bandB[0], bandB[1],
             ' '.join('%.4e/%.4e' % x for x in errs)))
    if not (okE and okB):
      status += 1
    if name in GOLD:
      for (eE, eB), (gE, gB), n in zip(errs, GOLD[name], LEVELS):
        for v, g in ((eE, gE), (eB, gB)):
          if not (abs(v - g) <= 1e-4 * abs(g)):
            print('FAIL  %s NZ %d: error %.6e vs recorded %.6e' % (label, n, v, g))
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
