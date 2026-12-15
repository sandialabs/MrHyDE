#!/usr/bin/env python3
"""Pass bar for the explicit split adjoint check decks. Reads logs/<name>.log and
logs/<name>.exit for each deck named on the command line, prints PASS or FAIL per
deck, and exits with the number of failed decks."""

import re, sys

NUM = r'([-+]?[0-9.]+(?:e[-+]?[0-9]+)?|nan|-?inf)'

def fl(s):
  try:
    return float(s)
  except ValueError:
    return float('nan')

def bar(text):
  fails, info = [], {}
  def one(tag, rx, limit):
    m = re.search(rx, text)
    if not m:
      fails.append(tag + ' missing')
      return None
    v = fl(m.group(1))
    info[tag] = v
    if not (abs(v) <= limit):
      fails.append('%s %.2e > %.0e' % (tag, v, limit))
    return m
  # When every finite-difference value is NaN, the best error stays at its initial 0 with h = 0.
  for tag in ('GRAD-CHECK', 'HESSVEC-CHECK'):
    m = one(tag, r'\[' + tag + r'\] best rel_err = ' + NUM + r'\s+at h = ' + NUM, 1e-8)
    if m and not fl(m.group(2)) > 0:
      fails.append('%s at h = %s (no finite difference was finite)' % (tag, m.group(2)))
  one('HV-ZERO', r'\[HV-ZERO\] \|\| H\*0 \|\| = ' + NUM, 0.0)
  one('HV-BILINEARITY', r'\[HV-BILINEARITY\].*relative = ' + NUM, 1e-12)
  one('SECANT-IDENTITY', r'\[SECANT-IDENTITY\].*relative = ' + NUM, 1e-12)
  m = re.search(r'\[HV-RAYLEIGH\] <v1, H v1> = ' + NUM + r'\s+<v2, H v2> = ' + NUM, text)
  if not m or not (fl(m.group(1)) > 0 and fl(m.group(2)) > 0):
    fails.append('HV-RAYLEIGH not positive' if m else 'HV-RAYLEIGH missing')
  m = re.search(r'Hessian symmetry check.*?abs error\s*\n\s*' + NUM + r'\s+' + NUM + r'\s+' + NUM, text, re.S)
  if not m:
    fails.append('symmetry missing')
  else:
    r = fl(m.group(3)) / max(abs(fl(m.group(1))), abs(fl(m.group(2))), 1e-300)
    info['symmetry'] = r
    if not r <= 1e-12:
      fails.append('symmetry %.2e' % r)
  op = [l for l in text.splitlines() if l.startswith('[EXPLICIT-ADJOINT-CHECK]')]
  if not op:
    fails.append('no [EXPLICIT-ADJOINT-CHECK] lines')
  worst = 0.0
  for l in op:
    if 'averaged loss' in l or 'CFL number' in l:
      continue                       # reported quantities, not identities
    if 'forward E step' in l or 'forward B step' in l:
      m = re.search(r'= ' + NUM + r'\s+\|d[EB]\| = ' + NUM, l)
      v = (fl(m.group(1)) / fl(m.group(2)) if fl(m.group(2)) > 0 else fl(m.group(1))) if m else float('nan')
    elif 'half step' in l:
      m = re.search(r'= ' + NUM + r'\s+\|B\^0 - B\(0\)\| = ' + NUM, l)
      v = (fl(m.group(1)) / fl(m.group(2)) if fl(m.group(2)) > 0 else fl(m.group(1))) if m else float('nan')
    else:
      m = re.search(r'rel diff ' + NUM, l)
      v = fl(m.group(1)) if m else float('nan')
    if not v <= 1e-12:
      fails.append('operator check %.2e: %s' % (v, l.strip()[:100]))
    worst = max(worst, v) if v == v else worst
  # The source is on: the forward step moves E even at zero control
  nde = [fl(m.group(1)) for m in re.finditer(r'forward E step .*\|dE\| = ' + NUM, text)]
  if not nde or not all(v > 0 for v in nde):
    fails.append('forward E step |dE| not > 0 in every line (source off?): %s' % nde)
  ngate = text.count('[EXPLICIT-SRC-GATE] residual at zero state and control is 0')
  if ngate != 1:
    fails.append('%d [EXPLICIT-SRC-GATE] lines, expected 1' % ngate)
  info['operator lines'] = len(op)
  info['operator worst'] = worst
  return fails, info

status = 0
for name in sys.argv[1:]:
  try:
    rc = int(open('logs/%s.exit' % name).read())
    text = open('logs/%s.log' % name, errors='replace').read()
  except (OSError, ValueError) as e:
    print('FAIL  %-12s %s' % (name, e))
    status += 1
    continue
  fails, info = bar(text)
  if rc != 0:
    fails.insert(0, 'exit %d' % rc)
  print('%s  %-12s %s' % ('PASS' if not fails else 'FAIL', name,
                          '  '.join('%s %.2e' % (k, v) if isinstance(v, float) else '%s %s' % (k, v)
                                    for k, v in info.items())))
  for f in fails:
    print('      ' + f)
  if fails:
    status += 1

print('All decks pass.' if status == 0 else '%d deck(s) failed.' % status)
sys.exit(status)
