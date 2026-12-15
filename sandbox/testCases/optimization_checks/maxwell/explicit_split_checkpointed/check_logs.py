#!/usr/bin/env python3
"""Pass bar for the explicit split checkpointing decks. Reads logs/<name>.log and
logs/<name>.exit, prints PASS or FAIL per check, and exits with the number of failures."""

import re, sys

STEPS = 100
REVOLVE_MIN = {3: 590, 10: 322}   # recomputed steps per sweep for 100 steps
CHECK = re.compile(r'^\[(?!EXPLICIT-CHECKPOINT)|^ +-?[0-9]\.[0-9]+e[-+][0-9]+ +(-?[0-9]|nan)')
CKPT = re.compile(r'\[EXPLICIT-CHECKPOINT\] (\w+) states: steps (\d+), checkpoints (\d+), steps recomputed (\d+) '
                  r'\(Revolve minimum (\d+)\), states in storage (\d+) E, (\d+) B')

def run(name):
  try:
    return int(open('logs/%s.exit' % name).read()), open('logs/%s.log' % name, errors='replace').read()
  except (OSError, ValueError):
    return -1, ''

status = 0

rc, text = run('stored')
ref = [l for l in text.splitlines() if CHECK.search(l)]
ngate = text.count('[EXPLICIT-SRC-GATE] residual at zero state and control is 0')
ok = rc == 0 and len(ref) > 10 and not CKPT.search(text) and ngate == 1
print('%s  stored: exit %d, %d check lines, %d src_gate check lines' % ('PASS' if ok else 'FAIL', rc, len(ref), ngate))
if not ok:
  status += 1

for c in (3, 10):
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
  print('%s  c%d: %d check lines, %d sweeps (%s)' % ('PASS' if not msgs else 'FAIL', c, len(chk), len(sweeps),
        ', '.join(sorted(set('%s recomputed %s' % (s[0], s[3]) for s in sweeps)))))
  for m in msgs:
    print('      ' + m)
  if msgs:
    status += 1

msg = "'explicit adjoint operator check' reads the stored forward states"
rc, text = run('guard_opcheck')
ok = rc != 0 and msg in text
print('%s  guard_opcheck: exit %d, message %s' % ('PASS' if ok else 'FAIL', rc, 'found' if msg in text else 'missing'))
if not ok:
  status += 1

print('All checks pass.' if status == 0 else '%d check(s) failed.' % status)
sys.exit(status)
