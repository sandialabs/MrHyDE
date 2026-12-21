#!/usr/bin/env python3
"""Pass bar for the explicit split checkpointing decks. Reads logs/<name>.log and
logs/<name>.exit, prints PASS or FAIL per check, and exits with the number of failures."""

import os, re, sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../../../scripts/data_processing'))
from parse_log import trajectory_sweeps

STEPS = 100
REVOLVE_MIN = {3: 391, 10: 123}   # re-solves per reverse sweep for 100 recorded steps
CHECK = re.compile(r'^\[|^ +-?[0-9]\.[0-9]+e[-+][0-9]+ +(-?[0-9]|nan)')

def run(name):
  try:
    return int(open('logs/%s.exit' % name).read()), open('logs/%s.log' % name, errors='replace').read()
  except (OSError, ValueError):
    return -1, ''

status = 0

rc, text = run('stored')
ref = [l for l in text.splitlines() if CHECK.search(l)]
ngate = text.count('[EXPLICIT-SRC-GATE] residual at zero state and control is 0')
ok = rc == 0 and len(ref) > 10 and not trajectory_sweeps(text.splitlines()) and ngate == 1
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
  sweeps = trajectory_sweeps(text.splitlines())
  got = sorted(set(s['kind'] for ch, s in sweeps))
  if got != ['state', 'tangent']:
    msgs.append('reverse sweeps of kinds %s, expected state and tangent' % got)
  for ch, s in sweeps:
    if s['steps'] != STEPS or s['checkpoints'] != c or s['stored'] != 0:
      msgs.append('%s sweep: steps %d, checkpoints %d, stored %d' % (s['kind'], s['steps'], s['checkpoints'], s['stored']))
    if ch is None or not (s['resolves'] == s['predicted'] == ch['predicted'] == REVOLVE_MIN[c]):
      msgs.append('%s sweep: re-solves %d, predicted %d, expected %d' % (s['kind'], s['resolves'], s['predicted'], REVOLVE_MIN[c]))
  print('%s  c%d: %d check lines, %d reverse sweeps (%s)' % ('PASS' if not msgs else 'FAIL', c, len(chk), len(sweeps),
        ', '.join(sorted(set('%s re-solves %d' % (s['kind'], s['resolves']) for ch, s in sweeps)))))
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
