#!/usr/bin/env python3

import sys, os, re, struct
sys.path.append("../../scripts")
sys.path.append("../../../scripts/data_processing")
from mrhyde_test_support import *
from parse_log import Results, rol_rows

its = mrhyde_test_support(''' Control files written by one run and read by another, as text (through rank 0) or binary
(one file per rank): a forward run must reproduce the writer's objective and a ROL2 restart must
start at the writer's last iterate. A run with more time steps than the file averages the file steps
each of its steps overlaps. ''')
its.opts.verbose = True

#TESTING active
#TESTING -n 2
#TESTING -k maxwell,optimization,riesz,hcurl,parameter

res = Results()
status = 0

def close(a, b, tol):
  return abs(a - b) <= tol * max(abs(a), abs(b))

rows, obj, logs = {}, {}, {}

def run(name):
  log = 'mrhyde_%s.log' % name
  st = its.call('mpiexec -n 2 ../../mrhyde input_%s.yaml >& %s' % (name, log))
  its.clean_log(log)
  logs[name] = open(log, errors='replace').read()
  rows[name] = rol_rows(logs[name].splitlines())
  dat = 'obj_%s.dat' % name
  obj[name] = float(open(dat).read()) if os.path.exists(dat) else float('nan')
  return st

# Objective files hold 12 digits.
def same(a, b):
  return close(obj[a], obj[b], 1.0e-10)

# The restart's first ROL row repeats the writer's last one; ROL prints 7 digits.
def continues(restart, writer):
  r, w = rows[restart], rows[writer]
  return len(r) == 2 and len(w) == 3 and all(close(a, b, 1.0e-6) for a, b in zip(r[0], w[-1]))

# Headers of the two binary files: tag, version, ranks, rank, total rows, its rows, time steps, check, dump id.
def headers(base):
  names = ['%s.field/r%d.bin' % (base, r) for r in range(2)]
  if not all(os.path.exists(n) for n in names):
    return []
  return [struct.unpack('<8s8Q', open(n, 'rb').read(72)) for n in names]

# Old outputs would hide a run that wrote nothing.
status += its.call('rm -rf obj_*.dat *.field.*.mm *.scalar.*.dat *.field *.field.tmp *.field.old')

# 1. Text files, the default: written and read through rank 0.

for name in ('text_opt', 'text_fwd', 'text_restart'):
  status += run(name)
res.add(len(rows['text_opt']) == 3 and obj['text_opt'] < rows['text_opt'][0][0],
        'text: ROL2 took 2 iterations and lowered the objective')
res.add(same('text_fwd', 'text_opt'), "text: forward run reproduces the writer's objective")
res.add(continues('text_restart', 'text_opt') and obj['text_restart'] < obj['text_fwd'],
        'text: restart starts at the last iterate and lowers the objective')

# 2. Binary files: each rank writes and reads only its own control rows.

for name in ('bin_opt', 'bin_fwd', 'bin_restart'):
  status += run(name)
dims = re.search(r'dim (\d+), control rows (\d+)', logs['bin_opt'])
heads = headers('pbin')
res.add(rows['bin_opt'] == rows['text_opt'], 'binary: same optimization as with text files')
res.add(same('bin_fwd', 'bin_opt'), "binary: forward run reproduces the writer's objective")
res.add(continues('bin_restart', 'bin_opt'), 'binary: restart starts at the last iterate')
res.add(dims is not None and len(heads) == 2
        and all(h[0] == b'MrHyDEpf' and h[2] == 2 and h[4] == int(dims.group(1)) and h[6] == 4 for h in heads)
        and sum(h[5] for h in heads) == int(dims.group(2)),
        'binary: the files hold only the control rows (%s of %s)'
        % (dims.group(2) if dims else '?', dims.group(1) if dims else '?'))

# 3. Binary across partitions: Zoltan splits the writer's control rows, the mesh splits the readers'.

for name in ('zoltan_opt', 'zoltan_fwd'):
  status += run(name)
split = [h[5] for h in headers('pzoltan')]
res.add(len(split) == 2 and len(heads) == 2 and split != [h[5] for h in heads],
        'partitions: the writer split the rows unlike the mesh (%s against %s)' % (split, [h[5] for h in heads]))
res.add(same('zoltan_fwd', 'zoltan_opt'), "partitions: forward run reproduces the writer's objective")

# 4. Text converted to binary: a forward+adjoint run reads the text file and writes a binary one.

for name in ('conv', 'conv_fwd'):
  status += run(name)
res.add(same('conv', 'text_fwd') and same('conv_fwd', 'conv'),
        'conversion: the text and the binary file give the same objective')

# 5. Section 4 with initial_value 1e-2, so the text file also holds nonzero rows outside the control.

for name in ('iv_opt', 'iv_conv', 'iv_fwd', 'iv_restart'):
  status += run(name)
res.add(len(rows['iv_opt']) == 3 and len(rows['text_opt']) == 3
        and not close(rows['iv_opt'][0][0], rows['text_opt'][0][0], 1.0e-6),
        'initial value: ROL2 starts from another objective than with 0')
res.add(same('iv_conv', 'iv_opt') and same('iv_fwd', 'iv_conv'),
        'initial value: the text and the binary file give the same objective')
res.add(continues('iv_restart', 'iv_opt'), 'initial value: restart from the binary file starts at the last iterate')
res.add(all(open('piv.field.%d.mm' % t, 'rb').read() == open('pivfwd.field.%d.mm' % t, 'rb').read() for t in range(4)),
        'initial value: the binary file reads back to the text file, rows outside the control included')

# 6. Writes during the optimization, and a last step ROL rejects.

def payload(base, r):
  b = open('%s/r%d.bin' % (base, r), 'rb').read()
  return b[:64] + b[72:]

for name in ('every_opt', 'rej_opt', 'rej_fwd'):
  status += run(name)
# Frequency 2 over 3 steps leaves the step-2 write as the .old set, the same control as the 2-step run's file.
res.add(rows['every_opt'][:3] == rows['bin_opt'] and os.path.isdir('pevery.field.old')
        and all(payload('pevery.field.old', r) == payload('pbin.field', r) for r in range(2)),
        "write frequency: same optimization, the step-2 write matches the 2-step run's file")
res.add(len(rows['rej_opt']) == 2 and same('rej_fwd', 'bin_fwd'),
        'rejected last step: the file holds the last iterate, not the rejected trial point')
status += its.call('rm -rf pevery.field')
status += run('every_fwd')
res.add(same('every_fwd', 'bin_fwd'), 'missing set: the reader falls back to the .old set')

# 7. Runs on 7 steps from the 4-step files: each step takes the file steps it overlaps, weighted by the overlap.
# The source is sampled at mid-step and is zero at step n when 15(2n+1)/N_t is an integer, here step 3 only.

AVG7 = [[(0, 1.0)], [(0, 0.75), (1, 0.25)], [(1, 1.0)], [(1, 0.5), (2, 0.5)], [(2, 1.0)], [(2, 0.25), (3, 0.75)],
        [(3, 1.0)]]

def spread(src, dst, table, kind):
  ext = 'mm' if kind == 'field' else 'dat'
  steps = []
  for i in range(4):
    lines = [l for l in open('%s.%s.%d.%s' % (src, kind, i, ext)) if not l.startswith('%')]
    steps.append((lines[0], lines[1:]) if ext == 'mm' else ('', lines))
  for j, row in enumerate(table):
    head = steps[row[0][0]][0]
    x = [row[0][1] * float(v) for v in steps[row[0][0]][1]]
    for i, w in row[1:]:
      x = [a + w * float(v) for a, v in zip(x, steps[i][1])]
    with open('%s.%s.%d.%s' % (dst, kind, j, ext), 'w') as f:
      f.write(('%%MatrixMarket matrix array real general\n' + head if head else '') + ''.join('%.17e\n' % v for v in x))

for base in ('ptext', 'pbin'):
  for i, gate in enumerate((1.0, 0.25, 2.0, -0.5)):
    open('%s.scalar.%d.dat' % (base, i), 'w').write('%.17e\n' % gate)
spread('ptext', 'pref', AVG7, 'field')
spread('ptext', 'pref', AVG7, 'scalar')

for name in ('steps_text', 'steps_bin', 'steps_ref'):
  status += run(name)
avg = '4 control steps averaged onto 7 time steps'
res.add(same('steps_text', 'steps_ref') and same('steps_bin', 'steps_ref') and 'control steps' not in logs['steps_ref']
        and all(b + avg in logs['steps_text'] for b in ('ptext.field: ', 'ptext.scalar: '))
        and all(b + avg in logs['steps_bin'] for b in ('pbin.field: ', 'pbin.scalar: ')),
        'time steps: text and binary controls, field and scalar, read on 7 steps match the overlap average')

bad = res.write()
if its.opts.clean and not (status or bad):
  its.call('rm -rf mrhyde_*.log obj_*.dat *.field.*.mm *.scalar.*.dat *.field *.field.tmp *.field.old')
sys.exit(status + bad)
