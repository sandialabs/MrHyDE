#!/usr/bin/env python3
#-------------------------------------------------------------------------------

import sys, os, re, struct
sys.path.append("../../scripts")
from mrhyde_test_support import *

# ==============================================================================
# Parsing input

desc = ''' Control files written by one run and read by another, as text (through rank 0) or binary
(one file per rank): a forward run must reproduce the writer's objective and a ROL2 restart must
start at the writer's last iterate. '''

its = mrhyde_test_support(desc)

its.opts.verbose = True

#TESTING active
#TESTING -n 2
#TESTING -k maxwell,optimization,riesz,hcurl,parameter

# ==============================================================================
status = 0

if its.opts.preprocess:
  status += its.call('echo "  No preprocessing, yet."')

def check(ok, what):
  print('%s  %s' % ('pass' if ok else 'FAIL', what))
  return 0 if ok else 1

def close(a, b, tol):
  return abs(a - b) <= tol * max(abs(a), abs(b))

# ROL's iteration rows: iteration, objective, gradient norm.
ROW = re.compile(r'^\s*(\d+)\s+(\S+e[-+]\d+)\s+(\S+e[-+]\d+)', re.M)
rows, obj, logs = {}, {}, {}

def run(name):
  log = 'mrhyde_%s.log' % name
  st = its.call('mpiexec -n 2 ../../mrhyde input_%s.yaml >& %s' % (name, log))
  its.clean_log(log)
  logs[name] = open(log, errors='replace').read()
  rows[name] = [(float(j), float(g)) for i, j, g in ROW.findall(logs[name])]
  dat = 'obj_%s.dat' % name
  obj[name] = float(open(dat).read()) if os.path.exists(dat) else float('nan')
  return st

# Objective files hold 12 digits.
def same(a, b):
  return close(obj[a], obj[b], 1.0e-10)

# The restart's first ROL row repeats the writer's last one; ROL prints 7 digits.
def continues(restart, writer, gnorm=True):
  r, w = rows[restart], rows[writer]
  return (len(r) == 2 and len(w) == 3 and close(r[0][0], w[-1][0], 1.0e-6)
          and (not gnorm or close(r[0][1], w[-1][1], 1.0e-6)))

# Headers of the two binary files: tag, version, ranks, rank, total rows, its rows, time steps, check, dump id.
def headers(base):
  names = ['%s.field/r%d.bin' % (base, r) for r in range(2)]
  if not all(os.path.exists(n) for n in names):
    return []
  return [struct.unpack('<8s8Q', open(n, 'rb').read(72)) for n in names]

# Old outputs would hide a run that wrote nothing.
status += its.call('rm -rf obj_*.dat *.field.*.mm *.field *.field.tmp *.field.old')

# ==============================================================================
# 1. Text files, the default: written and read through rank 0.

for name in ('text_opt', 'text_fwd', 'text_restart'):
  status += run(name)
status += check(len(rows['text_opt']) == 3 and obj['text_opt'] < rows['text_opt'][0][0],
                'text: ROL2 took 2 iterations and lowered the objective')
status += check(same('text_fwd', 'text_opt'), "text: forward run reproduces the writer's objective")
status += check(continues('text_restart', 'text_opt') and obj['text_restart'] < obj['text_fwd'],
                'text: restart starts at the last iterate and lowers the objective')

# ==============================================================================
# 2. Binary files: each rank writes and reads only its own control rows.

for name in ('bin_opt', 'bin_fwd', 'bin_restart'):
  status += run(name)
dims = re.search(r'dim (\d+), control rows (\d+)', logs['bin_opt'])
heads = headers('pbin')
status += check(rows['bin_opt'] == rows['text_opt'], 'binary: same optimization as with text files')
status += check(same('bin_fwd', 'bin_opt'), "binary: forward run reproduces the writer's objective")
status += check(continues('bin_restart', 'bin_opt'), 'binary: restart starts at the last iterate')
status += check(dims is not None and len(heads) == 2
                and all(h[0] == b'MrHyDEpf' and h[2] == 2 and h[4] == int(dims.group(1)) and h[6] == 4 for h in heads)
                and sum(h[5] for h in heads) == int(dims.group(2)),
                'binary: the files hold only the control rows (%s of %s)'
                % (dims.group(2) if dims else '?', dims.group(1) if dims else '?'))

# ==============================================================================
# 3. Binary across partitions: Zoltan splits the writer's control rows, the mesh splits the readers'.

for name in ('zoltan_opt', 'zoltan_fwd', 'zoltan_restart'):
  status += run(name)
split = [h[5] for h in headers('pzoltan')]
status += check(len(split) == 2 and len(heads) == 2 and split != [h[5] for h in heads],
                'partitions: the writer split the rows unlike the mesh (%s against %s)' % (split, [h[5] for h in heads]))
status += check(same('zoltan_fwd', 'zoltan_opt'), "partitions: forward run reproduces the writer's objective")
# The two runs use different Riesz maps, so only the objective column can match.
status += check(continues('zoltan_restart', 'zoltan_opt', gnorm=False),
                'partitions: restart starts at the written objective')

# ==============================================================================
# 4. Text converted to binary: a forward+adjoint run reads the text file and writes a binary one.

for name in ('conv', 'conv_fwd', 'conv_restart'):
  status += run(name)
status += check(same('conv', 'text_fwd') and same('conv_fwd', 'conv'),
                'conversion: the text and the binary file give the same objective')
status += check(continues('conv_restart', 'text_opt'), 'conversion: restart from the binary file starts at the last iterate')

# ==============================================================================
# 5. Section 4 with initial_value 1e-2, which the rows outside the control keep.

for name in ('iv_opt', 'iv_conv', 'iv_fwd', 'iv_restart'):
  status += run(name)
status += check(len(rows['iv_opt']) == 3 and len(rows['text_opt']) == 3
                and not close(rows['iv_opt'][0][0], rows['text_opt'][0][0], 1.0e-6),
                'initial value: ROL2 starts from another objective than with 0')
status += check(same('iv_conv', 'iv_opt') and same('iv_fwd', 'iv_conv'),
                'initial value: the text and the binary file give the same objective')
status += check(continues('iv_restart', 'iv_opt'), 'initial value: restart from the binary file starts at the last iterate')

# ==============================================================================
# 6. Writes during the optimization, and a last step ROL rejects.

# Both writes hold the step-1 iterate, so the files match except for the dump id.
def payload(base, r):
  b = open('%s/r%d.bin' % (base, r), 'rb').read()
  return b[:64] + b[72:]

for name in ('every_opt', 'every_fwd', 'rej_opt', 'rej_fwd'):
  status += run(name)
status += check(rows['every_opt'] == rows['bin_opt'][:2]
                and os.path.isdir('pevery.field') and os.path.isdir('pevery.field.old')
                and all(payload('pevery.field', r) == payload('pevery.field.old', r) for r in range(2))
                and same('every_fwd', 'every_opt'),
                'write frequency: same optimization, the write after step 1 matches the end-of-run write')
status += check(len(rows['rej_opt']) == 2 and not close(rows['rej_opt'][0][0], rows['bin_opt'][0][0], 1.0e-6)
                and close(obj['rej_fwd'], rows['rej_opt'][-1][0], 1.0e-6),
                'rejected last step: the file holds the last iterate, not the rejected trial point')
status += its.call('rm -rf pevery.field')
status += run('every_fwd')
status += check(same('every_fwd', 'every_opt'), 'missing set: the reader falls back to the .old set')

if its.opts.clean and not status:
  status += its.call('rm -rf mrhyde_*.log obj_*.dat *.field.*.mm *.field *.field.tmp *.field.old')

# ==============================================================================
if status == 0: print('Success.')
else:           print('Failure.')
sys.exit(status)
