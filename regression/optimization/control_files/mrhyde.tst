#!/usr/bin/env python3
#-------------------------------------------------------------------------------

import sys, os, re
sys.path.append("../../scripts")
from mrhyde_test_support import *

# ==============================================================================
# Parsing input

desc = ''' A control written at the end of a ROL2 run gives the same objective when a forward
run reads it, and a ROL2 run restarted from it continues where the first one stopped. '''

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
rows, obj = {}, {}
for name in ('opt', 'fwd', 'restart'):
  log = 'mrhyde_%s.log' % name
  status += its.call('mpiexec -n 2 ../../mrhyde input_%s.yaml >& %s' % (name, log))
  its.clean_log(log)
  rows[name] = [(float(j), float(g)) for i, j, g in ROW.findall(open(log, errors='replace').read())]
  dat = 'obj_%s.dat' % name
  obj[name] = float(open(dat).read()) if os.path.exists(dat) else float('nan')

ok = len(rows['opt']) == 3 and len(rows['restart']) == 2
status += check(ok, 'ROL rows: 3 in the first run, 2 in the restart (%d, %d)' % (len(rows['opt']), len(rows['restart'])))
status += check(ok and obj['opt'] < rows['opt'][0][0], 'the first run moved the control')
status += check(close(obj['fwd'], obj['opt'], 1.0e-10),
                'forward run on the read control: same objective as the run that wrote it')
status += check(ok and close(rows['restart'][0][0], rows['opt'][-1][0], 1.0e-6)
                and close(rows['restart'][0][1], rows['opt'][-1][1], 1.0e-6),
                'restart starts at the last iterate (printed objective and gradient norm)')
status += check(obj['restart'] < obj['fwd'], 'restart lowers the objective further')

if its.opts.clean and not status:
  status += its.call('rm -f mrhyde_*.log obj_*.dat popt.field.*.mm')

# ==============================================================================
if status == 0: print('Success.')
else:           print('Failure.')
sys.exit(status)
