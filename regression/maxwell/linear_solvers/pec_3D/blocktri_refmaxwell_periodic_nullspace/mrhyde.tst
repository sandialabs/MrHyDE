#!/usr/bin/env python3

import re
import sys
sys.path.append("../../../../scripts")
sys.path.append("../../../../../scripts/data_processing")
from mrhyde_test_support import *
from trilinos_env import enable_trilinos_debug
from parse_log import check, Results

its = mrhyde_test_support('''RefMaxwell on a cavity periodic in z, refined in h at a large fixed dt.
D0 times the nodal coordinates wraps across the periodic face and misses the constant z field, so
MrHyDE supplies the edge nullspace. The off deck ('periodic edge nullspace: false') runs with MueLu's own.''')
its.opts.verbose = True

#TESTING active
#TESTING -n 4
#TESTING -k regression,maxwell,HCURL,HDIV,blocktriangular,schur,schur_hcurl,refmaxwell,crossrun,periodic

# (mean, max) iterations of the two solves on each mesh; the off deck uses MueLu's own nullspace.
CASES = [("N8x8x4", 12.0, 12, True), ("N16x8x4", 15.5, 16, True), ("N24x12x6", 17.0, 17, True),
         ("N16x8x4_off", 44.0, 44, False)]

res = Results()
status = enable_trilinos_debug(tpetra=False)
for deck, mean, imax, supplied in CASES:
    name = deck.replace("_off", " flag off")
    log = "mrhyde_%s.log" % deck
    status += its.call("mpiexec -n 4 ../../../../mrhyde input_%s.yaml >& %s" % (deck, log))
    text = open(log).read()
    built = tuple(int(re.search(r"^ %s = (\d+)$" % n, text, re.M).group(1))
                  for n in ("NX", "NY", "NZ"))
    want = tuple(int(n) for n in deck.split("_")[0][1:].split("x"))
    res.add(built == want, "%s mesh built" % name,
            "NX/NY/NZ %s, expected %s" % (built, want))
    muelu = "building edge nullspace" in text
    if supplied:
        res.add(not muelu, "%s nullspace supplied" % name,
                "from element-local coordinates" if not muelu
                else "MueLu built D0 times coords itself, which is wrong across the periodic face")
    else:
        res.add(muelu, name, "MueLu built D0 times coords itself")
    check(solves=2, mean=mean, imax=imax, log=log, res=res, label="%s iteration counts" % name)

sys.exit(status + res.write())
