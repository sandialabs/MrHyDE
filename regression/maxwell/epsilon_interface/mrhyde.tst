#!/usr/bin/env python3

import os
import sys
sys.path.append("../../scripts")
sys.path.append("../../../scripts/data_processing")
from mrhyde_test_support import *
from parse_log import Results, error_norms_total

its = mrhyde_test_support('''Maxwell permittivity interface: a plane pulse crossing from eps = 1 into eps = 4
must match the exact Fresnel pulses, in one block and in two, a pulse entering a matched half-space
must not reflect and must leave through the ABC, and a deck without one constant reference
permittivity must stop.''')
its.opts.verbose = True

#TESTING active
#TESTING -n 1
#TESTING -k regression,Maxwells,HCURL,HDIV,permittivity

T_END = 0.9
# L2 error windows at T_END; dividing by the local eps instead gives errors two orders larger
LIMITS = {"E": 1.5e-4, "B": 1.5e-3}
MATCHED_END = 1.0
# matched half-space: any reflection, at the interface or the ABC, leaves an error two orders larger
MATCHED_LIMIT = 3.0e-4


def final_errors(log):
    """{var: L2 error over all blocks at T_END}, or None if the run stopped early."""
    err = error_norms_total(open(log).read().splitlines())
    if any(var not in err or abs(err[var][-1][0] - T_END) > 1e-9 for var in LIMITS):
        return None
    return {var: err[var][-1][1] for var in LIMITS}


def without_key(src, dst):
    with open(src) as f:
        lines = [l for l in f if "reference permittivity" not in l]
    with open(dst, "w") as f:
        f.writelines(lines)


res = Results()
status = 0
try:
    for deck, log in (("input.yaml", "mrhyde.log"), ("input_blocks.yaml", "mrhyde_blocks.log"),
                      ("input_matched.yaml", "mrhyde_matched.log")):
        status += its.call("mpiexec -n 1 ../../mrhyde %s >& %s" % (deck, log))
    for deck, log in (("input.yaml", "mrhyde_nokey.log"), ("input_blocks.yaml", "mrhyde_blocks_nokey.log")):
        without_key(deck, "input_nokey.yaml")
        its.call("mpiexec -n 1 ../../mrhyde input_nokey.yaml >& %s" % log, ignore_status=True)
finally:
    if os.path.exists("input_nokey.yaml"):
        os.remove("input_nokey.yaml")

for log, label in (("mrhyde.log", "one block"), ("mrhyde_blocks.log", "two blocks")):
    err = final_errors(log)
    for var, limit in sorted(LIMITS.items()):
        res.add(err is not None and err[var] < limit, "%s, %s error" % (label, var),
                "run did not finish" if err is None else "%.3e at t = %g, limit %.1e" % (err[var], T_END, limit))

err = error_norms_total(open("mrhyde_matched.log").read().splitlines())
done = all(var in err and abs(err[var][-1][0] - MATCHED_END) < 1e-9 for var in ("E", "B"))
peak = max(e for _, e in err["E"]) if done else None
res.add(done and peak < MATCHED_LIMIT, "matched half-space, no reflection",
        "run did not finish" if not done else "max E error %.3e, limit %.1e" % (peak, MATCHED_LIMIT))
end = {var: err[var][-1][1] for var in ("E", "B")} if done else None
res.add(done and max(end.values()) < MATCHED_LIMIT, "matched half-space, pulse leaves through the ABC",
        "run did not finish" if not done else "E %.3e, B %.3e at t = %g, limit %.1e"
        % (end["E"], end["B"], MATCHED_END, MATCHED_LIMIT))

for log, label, text in (("mrhyde_nokey.log", "expression needs the key", "is not a plain number"),
                         ("mrhyde_blocks_nokey.log", "blocks must agree", "use different reference permittivities")):
    found = text in open(log).read()
    res.add(found, label, "stopped with '%s'" % text if found else "no '%s' in %s" % (text, log))

sys.exit(status + res.write())
