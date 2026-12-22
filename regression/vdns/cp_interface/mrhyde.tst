#!/usr/bin/env python3

import os
import sys
sys.path.append("../../scripts")
sys.path.append("../../../scripts/data_processing")
from mrhyde_test_support import *
from parse_log import Results, error_norms_total

its = mrhyde_test_support('''VDNS cp interface: steady conduction through layers with different cp must give the
straight-line temperature, whether cp jumps or varies smoothly, in one block or two, and a deck
without one constant reference cp must stop.''')
its.opts.verbose = True

#TESTING active
#TESTING -n 1
#TESTING -k regression,VDNS,energy,cp

# L2 error window for T: linear elements reproduce the exact straight line, so only round-off may remain
T_LIMIT = 1.0e-8
DECKS = (("input.yaml", "mrhyde.log", "cp jump"),
         ("input_smooth.yaml", "mrhyde_smooth.log", "smooth cp"),
         ("input_blocks.yaml", "mrhyde_blocks.log", "two blocks"))


def t_error(log):
    """L2 error of T over all blocks at the last printed time, or None if the run stopped early."""
    err = error_norms_total(open(log).read().splitlines())
    return err["T"][-1][1] if "T" in err else None


def without_key(src, dst):
    with open(src) as f:
        lines = [l for l in f if "reference cp" not in l]
    with open(dst, "w") as f:
        f.writelines(lines)


res = Results()
status = 0
try:
    for deck, log, _ in DECKS:
        status += its.call("mpiexec -n 1 ../../mrhyde %s >& %s" % (deck, log))
    for deck, log in (("input.yaml", "mrhyde_nokey.log"), ("input_blocks.yaml", "mrhyde_blocks_nokey.log")):
        without_key(deck, "input_nokey.yaml")
        its.call("mpiexec -n 1 ../../mrhyde input_nokey.yaml >& %s" % log, ignore_status=True)
finally:
    if os.path.exists("input_nokey.yaml"):
        os.remove("input_nokey.yaml")

for _, log, label in DECKS:
    e = t_error(log)
    res.add(e is not None and e < T_LIMIT, "%s, T error" % label,
            "run did not finish" if e is None else "%.3e, limit %.1e" % (e, T_LIMIT))

for log, label, text in (("mrhyde_nokey.log", "expression needs the key", "is not a plain number"),
                         ("mrhyde_blocks_nokey.log", "blocks must agree", "different reference cp values")):
    found = text in open(log).read()
    res.add(found, label, "stopped with '%s'" % text if found else "no '%s' in %s" % (text, log))

sys.exit(status + res.write())
