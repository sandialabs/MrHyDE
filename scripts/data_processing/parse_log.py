#!/usr/bin/env python3
"""Belos iterations and TimeMonitor wall times from a MrHyDE log.

    ./parse_log.py mrhyde.log

Needs verbosity: 10.
"""

import atexit
import math
import sys
from pathlib import Path
import re

HEADER = re.compile(r"^\*+\s*Belos Iterative Solver:\s*(.*?)\s*$")
ITER = re.compile(r"^Iter\s+(\d+),")
VALUE = re.compile(r"([0-9.eE+-]+) \(")
UNCONVERGED = "WARNING: Belos linear solve did not converge"
TIME_STEP = "Beginning Time Step"
ERROR_NORM = re.compile(r"L2 norm of the error for (\S+) = (\S+)\s+\(time = (\S+)\)")
CALLS = re.compile(r"[0-9.eE+-]+ \(([0-9.eE+]+)\)")
# Belos's final summary: "Number of Iterations = 24 < 500" ("==" at the limit).
SOLVE_ITERS = re.compile(r"Number of Iterations = (\d+) [<=>]+ (\d+)")
FLOAT = r"[-+]?\d\.\d+e[-+]\d+"
TR_KEYS = ("iter", "value", "gnorm", "snorm", "delta", "nfval", "ngrad", "tr_flag", "iterCG", "flagCG")
TR_ROW = re.compile(r"^\s*(\d+)" + (r"\s+(%s)" % FLOAT) * 4 + r"\s+(\d+)" * 5 + r"\s*$")
TRAJ_SUMMARY = re.compile(r"\*\*\*\* Trajectory checkpointing: kind (\w+), steps (\d+), checkpoints (\d+), "
                          r"re-solves (\d+), predicted (\d+), stored states (\d+)"
                          r"(?:, mode ([\w-]+), disk slots (\d+), disk writes (\d+), disk reads (\d+))?")
TRAJ_KEYS = ("kind", "steps", "checkpoints", "resolves", "predicted", "stored",
             "mode", "disk_slots", "disk_writes", "disk_reads")
TRAJ_CHOICE = re.compile(r"\*\*\*\* Trajectory checkpointing choice: ([\w-]+), steps (\d+), checkpoints (\d+), "
                         r"disk slots (\d+), predicted re-solves (\d+), .* MB \((.*)\); kind (\w+), "
                         r"state bytes (\d+) ?(owned|overlapped)?(?: \((\d+) overlapped\))?.*?, "
                         r"all ranks (\d+) owned and (\d+) overlapped, RAM headroom (-?\d+) bytes, budget bound by (.+)$")
TRAJ_CHOICE_KEYS = ("mode", "steps", "checkpoints", "disk_slots", "predicted", "reason", "kind",
                    "state_bytes", "storage", "overlapped_bytes", "owned_total", "overlapped_total", "headroom", "bound")
TRAJ_RELEASE = re.compile(r"\*\*\*\* Trajectory checkpointing release: kind (\w+), (\d+) bytes "
                          r"(?:returned to the slot pool|freed) on rank 0")
ROL_BANNERS = ("Gradient check", "Hessian-vector check", "Truncated CG Trust-Region Solver")
ROL_END = "Optimization Terminated"
ROL_ROW = re.compile(r"^\s*(\d+)\s+(%s)\s+(%s)" % (FLOAT, FLOAT))
STEP_RTOL = 1.0e-6   # ROL prints seven significant digits
# "[InnerKrylov] forward sweep 1, solve 17: outer 2 | B 2 solves, 19.50 its/solve, max 20 | ..."
INNER_SOLVE = re.compile(r"^\[InnerKrylov\] (forward|adjoint) sweep (\d+), solve (\d+): outer (\d+)(.*)$")
INNER_SPLIT = re.compile(r"^(\S+) (\d+) solves(?:, ([0-9.]+) its/solve, max (\d+))?(?:, (\d+) unconverged)?$")
INNER_SWEEP = re.compile(r"^\[InnerKrylov\] (forward|adjoint) sweep (\d+): (\d+) solves$")
INNER_ROW = re.compile(r"^\s+(\S+)\s+(\d+)\s+([0-9.]+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$")
INNER_KEYS = ("solves", "its", "max", "unconverged", "cap")   # its: mean iterations per inner solve
INNER_HISTORY = re.compile(r"\[InnerKrylov\] (forward|adjoint) sweep (\d+), solve (\d+), split (\S+), inner solve (\d+)$")
EXPLICIT_MASS = re.compile(r"\[EXPLICIT-MASS\] Chebyshev mass inverse on set (\S+): .*degree (\d+)")
PCG_ITER = re.compile(r"\*{7}\s+Iter: (\d+)")

ITER_TOL_FLOOR = 2
ITER_TOL_FRAC = 0.15

TIMERS = {
    "setup": "MrHyDE::LinearAlgebraInterface::buildPreconditioner()",
    "solve": "MrHyDE::LinearAlgebraInterface::linearSolver*()",
    "fwd": "MrHyDE::SolverManager::forward()",
}


def outer_solver(lines):
    step, steps_seen = 0, {}
    for line in lines:
        if TIME_STEP in line:
            step += 1
        m = HEADER.match(line)
        if m:
            steps_seen.setdefault(m.group(1), set()).add(step)
    if not steps_seen:
        return None
    return max(steps_seen, key=lambda name: len(steps_seen[name]))


def iterations(lines):
    """Last Iter n in each outer Belos block. Inner Krylov solves are skipped,
    as are the initial-condition L2 projections that run before stepping."""
    first_step = next((i for i, l in enumerate(lines) if TIME_STEP in l), 0)
    body = lines[first_step:]
    outer = outer_solver(body)
    counts, n = [], None
    for line in body:
        m = HEADER.match(line)
        if m:
            if n is not None:
                counts.append(n)
            n = 0 if m.group(1) == outer else None
            continue
        it = ITER.match(line)
        if it and n is not None:
            n = int(it.group(1))
    if n is not None:
        counts.append(n)
    return counts


def timings(lines):
    """Max-over-ranks wall time from the TimeMonitor table."""
    out = {}
    for line in lines:
        parts = re.split(r"\s{2,}", line.rstrip(), maxsplit=1)
        if len(parts) != 2 or parts[0] not in TIMERS.values():
            continue
        v = VALUE.findall(parts[1])
        if v:
            key = next(k for k, label in TIMERS.items() if label == parts[0])
            out[key] = float(v[2] if len(v) >= 3 else v[0])
    return out


def error_norms(lines):
    """{var: [(time, L2 error), ...]} from the 'compute errors' block."""
    out = {}
    for line in lines:
        m = ERROR_NORM.search(line)
        if m:
            out.setdefault(m.group(1), []).append((float(m.group(3)), float(m.group(2))))
    return out


def timer_calls(lines, label):
    """Calls to the TimeMonitor timer 'label' (first column), or None."""
    for line in lines:
        parts = re.split(r"\s{2,}", line.rstrip(), maxsplit=1)
        if len(parts) == 2 and parts[0] == label:
            c = CALLS.findall(parts[1])
            return int(float(c[0])) if c else None
    return None


def solve_iterations(lines, limit):
    """Iterations of every Belos solve whose final summary (verbosity 8 bit) shows the limit 'limit'."""
    out = []
    for line in lines:
        m = SOLVE_ITERS.search(line)
        if m and int(m.group(2)) == limit:
            out.append(int(m.group(1)))
    return out


def explicit_mass(lines):
    """{set: degree} from the [EXPLICIT-MASS] lines of the Chebyshev mass inverse."""
    return {m.group(1): int(m.group(2)) for m in (EXPLICIT_MASS.search(l) for l in lines) if m}


def explicit_pcg_iterations(lines, sets=("Eeqn", "Beqn")):
    """{set: median iterations} of the explicit mass PCG (verbosity >= 10); a step's solves follow 'sets'."""
    steps = []
    for line in lines:
        if TIME_STEP in line:
            steps.append([])
        m = PCG_ITER.search(line)
        if m and steps:
            steps[-1].append(int(m.group(1)))
    out = {}
    for i, s in enumerate(sets):
        v = sorted(st[i] for st in steps if len(st) == len(sets))
        out[s] = (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2.0 if v else float("nan")
    return out


def inner_krylov(lines):
    """Per-solve [InnerKrylov] lines (verbosity >= 1): sweep, solve, outer, and per split INNER_KEYS except cap."""
    out = []
    for m in map(INNER_SOLVE.match, lines):
        if not m:
            continue
        splits = {}
        for s in map(INNER_SPLIT.match, m.group(5).split(" | ")[1:]):
            if s:
                splits[s.group(1)] = dict(zip(INNER_KEYS, [int(s.group(2)), float(s.group(3) or 0.0),
                                                           int(s.group(4) or 0), int(s.group(5) or 0)]))
        out.append({"sweep": (m.group(1), int(m.group(2))), "solve": int(m.group(3)),
                    "outer": int(m.group(4)), "splits": splits})
    return out


def inner_krylov_sweeps(lines):
    """Per-sweep [InnerKrylov] tables (verbosity >= 1): sweep, outer solves, and per split INNER_KEYS."""
    out = []
    for i, line in enumerate(lines):
        m = INNER_SWEEP.match(line)
        if not m:
            continue
        splits = {}
        j = i + 2   # skip the column header
        while j < len(lines) and INNER_ROW.match(lines[j]):
            g = INNER_ROW.match(lines[j]).groups()
            splits[g[0]] = dict(zip(INNER_KEYS, [int(g[1]), float(g[2])] + [int(v) for v in g[3:]]))
            j += 1
        out.append({"sweep": (m.group(1), int(m.group(2))), "solves": int(m.group(3)), "splits": splits})
    return out


def inner_krylov_history(lines):
    """Headers of an 'inner krylov history file': sweep, solve, split, and inner solve number."""
    return [{"sweep": (m.group(1), int(m.group(2))), "solve": int(m.group(3)), "split": m.group(4),
             "inner": int(m.group(5))} for m in map(INNER_HISTORY.search, lines) if m]


def trust_region_rows(lines):
    """ROL trust-region table rows after iteration 0, as dicts keyed by TR_KEYS."""
    rows = []
    for line in lines:
        m = TR_ROW.match(line)
        if m:
            g = m.groups()
            rows.append(dict(zip(TR_KEYS, [int(g[0])] + [float(v) for v in g[1:5]] + [int(v) for v in g[5:]])))
    return rows


def _typed(values, text_keys, keys):
    return dict((k, v if (v is None or k in text_keys) else int(v)) for k, v in zip(keys, values))


def trajectory_summaries(lines):
    """One dict per checkpointed reverse sweep ('report: true'), keyed by TRAJ_KEYS."""
    out = []
    for line in lines:
        m = TRAJ_SUMMARY.search(line)
        if m:
            out.append(_typed(m.groups(), ("kind", "mode"), TRAJ_KEYS))
    return out


def trajectory_choices(lines):
    """One dict per checkpointed forward sweep ('report: true'), keyed by TRAJ_CHOICE_KEYS."""
    out = []
    for line in lines:
        m = TRAJ_CHOICE.search(line.rstrip())
        if m:
            out.append(_typed(m.groups(), ("mode", "reason", "kind", "storage", "bound"), TRAJ_CHOICE_KEYS))
    return out


def trajectory_sweeps(lines):
    """(choice, summary) per reverse sweep; the choice is the last one of the same kind before it, or None."""
    last, out = {}, []
    for line in lines:
        choice = trajectory_choices([line])
        if choice:
            last[choice[0]["kind"]] = choice[0]
        summary = trajectory_summaries([line])
        if summary:
            out.append((last.get(summary[0]["kind"]), summary[0]))
    return out


def trajectory_events(lines):
    """('choice' | 'sweep' | 'release', kind, bytes released or None) per trajectory line, in log order."""
    out = []
    for line in lines:
        choice, summary, m = trajectory_choices([line]), trajectory_summaries([line]), TRAJ_RELEASE.search(line)
        if choice:
            out.append(("choice", choice[0]["kind"], None))
        elif summary:
            out.append(("sweep", summary[0]["kind"], None))
        elif m:
            out.append(("release", m.group(1), int(m.group(2))))
    return out


def rol_initial_value(lines):
    """Objective in ROL's iteration-0 status row (the one with '---' columns), or None."""
    for line in lines:
        parts = line.split()
        if parts[:1] == ["0"] and "---" in parts and len(parts) > 1:
            return float(parts[1])
    return None


def gradient_check_fd_column(lines):
    """FD-approx column of ROL's gradient-check table, as printed strings."""
    start = next((i for i, l in enumerate(lines) if l.strip() == "Gradient check"), None)
    if start is None:
        return []
    out = []
    for line in lines[start + 1:]:
        if line.startswith("[GRAD-CHECK]"):
            return out
        parts = line.split()
        if len(parts) == 4 and parts[0][0].isdigit():
            out.append(parts[2])
    return []


def rol_block(lines):
    """Non-blank lines from MrHyDE's first ROL banner through ROL's termination line."""
    start = next((i for i, l in enumerate(lines) if l.strip() in ROL_BANNERS), None)
    if start is None:
        return []
    out = []
    for line in lines[max(start - 1, 0):]:
        if line.strip():
            out.append(line.rstrip())
        if line.startswith(ROL_END):
            break
    return out


def rol_without_sections(block, titles):
    """A rol_block without the '='-bannered check sections whose titles are given."""
    out, skip, i = [], False, 0
    while i < len(block):
        if block[i].startswith("====") and i + 2 < len(block) and block[i + 2].startswith("===="):
            skip = block[i + 1].strip() in titles
            if not skip:
                out.extend(block[i:i + 3])
            i += 3
            continue
        if block[i].strip() == ROL_BANNERS[-1]:
            skip = False
        if not skip:
            out.append(block[i])
        i += 1
    return out


def rol_rows(lines):
    """(value, gnorm) of every ROL iteration row, iteration 0 included."""
    return [(float(m.group(2)), float(m.group(3))) for m in map(ROL_ROW.match, lines) if m]


def step_difference(ref, row):
    """Largest relative difference in value, gnorm and snorm of two trust_region_rows rows."""
    return max(abs(ref[k] - row[k]) / abs(ref[k]) if ref[k] != 0.0 else abs(row[k])
               for k in ("value", "gnorm", "snorm"))


def stats(log):
    """Iteration/timing dict, or None if the log is missing or has no solves."""
    log = Path(log)
    if not log.is_file():
        return None
    text = log.read_text(errors="replace")
    lines = text.splitlines()
    its = iterations(lines)
    if not its:
        return None
    out = {
        "solves": len(its),
        "mean": sum(its) / len(its),
        "max": max(its),
        "unconv": text.count(UNCONVERGED),
        "setup": 0.0,
        "solve": 0.0,
        "fwd": 0.0,
    }
    out.update(timings(lines))
    return out


def band(ref, iter_tol=None):
    """Accepted +/- window around a reference iteration count."""
    if iter_tol is not None:
        return iter_tol
    return max(ITER_TOL_FLOOR, int(math.ceil(ITER_TOL_FRAC * ref)))


def check(solves, mean, imax, log="mrhyde.log", iter_tol=None, res=None,
          label="iteration counts"):
    """Regression check against recorded counts. 0 on match, 1 with a reason printed.
    'label' names the Results row, so one test can check several decks."""
    fail = []
    s = stats(log)
    if s is None:
        print("Failure: %s has no Belos solves. Is verbosity 10 set?" % log)
        if res is not None:
            res.add(False, label, "no Belos solves in %s" % log)
        return 1

    # Exact, not a band: a short count means the time loop died early.
    if s["solves"] != solves:
        fail.append("solves %d, expected %d" % (s["solves"], solves))
    if s["unconv"]:
        fail.append("%d of %d solves hit the iteration limit" % (s["unconv"], s["solves"]))
    mean_tol, max_tol = band(mean, iter_tol), band(imax, iter_tol)
    if abs(s["mean"] - mean) > mean_tol:
        fail.append("mean iters %.2f, expected %.2f +/- %d" % (s["mean"], mean, mean_tol))
    if abs(s["max"] - imax) > max_tol:
        fail.append("max iters %d, expected %d +/- %d" % (s["max"], imax, max_tol))

    detail = "; ".join(fail) if fail else ("%d solves, mean %.2f (+/- %d), max %d (+/- %d)"
                                           % (s["solves"], s["mean"], mean_tol, s["max"], max_tol))
    if res is not None:
        res.add(not fail, label, detail)
        return 0
    for reason in fail:
        print("Failure: " + reason)
    if fail:
        return 1
    print("Success.  " + detail)
    return 0


def main():
    logs = sys.argv[1:]
    if not logs:
        sys.exit(__doc__)
    # Keep the tail of the path: it is the part that differs between runs.
    w = min(max(len(x) for x in logs), 60)
    short = lambda x: x if len(x) <= w else "..." + x[3 - w:]

    fmt = "%-*s %7s %7s %5s %7s %8s %8s %8s"
    print(fmt % (w, "log", "solves", "mean", "max", "unconv",
                 "setup s", "solve s", "fwd s"))
    for log in logs:
        s = stats(log)
        if s is None:
            print(fmt % ((w, short(log)) + ("-",) * 7))
            continue
        print(fmt % (w, short(log), s["solves"], "%.2f" % s["mean"], s["max"],
                     s["unconv"], "%.2f" % s["setup"], "%.2f" % s["solve"],
                     "%.2f" % s["fwd"]))


if __name__ == "__main__":
    main()


class Results:
    """PASS/FAIL rows for one test, echoed to stdout and to mrhyde.results."""

    def __init__(self, path="mrhyde.results"):
        self.path, self.rows, self.written = path, [], False
        # its.call() exits the process on a failed run, so write on the way out.
        atexit.register(self._on_exit)

    def _on_exit(self):
        if not self.written:
            self.add(False, "run aborted", "exited before all checks ran")
            self.write()

    def add(self, ok, label, detail=""):
        self.rows.append((bool(ok), label, detail))

    def write(self):
        self.written = True
        bad = sum(1 for ok, _, _ in self.rows if not ok)
        lines = ["%-4s %-26s %s" % ("PASS" if ok else "FAIL", label, detail)
                 for ok, label, detail in self.rows]
        lines.append("%d of %d checks failed" % (bad, len(self.rows)))
        Path(self.path).write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        return bad

