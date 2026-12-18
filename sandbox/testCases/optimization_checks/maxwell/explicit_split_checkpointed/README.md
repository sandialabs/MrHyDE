# Explicit E/B split: Revolve checkpointing (full version)

Checks that the explicit split adjoint gives the same derivatives when it recomputes the
forward and tangent states from Revolve checkpoints (`forward state recovery type:
checkpointing`, `number of checkpoints: c`) as when it stores every state. The suite runs
a shorter version, `regression/maxwell/explicit_split_checkpointed` (25 steps, 1, 3 and
10 checkpoints, without the finite-difference Hessian-vector table and the symmetry
check); this one runs 100 steps with both.

Problem: the slab deck of `../explicit_split_adjoint_checks` with the second-order split
(`explicit split second order: true`), 100 steps, 4 ranks, source on.

| Deck | State recovery |
| --- | --- |
| `input_stored.yaml` | every state stored (reference) |
| `input_c3.yaml` | 3 checkpoints |
| `input_c10.yaml` | 10 checkpoints |
| `input_guard_opcheck.yaml` | 3 checkpoints with `explicit adjoint operator check: true` (must stop) |

One checkpoint is left out here: it re-solves (N-1)(N-2)/2 = 4851 steps per reverse sweep
(about 2-3 minutes for this deck). The 25-step suite version covers it.

## Running

```bash
ln -sf <path-to-build>/src/mrhyde mrhyde && ./run_check.sh
MRHYDE_BIN=<absolute-path-to-build>/src/mrhyde ./run_check.sh   # or skip the link
```

About 45-60 s on 4 idle cores. Logs go to `logs/`; `check_logs.py` reads them, prints
PASS or FAIL per check, and `run_check.sh` exits with the number of failures.

## Pass bar

1. Every check line ROL prints (gradient and Hessian-vector tables, symmetry, the
   algebraic and secant lines) is identical, character for character, to the stored run.
   The stored run prints the `[EXPLICIT-SRC-GATE]` line exactly once, so the checkpointed
   runs must too.
2. Each reverse sweep's `**** Trajectory checkpointing:` line reports 100 steps and c
   checkpoints, re-solves exactly p(100, c) - 99 steps (391 for c = 3, 123 for c = 10),
   and leaves no E or B state in storage.
3. The operator-check deck stops with nonzero exit and the message
   `'explicit adjoint operator check' reads the stored forward states`.
