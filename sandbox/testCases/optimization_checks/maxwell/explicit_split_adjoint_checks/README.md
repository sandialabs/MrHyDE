# Explicit E/B split: adjoint checks (full version)

Checks the AD-free discrete adjoint of the fully explicit E/B split (`fully explicit: true`,
`Eeqn`/`Beqn` physics sets) with ROL2's gradient, Hessian-vector, symmetry, algebraic and
secant checks, plus the split's own
operator checks (`explicit adjoint operator check: true`). The suite runs a shorter
version, `regression/maxwell/explicit_split_adjoint_checks` (25 steps, without the
finite-difference Hessian-vector table and the symmetry check); this one runs 100 steps
and all of them.

Problem: 3D Maxwell on a z-slab of 9 blocks (2 x 2 x 4 hexes each, periodic in x and y),
4 ranks along z. An H(curl) control enters as `curl(ctrl_current)` in blocks 3 and 5, a
Gaussian current pulse drives block 4 (window |z| < 4e-6, multiplied by `src_gate`), and both end blocks have a cubic absorbing
conductivity. Objective: EM energy in the six blocks without control or source, plus l2 and curl
regularization of the control. 100 steps of 1e-15 s (CFL number 0.076 of the limit 4).

| Deck | Scheme | z ends |
| --- | --- | --- |
| `input_flag.yaml` | `explicit split second order: true` | PEC |
| `input_fwe_pec.yaml` | first-order split (FWE on both sets) | PEC |
| `input_fwe_natural.yaml` | first-order split | no Dirichlet condition |

## Running

```bash
ln -sf <path-to-build>/src/mrhyde mrhyde && ./run_check.sh
MRHYDE_BIN=<absolute-path-to-build>/src/mrhyde ./run_check.sh   # or skip the link
```

About 45-50 s on 4 cores. Logs go to `logs/`; `check_logs.py` reads them, prints PASS or FAIL
per deck, and `run_check.sh` exits with the number of failed decks.

## Pass bar

Every deck must reach, at round-off or at the finite-difference floor:

| Line | Bar |
| --- | --- |
| `[GRAD-CHECK]`, `[HESSVEC-CHECK]` (central differences) | best rel_err <= 1e-8, at a step h > 0 |
| `[HV-ZERO]` | exactly 0 |
| `[HV-BILINEARITY]`, `[SECANT-IDENTITY]` | relative <= 1e-12 |
| `[HV-RAYLEIGH]` | both values > 0 |
| ROL Hessian symmetry check | abs error / value <= 1e-12 |
| `[EXPLICIT-ADJOINT-CHECK]` | every relative difference <= 1e-12 (the CFL number and averaged-loss lines are reported, not checked) |
| `forward E step` lines | \|dE\| > 0 in every line, also at zero control, so the source is on |
| `[EXPLICIT-SRC-GATE]` | printed exactly once: with `src_gate` = 0 the residual at zero state and control was 0 at every step of the first sweep |

The h > 0 condition matters: when every finite difference is NaN, ROL's best error
stays at its initial value 0 with h = 0, which a bare threshold would pass.

Typical values: gradient check 4e-15 to 6e-14, Hessian-vector check 1.2e-16,
symmetry below 5e-16, worst operator check 8e-14.

The source window has to contain Gauss points: block 4's cells put them at |z| = 0.47e-6
to 3.97e-6, so a window of |z| < 0.404e-6 would make the source identically 0, and the
checks could not tell whether the adjoint removes it.
