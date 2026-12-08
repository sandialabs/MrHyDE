#!/bin/bash
# Runs the checkpointing decks on 4 ranks, then checks the logs (see README.md).
# Exit status 0 only if every check passes.

cd "$(dirname "$0")"

NPROCS=4
MRHYDE="${MRHYDE_BIN:-./mrhyde}"
DECKS="stored c3 c10 guard_opcheck"

mkdir -p logs
for name in $DECKS; do
  echo "=== ${name} ==="
  mpiexec -n "$NPROCS" "$MRHYDE" "input_${name}.yaml" > "logs/${name}.log" 2>&1
  echo $? > "logs/${name}.exit"
done

python3 check_logs.py
