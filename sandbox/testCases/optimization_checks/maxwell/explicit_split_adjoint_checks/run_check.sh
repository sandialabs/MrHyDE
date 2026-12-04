#!/bin/bash
# Runs the three adjoint check decks on 4 ranks, then checks the logs (see README.md).
# Exit status 0 only if every deck passes.

cd "$(dirname "$0")"

NPROCS=4
MRHYDE="${MRHYDE_BIN:-./mrhyde}"
DECKS="flag fwe_pec fwe_natural"

mkdir -p logs
for name in $DECKS; do
  echo "=== ${name} ==="
  mpiexec -n "$NPROCS" "$MRHYDE" "input_${name}.yaml" > "logs/${name}.log" 2>&1
  echo $? > "logs/${name}.exit"
done

python3 check_logs.py $DECKS
