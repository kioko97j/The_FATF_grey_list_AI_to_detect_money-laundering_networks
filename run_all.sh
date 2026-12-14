#!/usr/bin/env bash
# Full experiment set. Every step is resumable: finished runs are skipped if you start it again.
# Usage: bash run_all.sh [dataset] [python]
D=${1:-small_hi}; PY=${2:-python}; export PYTHONWARNINGS=ignore; set -e
[ -f data/simulated/$D/transactions.parquet ] || $PY run.py simulate --data $D
[ -f results/$D/baselines.json ] || $PY run.py baselines --data $D --seeds 5
for S in 1 3; do
  if [ $S = 1 ]; then M=GIN,GAT,PNA,Multi-GNN,MuleGNN,MuleGNN-hybrid; else M=GIN,GAT,Multi-GNN,MuleGNN,MuleGNN-hybrid; fi   # PNA is 2-3x slower: one seed
  $PY run.py gnn --data $D --seeds $S --models $M
  if [ $S = 1 ]; then $PY run.py explain --data $D; fi
  $PY run.py federated --data $D --seeds $S
  $PY run.py ablation --data $D --seeds $S
  $PY run.py report --data $D > /dev/null
  echo "=== all steps finished with $S seed(s)"
done
