#!/usr/bin/env bash
# Full reproduction: benchmark -> SAC training -> evaluation -> figures -> data workbook.
# Writes fresh results into results_rerun/ so that the shipped data stay untouched.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=results_rerun; mkdir -p $OUT/benchmark $OUT/sac $OUT/simstudy
python src/constraint_layer_benchmark.py $OUT/benchmark
for s in 0 1 2 3 4; do python src/train_sac.py $s 40000 $OUT/sac; done
python src/eval_all.py $OUT/simstudy $OUT/sac 30
echo "Fresh results are in $OUT/. To rebuild figures from them, copy them over data/ (and models/sac/) and run:"
echo "  python scripts/make_figs_schematic.py; python scripts/make_figs_benchmark.py; python scripts/make_figs_simstudy.py; python scripts/build_datapack_xlsx.py"
