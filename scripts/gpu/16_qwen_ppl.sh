#!/bin/bash
# Teacher-forced PPL + KL for the Qwen3-TTS talker, one cell per output file.
# Qwen counterpart of 12_vallex_ppl.sh; protocol and columns in
# models/Qwen3-TTS/benchmarks/qwen_ppl.py. Same nine configs as VALL-E so the
# two tables line up; protected_layers 0 like every key-fix run.
#
#   CELLS="pm4 g32pre g32pp" bash scripts/gpu/16_qwen_ppl.sh
#   smoke: IDXFILE= MAXPG=2 CELLS=pm4 CFGS=K3V3@0 bash scripts/gpu/16_qwen_ppl.sh
#   error bars (the pass is deterministic; only the rotation matrices can vary):
#   for RS in 43 44; do RSEED=$RS CELLS="pm4 g32pp" CFGS="K4V4@0,K3V3@0,K4V2@0,K2V2@0" bash scripts/gpu/16_qwen_ppl.sh; done
#
# Knobs: CELLS, CFGS, IDXFILE (default the 195-sentence MOS list; set it empty
# to fall back to MAXPG sentences), MAXPG, RSEED (rotation seed, default 42 =
# the existing files; any other value writes results/qwen_ppl_<cell>_rs<RSEED>.csv
# so the seed-42 files are never appended to).
# Outputs: results/qwen_ppl_<cell>[_rs<RSEED>].csv, logs/qwen_ppl_<cell>[_rs<RSEED>].log
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate 2>/dev/null || true
source scripts/gpu/_ensure_env.sh   # pins $PY, self-heals a stripped venv
source scripts/gpu/_cells.sh
mkdir -p results logs
unset HF_HUB_OFFLINE 2>/dev/null || true

CELLS="${CELLS:-pm4 g32pre g32pp}"
CFGS="${CFGS:-K4V4@0,K4V3@0,K4V2@0,K3V4@0,K3V3@0,K3V2@0,K2V4@0,K2V3@0,K2V2@0}"
IDXFILE="${IDXFILE-docs/qwen_mos_idx_list.txt}"
MAXPG="${MAXPG:-100}"
RSEED="${RSEED:-42}"
EXTRA="--rotation-seed $RSEED"
[ -n "$IDXFILE" ] && EXTRA="$EXTRA --idx-file $IDXFILE"
TAG=""
[ "$RSEED" != "42" ] && TAG="_rs${RSEED}"

for CELL in $CELLS; do
  FLAGS="$(cell_flags "$CELL")"
  echo "### ppl cell=$CELL rotation_seed=$RSEED flags='$FLAGS' ###"
  "$PY" models/Qwen3-TTS/benchmarks/qwen_ppl.py \
    --data-dir data --groups librispeech_pc --max-per-group "$MAXPG" \
    --configs "$CFGS" --protected-layers 0 --device cuda \
    --out "results/qwen_ppl_${CELL}${TAG}.csv" --resume $FLAGS $EXTRA \
    2>&1 | tee "logs/qwen_ppl_${CELL}${TAG}.log"
done
echo "qwen teacher-forced PPL done — see results/qwen_ppl_<cell>.csv"
