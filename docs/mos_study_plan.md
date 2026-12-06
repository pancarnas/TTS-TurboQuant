# MOS listening study — plan (Qualtrics)

Return to this after the main experiments. Objective metrics (CER/WER/spk-sim)
are proxies; this adds the subjective/perceptual dimension and lets us show the
objective metrics predict perception.

## What it must establish
1. Recommended config **K4V2@0** is perceptually close to fp16 (small MOS drop).
2. Aggressive **K2V2@0** is perceptually worse (the objective collapse is heard).
3. **MOS correlates with CER/WER** (objective predicts perceptual).

## Systems (6) — VALL-E, pl0 audio, seed 0
| system | role |
|---|---|
| natural (ground-truth recording) | upper anchor + attention check |
| fp16 | baseline (no compression) |
| K4V4@0 | near-lossless |
| K4V2@0 | recommended sweet spot |
| K3V3@0 | the "dominated" config |
| K2V2@0 | aggressive / collapse edge (lower anchor) |

## Stimuli
- Source group: **librispeech_pc** (only set with ground-truth audio for the natural anchor).
- **12 sentences** x 6 systems = **72 clips**. Clean, medium length (4-9 s),
  low fp16 CER (avoid pathological items).
- RMS loudness-normalized, anonymized clip ids, order shuffled.
- Caveat: natural anchor is 16 kHz LibriSpeech resampled to 24 kHz (band-limited
  vs synthetic) — use as attention check / rough upper anchor, note in writeup.

## Build (tooling ready)
- `tools/prepare_mos_study.py` → `mos_study/` (clips/, manifest.csv, README).
  ```
  python tools/prepare_mos_study.py --scores results/grid_pl0_scores.csv \
    --audio-dir models/VALL-E-X/benchmarks/outputs/grid_pl0 \
    --data-dir data --n-sentences 12 --out mos_study
  ```
- `manifest.csv` maps clip_id -> sentence_idx, system, text, orig_cer, orig_wer.

## Qualtrics setup
- Upload 72 clips (Library) or host + embed by URL.
- One question/clip: audio player + 5-point ACR (1 Bad .. 5 Excellent),
  "Rate the naturalness/quality of this speech."
- Randomize question order (or 12 per-sentence blocks + block randomization to
  avoid same-sentence adjacency).
- Attention checks: natural should score high, K2V2@0 low; drop listeners
  failing both.
- ~72 clips ≈ 20-25 min; if too long, --n-sentences 6 -> two 36-clip groups.
- Target ~15-20 valid listeners.

## Analysis (to build later: analyze_mos.py)
- Per-system MOS (mean ± CI): expect natural > fp16 ≈ K4V4 ≈ K4V2 > K3V3 > K2V2.
- MOS(K4V2) vs MOS(fp16): sweet spot near-lossless.
- MOS-vs-CER scatter (from manifest orig_cer): objective predicts perceptual.
- Takes Qualtrics CSV export + manifest.csv.

## Open choices (defaults chosen)
- pl0 audio (deployment config) [default] vs pl2.
- Naturalness only [default] vs + speaker-similarity second rating.
