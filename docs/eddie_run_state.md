# Eddie run state + re-run plan (as of 2026-07-27)

Local notes — what data exists on Eddie, the open Japanese-preset issue, and
the re-run plan if we redo with a matched-language preset.

## ⚠️ CRITICAL OPEN ISSUE: voice preset was Japanese
All VALL-E runs used `--preset alan.npz`, which is **lang_code=1 (Japanese)**.
So English LibriSpeech text was synthesized with a **Japanese voice prompt,
cross-lingual** (prompt_language="ja", text_language="en"). This very likely
inflates WER/CER (VALL-E-X cross-lingual is much harder → skips/hallucination),
independent of quantization. fp16 baseline WER ~0.38 is suspiciously high and is
probably driven by this.
- **Fix:** re-run with an English preset. Best match = `librispeech_1.npz`
  (lang_code=2, en, LibriSpeech speaker). Alternatives: vctk_1..4, neutral,
  acou_1..4 (all en).
- **A/B CONFIRMED (2026-07-27):** fp16, 30 librispeech sentences —
  en `librispeech_1.npz` CER 0.040 / WER 0.075  vs  ja `alan.npz` CER 0.237 /
  WER 0.397. ~5x WER inflation. VALL-E-X is actually strong (7.5% WER).
  => FULL VALL-E RE-RUN with the English preset is required; conclusions may
  change (quantization damage was masked at the noisy 0.40 baseline).
  run_vallex_perm.sh now defaults --preset librispeech_1.npz (arg 9).
- **Cross-model fairness TODO:** check what reference Qwen used (`--voice-mode
  clone`). If Qwen got a matched English ref while VALL-E got Japanese alan, the
  cross-model comparison handicapped VALL-E.

## Completed data on Eddie (ALL under Japanese alan preset — caveat above)
Scores/CSVs in `results/`:
- `grid_pl2_scores.csv`, `grid_pl0_scores.csv` — full 28-config bit×rw grid
  (K,V∈{4,3,2}×rw∈{0,64,128}+fp16), 6160 wavs each, CER/WER/spk_sim. seed 0.
- `grid_ppl_pl{2,0}.csv` — teacher-forced NLL/PPL/KL/first-flip (librispeech, AR).
- `grid_div_pl{2,0}.csv` — per-layer attention divergence (attn_js, cos_k/v, ...).
- `master_pl{2,0}.csv` — merged all-metrics per config (merge_metrics.py).
- `seed_pl0_scores.csv`, `seed_pl2_scores.csv` — MULTI-SEED (5 configs
  fp16/K4V4@0/K4V2@0/K3V3@0/K2V2@0 × 3 seeds × 220), 3300 wavs each, scored. DONE.
- `qwen_div_seed{0,1,2}.csv` — Qwen counterfactual per-layer divergence, 3 seeds,
  configs fp16/K4V4@0/K4V3@0/K3V3@0/K4V2@0/K2V2@0, pl0. DONE.
- Earlier campaign: `vallex_wav_scores.csv` (15-arm ar/nar/both incl libritts_long),
  `wav_scores.csv` (Qwen), `kv_attn_100pg_noprotect.csv` (Qwen divergence @24/@0),
  `combined_summary.csv`, `vallex_ppl.csv`, `vallex_attn_divergence.csv`.

Wavs on disk:
- `models/VALL-E-X/benchmarks/outputs/` — root (15-arm campaign + long), plus
  subdirs `grid_pl0/`, `grid_pl2/`, `seed_pl0/`, `seed_pl2/`, smoke dirs.
- `models/Qwen3-TTS/benchmarks/outputs/` — Qwen wavs (seeds 0/1/2, @0 configs +
  earlier @24 set).

## Pending (regardless of re-run decision)
1. **Score Qwen multi-seed wavs** (1 GPU job — generated but not scored):
   `score_wav_dir.py --audio-dir models/Qwen3-TTS/benchmarks/outputs
    --out results/qwen_seed_scores.csv --resume`
2. **aggregate_seeds.py** on seed_pl0/pl2 scores → VALL-E error bars (no GPU).
3. **Mechanism port** — Qwen teacher-forced (airtight cross-model divergence +
   Qwen PPL). Qwen's existing divergence is fp16-counterfactual; VALL-E's is
   teacher-forced-accumulated → modes differ.
4. **MOS study** (docs/mos_study_plan.md) — prepare_mos_study.py ready.

## Re-run plan IF the English-preset A/B confirms WER inflation
Redo the VALL-E runs with `--preset librispeech_1.npz` (add `--preset` to the
run wrapper if not exposed; benchmark takes `--preset`). Order:
1. Grid: `run_vallex_perm.sh` full 28 configs, pl2 + pl0, --preset librispeech_1.npz.
   (needs the run wrapper to pass --preset — currently hardcoded to default alan.)
2. Multi-seed: 5 headline configs × 3 seeds × pl0/pl2, English preset.
3. PPL + divergence: vallex_ppl_divergence.py (takes --preset), English preset.
4. Long-form: optional, English preset.
Then re-score, re-run aggregate_seeds / merge_metrics / plot_* / trade-off.
Qwen: only re-run if its reference was ALSO mismatched (check first).

## Tools built (committed, all on GitHub main)
score_wav_dir, combined_summary, kv_grid, make_figures, plot_kv_pl, plot_tradeoff,
rw_analysis, aggregate_seeds, merge_metrics, length_summary, table_image,
wer_diagnostic, collect_listen, decode_preset, prepare_mos_study,
run_vallex_perm.sh, vallex_ppl_divergence.py.

## Key commands reference
- Multi-seed run: `bash scripts/eddie/run_vallex_perm.sh N MAXPG GROUPS TAG CFGS PL SUBDIR SEEDS`
- Qwen divergence+audio: `kv_attn_divergence_experiment.py --configs ... --seed S`
  (wrap in `bash -c 'unset HF_HUB_OFFLINE; python ...'` — offline breaks tokenizer;
   pass command on ONE line — multi-line backslashes inside quotes break argparse.)
- Login-node python needs: OPENBLAS_NUM_THREADS=1 etc. (OpenBLAS thread limit).
