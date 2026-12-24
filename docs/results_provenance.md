# Results provenance — what came from where (clean clone campaign)

Reference map for the VALL-E-X vs Qwen KV-quant experiments, so every number in
the thesis traces back to a file and the command that made it.

**Protocol:** per-item zero-shot voice cloning (`--voice-mode clone`),
LibriSpeech-PC only (the one group with per-item reference audio), pl0 = the
deployment operating point, seed 0 for grids, seeds 0/1/2 for the headline
"seed" runs. Clean English baseline — fp16 WER **0.093**, teacher-forced PPL
**22.76**. The old **Japanese-preset** runs (fp16 WER ~0.38) are wrong and
parked in `results_preclone_archive_20260728/` — never cite them.

## Where things live
- **Eddie** (cluster): raw wavs (`models/VALL-E-X/benchmarks/outputs/{seed,grid}_cl_pl{0,2}/`),
  raw per-shard divergence CSVs, LibriSpeech data. Big files stay here.
- **Laptop** (`results/`, git-ignored): the small score/summary CSVs + figures pulled
  down for analysis and writing. Everything below is on the laptop unless marked *(Eddie)*.

## Generation (Eddie)
| what | how | output |
|---|---|---|
| Clone wavs + attention divergence | `benchmark_vallex_real.py` via `scripts/eddie/run_vallex_perm.sh`, `--voice-mode clone --record-divergence` (jobs `vx_{seed,grid}_cl_pl{0,2}`) | `outputs/{seed,grid}_cl_pl{0,2}/*.wav` *(Eddie)*, `results/vallex_{run}_div_shard*.csv` *(Eddie)* |
| Teacher-forced perplexity | `models/VALL-E-X/benchmarks/vallex_ppl_divergence.py --preset librispeech_1.npz --step-stride 16` (9 rw0 configs + fp16) | `results/vallex_ppl_cl.csv`, `results/vallex_ppl_div_cl.csv` *(Eddie)* |
| Qwen wavs (pre-existing) + divergence | `benchmarks/kv_attn_divergence_experiment.py` (multi-seed) | `outputs/` *(Eddie)*, `results/qwen_div_seed{0,1,2}.csv` *(Eddie)* |

## Scoring & summaries
| file | made by | contents |
|---|---|---|
| `results/{seed_cl_pl0,seed_cl_pl2,grid_cl_pl0,grid_cl_pl2}_scores.csv` | `tools/score_wav_dir.py` (Whisper large-v3 CER/WER + WavLM spkSim) on the clone wavs | per-clip CER, WER, spk_sim, dur_s |
| `results/qwen_seed_scores.csv` | `tools/score_wav_dir.py` on Qwen outputs (3 seeds, 3 groups) | Qwen per-clip CER/WER/spkSim |
| `results/vallex_{run}_div.csv` *(Eddie)* | concat of `*_div_shard*.csv` (head + tail append) | per (config, layer, pos) attn_js/cos_k/cos_v etc. — ~100–200 MB, NOT pulled |
| `results/vallex_layer_summary_cl.csv` | groupby `(config, layer)` mean over `vallex_grid_cl_pl0_div.csv` | VALL-E per-layer attn_js/cos_k/cos_v (12 layers × 27 cfg) |
| `results/qwen_layer_summary.csv` | chunked groupby over `qwen_div_seed0.csv` | Qwen per-layer attn_js/cos_k/cos_v (28 layers × 5 cfg) |
| `results/combined_clone_summary.{csv,md}` | `tools/combined_summary.py` (qwen + valle: scores + divergence) | per (model, group, config): CER/WER/collapse%/spkSim/cos_k/cos_v |
| `results/master_cl_pl0.csv` | `tools/merge_metrics.py` (scores + divergence, librispeech_pc) | per-config: CER/WER/collapse/spk + attn_js/cos_k/cos_v/relmse |
| `results/cross_model_ci.md` | `tools/cross_model_ci.py` (seed_cl_pl0 + qwen_seed_scores) | matched table: WER±sd across seeds + collapse% with 95% Wilson CI |
| `results/clone_seed_errorbars.md` | `tools/aggregate_seeds.py` (seed_cl_pl0 vs pl2) | per-config mean±std across seeds |
| `results/clone_rw_significance.md` | `tools/rw_analysis.py` (grid_cl_pl0) | per-sentence paired rw Wilcoxon (Holm) — all ns |

## Figures (`results/figures/`, all torch-free `tools/*.py`)
| figure | made by |
|---|---|
| `layer_profile_attnjs.png` | `plot_layer_profile.py` (VALL-E vs Qwen per-layer attn_js @ K4V4@0) |
| `clone_seed_errorbars_{cer,wer}.png` | `aggregate_seeds.py` |
| `clone_kv_pl_{cer,wer}.png` | `plot_kv_pl.py` (K×V heatmaps, by rw × pl) |
| `clone_tradeoff_{cer,wer}.png` | `plot_tradeoff.py` (quality vs realised compression, Pareto) |
| `rw_effect_{cer,wer}.png`, `rw_paired_delta_wer.png` | `rw_analysis.py` |

## Findings → evidence
| finding | number | backed by |
|---|---|---|
| Cross-model collapse contrast | Qwen 54→100% collapse vs VALL-E ~0%, same bits | `cross_model_ci.md`, `combined_clone_summary`, `Table~\ref{tab:cross-model}` |
| Identical reconstruction, opposite fate | cos_k/cos_v match to 3 dp (K4 .995 / K3 .983 / K2 .940) across both models | `combined_clone_summary`, `master_cl_pl0` |
| Keys steer, values fill | attn_js driven ~10× by key bits; values hit out_cos | `master_cl_pl0` |
| No layer hotspot | VALL-E spread 3.5× flat vs Qwen 12.5× layer-5 spike (0.076) | `layer_profile_attnjs.png`, layer summaries |
| Accumulation, not per-step | teacher-forced PPL +2.5% / KL <0.05 / top1 0.83 at K2V2, yet free-running WER +73% | `vallex_ppl_cl.csv` vs seed scores |
| 3-bit = fp16 | paired ΔWER CI spans 0 for K4V4/K3V3 (n=300); K4V2 marginal; K2V2 +0.068 sig but graceful (frac_worse 0.52) | `seed_cl_pl0_scores.csv` (inline paired bootstrap), `clone_seed_errorbars.md` |
| Floor is 2-bit keys | K2 breaks, K4V2 near-free | `clone_kv_pl_wer.png`, `master_cl_pl0` |
| rw is inert on VALL-E (rescues Qwen) | all Wilcoxon ns (Holm p=1) on VALL-E; rw24 cuts Qwen K4V4 collapse 54→28% | `clone_rw_significance.md`, `qwen_seed_scores` |
| Protection dominated | Pareto = pl0 only {K3V3>K4V2>K2V2}; 3-bit byte-equal to 4-bit under 8//bits packing | `clone_tradeoff_{wer,cer}.png` |
| Content vs timbre | spk_sim ~0.95 even when CER breaks (right voice, wrong words) | `master_cl_pl0`, score CSVs |

## Open / pending
- **MOS + SMOS study** — package built (`mos_study_clone/`, 140 clips, `tools/prepare_mos_study.py`); survey via `tools/make_qualtrics.py`; not yet run.
- Thesis results chapter: `thesis/sections/04_experiments.tex`.
- Limitation (unfixable): codec-rate (12.5 vs 75 Hz) × attention-type (GQA vs MHA) confound.
