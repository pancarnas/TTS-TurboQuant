# Reproducing the key-fix and prefix-codebook experiments (Qwen3-TTS)

One file, in order, for a fresh GPU machine. Every step names the command,
what it produces and what it should print. Branch `exp/keyfix-group-prerope`.
Detail and readings: `docs/keyfix_experiment.md` (run book),
`docs/keyfix_handoff.md` (state), `docs/keyfix_prefix_codebook_analysis.md`
(50-sentence analysis), `docs/keyfix_prefill_proposal.md` (why pm4).

## 0. What was used (pinned on 2026-11-25 from the SageMaker box)

| component | value |
|---|---|
| GPU / driver | NVIDIA L4 (24 GB), CUDA 12.4 |
| Python | 3.12 (venv at `.venv`, built by `scripts/gpu/00_setup.sh`) |
| torch | 2.6.0+cu124 |
| transformers | 4.57.3 |
| TTS model | `Qwen/Qwen3-TTS-12Hz-1.7B-Base`, HF revision `fd4b254389122332181a7c3db7f27e918eec64e3` |
| ASR for CER/WER | Whisper `large-v3` (`tools/score_wav_dir.py --model large-v3`) |
| speaker similarity | `microsoft/wavlm-base-plus-sv`, HF snapshot `feb593a6c23c1cc3d9510425c29b0a14d2b07b1e` (an older `1bfd64ec…` was also cached; pin the first) |
| data | LibriSpeech-PC cross-sentence list (F5-TTS `.lst`) + OpenSLR test-clean, fetched by `scripts/gpu/01_fetch_data.sh` |
| decoding | clone mode, sampling, temperature 0.9, seed 0, residual window 0, no protected layers |
| collapse rule | CER > 0.5; runaway = collapsed with duration > 3x the sentence's fp16 duration |

Sampling is seeded per sentence but cuDNN kernels are non-deterministic, so
another GPU or torch build reproduces the rates (collapse %, CER, spk_sim),
not the individual wavs. Each cell generates its own fp16 wavs; use the pm4
folder's fp16 as the single baseline when tabulating.

## 1. Environment and data (once)

```bash
git clone https://github.com/pancarnas/TTS-TurboQuant.git && cd TTS-TurboQuant
git checkout exp/keyfix-group-prerope
bash scripts/gpu/00_setup.sh          # creates .venv, installs torch/transformers/whisper/wavlm deps
bash scripts/gpu/01_fetch_data.sh     # data/librispeech_pc (.lst + test-clean audio), seedtts_en, ellav_hard
source .venv/bin/activate
```

Pin the model revision if you want byte-identical weights:
`export HF_HUB_REVISION=fd4b254389122332181a7c3db7f27e918eec64e3` is not read
by the loaders; instead download once with
`huggingface-cli download Qwen/Qwen3-TTS-12Hz-1.7B-Base --revision fd4b2543…`
and the cached snapshot is what `from_pretrained` picks up.

Sentence sets, all indices into the LibriSpeech-PC list in loader order:

- first 50 indices (`MAXPG=50`): the divergence cells of sections 3-5;
- `docs/qwen_mos_idx_list.txt`, 195 indices, 5 per speaker over all 39
  speakers, 4-9 s target duration: section 6. Regenerate and verify with
  `.venv/bin/python tools/select_mos_sentences.py --data-dir data --per-speaker 5 --min-dur 4 --max-dur 9 --out docs/qwen_mos_idx_list.txt`
  which must print `alignment OK: 1127 items match parsed lines` and
  `wrote 195 idxs across 39 speakers`.

## 2. Smoke (10-25 min, must pass before any long run)

```bash
bash scripts/gpu/03_smoke_keyfix.sh      # prints KEYFIX SMOKE PASS
```

## 3. Baseline and key-fix cells with attention divergence (first 50 sentences)

Each cell generates the wavs for every config and records per-layer
attention divergence on an fp16 pass. About 3 min per sentence per cell.

```bash
CELLS="plain g32 pre g32pre" CFGS="fp16,K2V2@0,K2V4@0,K3V3@0" MAXPG=50 nohup bash scripts/gpu/14_qwen_keyfix.sh > logs/keyfix.log 2>&1 &
CELLS="pp g32pp"              CFGS="fp16,K2V2@0,K3V3@0"        MAXPG=50 nohup bash scripts/gpu/14_qwen_keyfix.sh > logs/keyfix_pp.log 2>&1 &
```

Cells: plain = fixed codebook; g32 = group-32 min-max key scaling; pre =
pre-RoPE keys; g32pre = both; pp = whole prompt fp16; g32pp = pp + g32.
Outputs `results/qwen_keyfix_<cell>_seed0.csv` (divergence, ~750 MB),
`results/qwen_keyfix_<cell>_scores.csv`, wavs under
`models/Qwen3-TTS/benchmarks/outputs/keyfix_<cell>/`, and
`results/keyfix_summary.md`.

Expected (K2V2 collapse %): plain 100, g32 100, pre 100, g32pre 100, pp
100, g32pp 0. K3V3: plain 100, g32 28, g32pre 6, pp 58, g32pp 0.

## 4. Gaussianity diagnostic (10 GPU min, 20 sentences)

```bash
MAXPG=20 bash scripts/gpu/15_qwen_keygauss.sh    # -> results/keygauss_stats*.csv, _summary.md
```

## 5. Prefix-codebook cells (first 50 sentences)

```bash
CELLS="pk2 pk3 pm3" CFGS="fp16,K2V2@0"        MAXPG=50 nohup bash scripts/gpu/14_qwen_keyfix.sh > logs/keyfix_pq.log 2>&1 &
CELLS="pm4"         CFGS="fp16,K2V2@0,K3V3@0" MAXPG=50 nohup bash scripts/gpu/14_qwen_keyfix.sh > logs/keyfix_pm4.log 2>&1 &
```

All four = g32pre on generated keys + prompt keys quantized at prefill with
levels fitted on the prompt: pk = per-coordinate k-means (2 / 3 bit), pm =
one min-max window per coordinate (3 / 4 bit). Prompt values use the fixed
codebook at the config's value bits.

Expected K2V2 collapse %: pk2 100, pk3 100, pm3 36, pm4 2; pm4 at K3V3 0.

Reduce, download and analyse (laptop, CPU):

```bash
# box
python tools/reduce_keyfix_div.py
ls results | grep keyfix | grep -v seed0 | grep -v reduced | sed s,^,results/, > keyfix_list.txt
ls results/keyfix_reduced | sed s,^,results/keyfix_reduced/, >> keyfix_list.txt
ls logs | grep keyfix | sed s,^,logs/, >> keyfix_list.txt
tar czf keyfix_results.tgz -T keyfix_list.txt && split -b 20m keyfix_results.tgz keyfix_part_
# laptop
cat keyfix_part_a? > keyfix_results.tgz && mkdir -p results/keyfix && tar xzf keyfix_results.tgz -C results/keyfix
python tools/analyze_keyfix.py --root results/keyfix --out results/keyfix     # keyfix_analysis.md, sections 1-10
```

Section 8 gives the pooled bits (pm4 K2V2 3.30 key / 2 value, K3V3 4.11 / 3;
g32pp 5.44 / 4.63 and 6.25 / 5.44).

## 6. MOS objective run (195 sentences, 39 speakers, audio only)

```bash
CELLS="pm4"         CFGS="fp16,K2V2@0,K3V2@0,K3V3@0" IDXFILE=docs/qwen_mos_idx_list.txt NODIV=1 nohup bash scripts/gpu/14_qwen_keyfix.sh > logs/keyfix_mos_pm4.log 2>&1 &
CELLS="g32pre g32pp" CFGS="fp16,K2V2@0"               IDXFILE=docs/qwen_mos_idx_list.txt NODIV=1 nohup bash scripts/gpu/14_qwen_keyfix.sh > logs/keyfix_mos_ref.log 2>&1 &
CELLS="pm4"         CFGS="fp16,K2V3@0,K3V4@0,K4V4@0" IDXFILE=docs/qwen_mos_idx_list.txt NODIV=1 nohup bash scripts/gpu/14_qwen_keyfix.sh > logs/keyfix_mos_pm4b.log 2>&1 &
```

About 36 s per sentence per config on the L4; all three resume per wav.
Scores append to `results/qwen_keyfix_<cell>_scores.csv`; restrict to the
195 idxs when tabulating (the first-50 rows are in the same files).

Expected on the 195 (collapse / runaways): pm4 K4V4 1/0, K3V4 1/0, K3V3 1/0,
K2V3 2/1, K2V2 7/5, K3V2 9/8; g32pp K2V2 2/1; g32pre K2V2 195/192; fp16
2/0. The non-runaway collapses are sentences 131 (noisy tail, ASR
hallucination) and 273 (wrong reference text); both are scoring artifacts.

Pack for the laptop (under 1 MB):

```bash
tar czf mos_scores.tgz results/qwen_keyfix_pm4_scores.csv results/qwen_keyfix_g32pre_scores.csv results/qwen_keyfix_g32pp_scores.csv logs/qwen_keyfix_pm4_score.log docs/qwen_mos_idx_list.txt
```

Laptop: `mkdir -p results/mos && tar xzf mos_scores.tgz -C results/mos`.

## 7. Teacher-forced PPL (195 sentences, pm4 / g32pre / g32pp)

Run 2026-11-29 (about 8 GPU h for the three cells, nine configs each).
Protocol, smoke output and the full results tables in
`docs/keyfix_experiment.md`, sections "Teacher-forced PPL" and "Results,
teacher-forced PPL". Expected per-config means (`kl_mean` nats / `top1_agree`
/ `eos_logp`): pm4 K3V3 0.017 / 0.947 / -1.02, pm4 K2V2 0.053 / 0.905 /
-1.41; g32pp K2V2 0.015 / 0.965 / -1.03; g32pre K2V2 3.55 / 0.29 / -13.4;
fp16 0 / 1 / -1.00 with mean PPL 9.99. The fp16 rows are deterministic and
identical across cells.

```bash
IDXFILE= MAXPG=2 CELLS=pm4 CFGS=K3V3@0 bash scripts/gpu/16_qwen_ppl.sh   # smoke, then rm -f results/qwen_ppl_pm4.csv
nohup bash scripts/gpu/16_qwen_ppl.sh > logs/qwen_ppl_all.log 2>&1 &
```

Outputs `results/qwen_ppl_<cell>.csv` (resume per group, idx, config). Laptop:
`results/mos/results/` (from `qwen_ppl.tgz`, 177 KB). Collapse cross-check:
`python tools/qwen_ppl_vs_collapse.py --cell pm4 --results-dir results/mos/results --idx-file results/mos/docs/qwen_mos_idx_list.txt`.

## 8. Where things live on the laptop (git-ignored)

- `results/keyfix/`: 50-sentence scores, reduced divergence, `keyfix_analysis.md`, `keyfix_layers.{png,pdf}`, and `wavs/keyfix_pm4/` (sentence 4 under fp16, K2V2, K3V3).
- `results/mos/`: 195-sentence scores and logs, `collapse_wavs/` (every config of the 16 sentences that collapsed anywhere, 118 wavs), `collapse_wavs.txt` (the collapsed-wav list).

## 9. Not yet run

Seeds 1-2 for any cell (`SEEDS="1 2"`); the listening study build
(`docs/superpowers/specs/2026-11-24-qwen-mos-sentence-set-design.md`);
an optional higher-precision prompt cell (`--prefix-bits 6`) to price the
0.014 speaker-similarity gap to the fp16 prompt.
