# Key-fix experiment: group key scaling (E1) and pre-RoPE keys (E2)

Branch `exp/keyfix-group-prerope`. Background and the full option list are in
`docs/followup_omnikvquant_plan.md`; this file is the run book.

## Question

Qwen3-TTS collapses at 2-bit keys, VALL-E-X does not. OmniKVQuant
(arXiv:2609.11582) fixes a similar collapse on Qwen-Omni with per-group min-max
key scaling and attributes it to "temporal key drift". They never control for
RoPE. Our two models differ in exactly that: Qwen3-TTS keys carry multimodal
RoPE, VALL-E-X keys carry no position at all.

| cell | flag | what changes |
|---|---|---|
| plain | (none) | fixed Lloyd-Max codebook, post-RoPE keys (today's baseline) |
| g32 | `--key-group 32` | rotated keys min-max scaled per 32 consecutive tokens, uniform 2^bits grid, fp16 min/scale stored (the paper's fix) |
| pre | `--pre-rope-keys` | RoPE undone on the span that ages out of the window, quantized, RoPE re-applied; attention still reads post-RoPE keys |
| g32pre | both | the two stacked |
| pp | `--protect-prefix -1` | the prefill (prompt: text + reference audio, 44-67 tokens) stays fp16, keys and values; everything generated is compressed as in plain |
| g32pp | `--key-group 32 --protect-prefix -1` | group scaling on the generated keys, prompt exact |
| pk2 | `--key-group 32 --pre-rope-keys --protect-prefix -1 --prefix-codebook kmeans --prefix-bits 2` | g32pre on the generated keys; prompt keys quantized at 2 bits with k-means levels fitted on the prompt. Prompt cost 3.2 bits per key element (pooled 3.04 on these sentences) |
| pk3 | same with `--prefix-bits 3` | 3-bit k-means prompt. Prompt cost 5.4 bits (pooled 3.42) |
| pm3 | `--key-group 32 --pre-rope-keys --protect-prefix -1 --prefix-codebook minmax --prefix-bits 3` | 3-bit prompt on one min-max window. Prompt cost 3.6 bits (pooled 3.11) |
| pm4 | same with `--prefix-bits 4` | 4-bit prompt on one min-max window, run over K2 and K3 generated keys (`CFGS="fp16,K2V2@0,K3V3@0"`). Prompt cost 4.6 bits (pooled about 3.3 at K2, 4.1 at K3) |

`pp` follows the keygauss diagnostic (2026-11-17): 23-73% of the talker's
attention mass per layer sits on the prompt keys, so the hypothesis is that
most of the 2-bit collapse comes from the few dozen prompt keys, not the
hundreds of generated ones. Bit accounting is honest: with prompt length P,
sequence S and b bits, keys cost (16P + b(S-P))/S bits per element on
average; `memory_report()` counts the prefix at fp16. VALL-E-X's cache ignores
`protect_prefix` (not implemented there).

Protection cells (`pp`, `ppN`, keys-only/values-only) are diagnostics, not
candidates: they run only when a fully quantized cell fails and we need to know
which part of the prompt is the carrier. `g32pp` stays as the reference
ceiling.

Prefix codebook (`pk2`, `pk3`, `pm3`): the candidate that follows from `pp`.
The prompt keys are quantized at prefill with levels fitted on the prompt
itself (k-means: 2^b levels per coordinate, stored fp16; minmax: one window, two
endpoints); prompt values use the fixed codebook, generated keys stay g32pre.
Design in `docs/superpowers/specs/2026-11-18-prefix-codebook-design.md`.
`keygauss_core.quant_kmeans` now shares `turboquant/fitted_levels.py` and its
init quantiles changed from (i+1)/(L+1) to (i+0.5)/L, so k-means numbers from
before 2026-11-19 may differ slightly.

| if K2 is rescued by | conclusion |
|---|---|
| g32 (and pre does little) | range drift, the paper's story transfers to TTS |
| pre (and g32 does little) | RoPE spreads the key range; the paper's diagnosis is a positional artefact |
| neither; layer-5 `attn_js` hotspot survives | structural (GQA / attention response), our thesis mechanism stands |

Both flags are implemented in the shared `TurboQuantV3` / cache layer, so E1
runs unchanged on VALL-E-X (`benchmark_vallex_real.py --key-group 32`). E2 only
applies to Qwen3-TTS.

## Order of operations on the GPU box

```bash
git fetch origin && git checkout exp/keyfix-group-prerope
source .venv/bin/activate            # same env as the campaign (00_setup.sh)
# data/ must already hold librispeech_pc (01_fetch_data.sh)

# 1. smoke — MUST print "KEYFIX SMOKE PASS" (10-25 min)
bash scripts/gpu/03_smoke_keyfix.sh
# re-run ONE cell after a code fix (keeps the other cells' CSVs and wavs):
CELLS="pre" bash scripts/gpu/03_smoke_keyfix.sh
# the validator expects every cell from the same run: CELLS=pk alone against
# older smoke CSVs fails the column checks for the old cells, so re-run the
# default ALL_CELLS once after pulling this branch

# 2. full run, Qwen, seed 0, three cells (9-18 h at MAXPG=100; see knobs)
nohup bash scripts/gpu/14_qwen_keyfix.sh > logs/keyfix.log 2>&1 &

# 3. read results/keyfix_summary.md (re-runnable any time, also mid-run)
python tools/summarize_keyfix.py --results results \
    --plain-div results/qwen_div_seed0.csv --plain-scores results/qwen_seed_scores.csv
```

Prefix-codebook cells (after the smoke prints PASS; seed 0, 50 sentences):

```bash
CELLS="pk2 pk3 pm3" CFGS="fp16,K2V2@0" MAXPG=50 nohup bash scripts/gpu/14_qwen_keyfix.sh > logs/keyfix_pq.log 2>&1 &
```

Follow-up after the 2026-11-19 result (pk2/pk3 collapse 100 %, pm3 36 %, see
`docs/keyfix_prefill_proposal.md`): the 4-bit min-max prompt over 2- and 3-bit
generated keys, one cell, two configs:

```bash
CELLS="pm4" CFGS="fp16,K2V2@0,K3V3@0" MAXPG=50 nohup bash scripts/gpu/14_qwen_keyfix.sh > logs/keyfix_pm4.log 2>&1 &
```

Shorter first pass: `MAXPG=50 bash scripts/gpu/14_qwen_keyfix.sh` halves the
time; `CELLS="g32 pre"` drops the stacked cell. Everything resumes per sentence
(`--resume`), so a killed run is restarted with the same command.

The `plain` baseline for K2V2@0 and K3V3@0 is what `13_qwen_divergence.sh`
already produced at seed 0; the summary tool takes it via `--plain-div` /
`--plain-scores`. Add `plain` to `CELLS` only if you want it regenerated under
this run's config list (K2V4@0 is new).

## What the smoke checks

- unit tests (compressor, both caches, RoPE undo/redo, recorder, parsers)
- 2 sentences x {fp16, K8V8@0, K2V2@0} through the divergence experiment, once
  per cell
- fp16 wavs carry no flag segment (one baseline per sentence for the scorer)
- K2V2 wavs differ between cells (the flags reach generation, no silent no-op)
- K8V8 under `--pre-rope-keys` has cos_k > 0.999 and attn_js < 1e-3 on the real
  mRoPE tables: with near-lossless keys, any error left would be a wrong RoPE
  inverse
- CSV rows carry `key_group` / `pre_rope` / `protect_prefix` /
  `prefix_codebook` / `prefix_bits` with the cell's values
- the `pk` cell: its K2V2 prefill rows are lossy (cos_k < 1) with lower
  relmse_k than plain's, its K8V8 prefill rows have cos_k > 0.999, and its K2V2
  wav differs from plain and from pp

It prints the K2V2 cos_k / attn_js of the three cells as information only. The
smoke never asserts the scientific outcome.

## Resource estimate

| | value | note |
|---|---|---|
| GPU memory | 16 GB works, 24 GB comfortable | identical to `13_qwen_divergence.sh`; the new state is tiny (cos/sin buffer under 20 MB, group metadata 1 bit per key element) |
| transient peak | +0.6 GB during the K8V8 smoke | the recorder's `(N, D, 256)` argmin tensor; the full run uses 2-3-bit keys and needs under 0.1 GB |
| smoke time | 10-25 min | 3 cells x 2 sentences x 4 generations, plus model load |
| full run time | 3-6 h per cell at MAXPG=100 on an A100-40GB | 100 sentences x (3 TQ + fp16 + fp16 divergence pass); 3 cells = 9-18 h; scoring adds 20-40 min per cell |
| disk | about 2-3 GB | wavs ~0.2 GB per cell; divergence CSVs ~0.5 GB per cell; scores negligible |
| CPU summary | seconds | `tools/summarize_keyfix.py` |

Timing is scaled from the stage table in `scripts/gpu/README.md` (6 configs x
100 sentences = 4-8 h per seed on the same script).

## Outputs

| file | content |
|---|---|
| `results/qwen_keyfix_<cell>_seed<s>.csv` | per (layer, position, config) divergence rows, with `key_group`, `pre_rope` columns |
| `models/Qwen3-TTS/benchmarks/outputs/keyfix_<cell>/*.wav` | compressed wavs, name segments `_g=32` / `_pre` / `_pp=prompt` / `_pq=k2` (`_pq=m3` for min-max; the number is the effective prompt bits); fp16 shared |
| `results/qwen_keyfix_<cell>_scores.csv` | Whisper large-v3 CER/WER, WavLM spk_sim vs fp16 (`SCORE=1`, default) |
| `results/keyfix_summary.md` | per cell x config objective + divergence tables and the per-layer attn_js profile for K2V2@0 |

Config labels in the scores CSV are `K2V2@0+g32`, `K2V2@0+pre`, `K2V2@0+g32+pre`, and for the prefix codebook `+pk2`, `+pk3`, `+pm3`, `+pm4`
(appended after the other flag labels);
all existing analysis tools treat them as ordinary extra configs.

## Bit accounting

Group scaling stores two fp16 scalars per coordinate per 32 tokens, which is
1.0 bit per key element on top of the packed codes. `memory_report()` and the
`theoretical_ratio` column include it through the shared
`compressed_bytes_per_token` helper, so a K2V2+g32 cache is reported at 3.125
bits per key element, not 2. State this in the thesis. OmniKVQuant's released
code stores the same two scalars per coordinate per group but in MXFP4 (4-bit
E2M1 plus one shared 8-bit exponent per 32 coordinates), i.e. 0.27 bits per key
element; the paper's "bits/elem" figures (2.258 / 2.625) are the average over
keys and values (keys 2.39 / 3.125, values 2.125). Our fp16 metadata is the
best case for their method, which is what a mechanism test wants.

Prefix codebook metadata: quantizing the prompt with fitted levels stores
`meta_scalars` fp16 scalars per coordinate for the whole prompt, amortized as
`meta_scalars * 16 / P` bits per prompt key element (P = prompt length), where
`meta_scalars` is L = 2^b for k-means and 2 for minmax. The norm is excluded, as
for every other cell, so the pooled figures in the cell table (3.04 / 3.42 /
3.11) are this formula with the per-vector norm left out, not numbers read from
the cache; `memory_report()` includes the norm and gives slightly higher ones.

## Smoke history

- 2026-11-06, first run on the SageMaker box: `plain` and `g32` clean (115266
  rows each); `pre` printed PASS but had 46397 skipped measurements and only
  22472 rows. Cause: the divergence recorder kept one rotary-table buffer per
  attention class and treated every layer's call as a new step, so on each
  decode step only layer 0 was recorded. The cache's own `_record_rope` had
  the per-layer guard; the recorder did not. Fixed (same-step tables are
  reused; `--step-stride` no longer starves the buffer), the validator now
  requires equal row counts across cells and zero measurement errors, and
  `14_qwen_keyfix.sh` aborts a cell that reports measurement errors. The
  `sox: not found` banner at start-up is torchaudio probing a backend it
  does not use here; harmless.

## Getting the results off the box

The raw divergence CSVs are ~750 MB each (15 M rows) and the JupyterLab file
browser truncates downloads at 24 MiB. Reduce first, then split:

```
$PY tools/reduce_keyfix_div.py            # -> results/keyfix_reduced/*_bysent.csv, *_bypos.csv, *_bystep.csv, *_bytime.csv, *_bylen.csv
ls results | grep keyfix | grep -v seed0 | grep -v reduced | sed s,^,results/, > keyfix_list.txt
ls results/keyfix_reduced | sed s,^,results/keyfix_reduced/, >> keyfix_list.txt
ls logs | grep keyfix | sed s,^,logs/, >> keyfix_list.txt
tar czf keyfix_results.tgz -T keyfix_list.txt
split -b 20m keyfix_results.tgz keyfix_part_
```

On the laptop: `cat keyfix_part_aa keyfix_part_ab > keyfix_results.tgz`,
`tar xzf ... -C results/keyfix`, then
`python tools/analyze_keyfix.py --root results/keyfix --out results/keyfix`
writes `keyfix_analysis.md` and `keyfix_layers.{png,pdf}`.

## MOS objective run (39 speakers, 195 sentences)

Audio for the listening study (design
`docs/superpowers/specs/2026-11-24-qwen-mos-sentence-set-design.md`): pm4
at fp16 / K2V2 / K3V2 / K3V3, g32pre and g32pp at fp16 / K2V2, on the
speaker-diverse librispeech_pc list (5 sentences per speaker, 4-9 s). Audio
only, seed 0, no divergence. The list is committed so it outlives the box.

Build the list once on the box (data/librispeech_pc must be present), commit:

```
$PY tools/select_mos_sentences.py --data-dir data --per-speaker 5 --min-dur 4 --max-dur 9 --out docs/qwen_mos_idx_list.txt
git add docs/qwen_mos_idx_list.txt && git commit -m "Add the 39-speaker librispeech_pc sentence list for the Qwen MOS runs"
```

Expected `wrote 195 idxs across 39 speakers` (fewer only if a speaker has no
4-9 s sentence; the tool names it).

Smoke, 2 sentences, one new config (about 5 min):

```
head -2 docs/qwen_mos_idx_list.txt > idx2.txt
CELLS="pm4" CFGS="fp16,K3V2@0" IDXFILE=idx2.txt NODIV=1 SCORE=0 bash scripts/gpu/14_qwen_keyfix.sh
ls models/Qwen3-TTS/benchmarks/outputs/keyfix_pm4 | grep _K3_V2_
```

Expected two wavs `qwen_librispeech_pc_<idx>_sampling_s0_t0.9_K3_V2_rw=0_pl=0_g=32_pre_pq=m4.wav`
for the two idxs, and the log line `restricting to 2 idxs from idx2.txt`.

Full runs, back to back (about 7 GPU h on the L4; both resume per wav):

```
CELLS="pm4" CFGS="fp16,K2V2@0,K3V2@0,K3V3@0" IDXFILE=docs/qwen_mos_idx_list.txt NODIV=1 nohup bash scripts/gpu/14_qwen_keyfix.sh > logs/keyfix_mos_pm4.log 2>&1 &
```

```
CELLS="g32pre g32pp" CFGS="fp16,K2V2@0" IDXFILE=docs/qwen_mos_idx_list.txt NODIV=1 nohup bash scripts/gpu/14_qwen_keyfix.sh > logs/keyfix_mos_ref.log 2>&1 &
```

Progress: `ls models/Qwen3-TTS/benchmarks/outputs/keyfix_pm4 | grep -c _pq=m4`
reaches 585 (3 quantized configs x 195) when pm4 is done; the scorer then
appends to `results/qwen_keyfix_<cell>_scores.csv` (resume, so the first-50
rows stay). Download only the three scores CSVs and the three
`logs/qwen_keyfix_<cell>_score.log` files (all under 1 MB); the wavs stay on
the box until the listening set is built there.

## Teacher-forced PPL (195 sentences, pm4 / g32pre / g32pp)

Qwen counterpart of the VALL-E table (`scripts/gpu/12_vallex_ppl.sh`), design
`docs/superpowers/specs/2026-11-28-qwen-teacher-forced-ppl-design.md`. The
ground-truth recording is encoded with the 12 Hz tokenizer, the talker is
prefilled with the same clone prompt the audio runs used, then fed the true
frames one step at a time through the real cache (prefill then single-token
updates, so pm4's prompt protection sees the same split as generation).
Codebook 0 is scored, once at fp16 and once per config. No sampling, so runs
pair exactly. Columns as VALL-E (`nll`, `ppl`, `delta_nll`, `kl_mean`,
`kl_p95`, `top1_agree`, `first_flip`, fp16 margins) plus `eos_logp`, the
log-probability of stop after the last true frame, and the cell columns.

Smoke, 2 sentences, one config (a few minutes):

```
IDXFILE= MAXPG=2 CELLS=pm4 CFGS=K3V3@0 bash scripts/gpu/16_qwen_ppl.sh
```

Expected `results/qwen_ppl_pm4.csv` with 4 rows (fp16 and K3V3@0 for 2
sentences), fp16 `top1_agree` 1.0 and `delta_nll` 0, the K3V3 `kl_mean` small
and positive, and a per-config mean table at the end of the log. Delete the
CSV before the full run (the smoke rows are idx 0-1, not in the MOS list, and
would otherwise stay in the file).

Full run, nine configs, all three cells, about 2 GPU h per cell (estimate):

```
rm -f results/qwen_ppl_pm4.csv
nohup bash scripts/gpu/16_qwen_ppl.sh > logs/qwen_ppl_all.log 2>&1 &
```

Progress: `grep -c '^librispeech_pc#' logs/qwen_ppl_pm4.log` reaches 195.
Each cell resumes by (group, idx, config). Download only the three
`results/qwen_ppl_<cell>.csv` files. Read the table with

```
python -c "import pandas as pd; d=pd.read_csv('results/qwen_ppl_pm4.csv'); print(d.groupby('config')[['ppl','kl_mean','top1_agree','eos_logp']].mean().round(4))"
```

Absolute PPL is not comparable with the VALL-E numbers (different tokenizer,
2048 symbols at 12 Hz against 1024 at 75 Hz); read the deltas across configs
within each model.

## Error bars and the two missing controls (planned 2026-11-29)

Reviewer pass on the paper draft: every Qwen number is one run, and values
were never range-adapted. Four jobs, in this order, all resumable, about one
day of L4 time in total. Pull the branch on the box first (`git pull --ff-only
origin exp/keyfix-group-prerope`); the cells live in `scripts/gpu/_cells.sh`.

Note on seeds: the audio runs SAMPLE at temperature 0.9 (wav names carry
`_sampling_s<seed>_t0.9`), so `SEEDS="1 2"` gives real run-to-run variance.
The teacher-forced pass is deterministic; its only randomness is the rotation
matrix, so `16_qwen_ppl.sh` takes `RSEED` (rotation seed, default 42 = the
existing files) and writes `results/qwen_ppl_<cell>_rs<RSEED>.csv`.

1. Proxy cell `pm4nog` = pm4 without `--key-group`: 4-bit min-max prompt
   codebook, generated keys on the fixed codebook. Answers "is group scaling
   still needed once the prompt is fixed". About 2.6 h.

```
head -2 docs/qwen_mos_idx_list.txt > idx2.txt
CELLS="pm4nog" CFGS="fp16,K3V3@0" IDXFILE=idx2.txt NODIV=1 SCORE=0 bash scripts/gpu/14_qwen_keyfix.sh
ls models/Qwen3-TTS/benchmarks/outputs/keyfix_pm4nog
CELLS="pm4nog" CFGS="fp16,K3V3@0,K2V3@0" IDXFILE=docs/qwen_mos_idx_list.txt NODIV=1 nohup bash scripts/gpu/14_qwen_keyfix.sh > logs/keyfix_mos_pm4nog.log 2>&1 &
```

   Expected smoke wavs end in `_K3_V3_rw=0_pl=0_pre_pq=m4.wav` (no `_g=32`).
   Reading: pm4 K3V3 had 1/195 collapses, WER 0.021. If pm4nog stays there,
   g32 is not needed at K3 once the prompt is fixed; if it looks like pp K3V3
   (58 %), the generated keys need it.

2. Table IV with sampling seeds 1 and 2 (seed 0 exists; resume fills only
   the missing wavs). pm4 about 12 h, g32pp about 3.5 h; run one after the
   other.

```
CELLS="pm4" CFGS="fp16,K2V2@0,K2V3@0,K3V2@0,K3V3@0,K3V4@0,K4V4@0" SEEDS="1 2" IDXFILE=docs/qwen_mos_idx_list.txt NODIV=1 nohup bash scripts/gpu/14_qwen_keyfix.sh > logs/keyfix_mos_pm4_s12.log 2>&1 &
CELLS="g32pp" CFGS="fp16,K2V2@0" SEEDS="1 2" IDXFILE=docs/qwen_mos_idx_list.txt NODIV=1 nohup bash scripts/gpu/14_qwen_keyfix.sh > logs/keyfix_mos_g32pp_s12.log 2>&1 &
```

   Progress: `ls models/Qwen3-TTS/benchmarks/outputs/keyfix_pm4 | grep -c _s1_`
   reaches 1365 (7 configs x 195). The scorer appends the new seeds to
   `results/qwen_keyfix_<cell>_scores.csv`. Download the scores CSVs and run
   `python tools/analyze_mos_keyfix.py --scores-dir results/mos/results --idx-file results/mos/docs/qwen_mos_idx_list.txt --out results/mos/mos_keyfix_analysis.md`
   (WER mean ± seed std, collapses per seed, paired dWER CI).

3. Table II with rotation seeds 43 and 44, the Table II configs only, about
   5 h:

```
for RS in 43 44; do RSEED=$RS CELLS="pm4 g32pp" CFGS="K4V4@0,K3V3@0,K4V2@0,K2V2@0" bash scripts/gpu/16_qwen_ppl.sh; done
for RS in 43 44; do RSEED=$RS CELLS="g32pre" CFGS="K2V2@0" bash scripts/gpu/16_qwen_ppl.sh; done
```

   Download `results/qwen_ppl_*_rs4*.csv` (small) next to the seed-42 files
   and run `python tools/analyze_qwen_ppl.py --results-dir results/mos/results --idx-file results/mos/docs/qwen_mos_idx_list.txt --out results/mos/qwen_ppl_analysis.md`.

4. Value-side control `pm4vg` = pm4 plus `--value-group 32` (the same
   32-token min-max stage on the values; `TurboQuantConfig.value_group`, wav
   segment `_vg=32`, config label `+vg32`). About 2.6 h.

```
CELLS="pm4vg" CFGS="fp16,K2V2@0" IDXFILE=idx2.txt NODIV=1 SCORE=0 bash scripts/gpu/14_qwen_keyfix.sh
CELLS="pm4vg" CFGS="fp16,K2V2@0,K3V2@0" IDXFILE=docs/qwen_mos_idx_list.txt NODIV=1 nohup bash scripts/gpu/14_qwen_keyfix.sh > logs/keyfix_mos_pm4vg.log 2>&1 &
```

   Reading: pm4 K2V2 / K3V2 had 7 / 9 collapses and +5 / +8 WER points. If
   pm4vg brings them to the fp16 level, 2-bit values were a range problem
   like the keys; if not, values need a different fix.

## Results, teacher-forced PPL, 195 sentences, three cells (2026-11-29)

Run on the L4 in one job (`16_qwen_ppl.sh`, nine configs per cell), about
2 h for pm4 and 3 h each for g32pre and g32pp. 1950 rows per cell, 195
sentences, 51 to 112 true frames each (mean 78.7). The fp16 rows are
bit-identical across the three cells, so the pass is deterministic. Files
on the laptop: `results/mos/results/qwen_ppl_<cell>.csv` and the logs.

Per-config means (`ppl` is the mean of per-sentence perplexities; `kl` in
nats; `eos` is the mean log-probability of stop after the last true frame,
fp16 -1.00, i.e. a stop probability of 0.37).

pm4 (group keys, pre-RoPE, prompt at 4-bit min-max):

| config | ppl | delta_nll | kl_mean | kl_p95 | top1 | eos |
|---|---|---|---|---|---|---|
| fp16 | 9.99 | 0 | 0 | 0 | 1.000 | -1.00 |
| K4V4 | 10.08 | 0.010 | 0.009 | 0.032 | 0.958 | -1.07 |
| K3V4 | 10.09 | 0.010 | 0.010 | 0.033 | 0.957 | -1.07 |
| K2V4 | 10.14 | 0.016 | 0.017 | 0.063 | 0.947 | -1.06 |
| K4V3 | 10.05 | 0.008 | 0.016 | 0.051 | 0.948 | -1.03 |
| K3V3 | 10.06 | 0.009 | 0.017 | 0.052 | 0.947 | -1.02 |
| K2V3 | 10.07 | 0.012 | 0.023 | 0.074 | 0.938 | -1.05 |
| K4V2 | 9.91 | -0.004 | 0.049 | 0.191 | 0.909 | -1.45 |
| K3V2 | 9.91 | -0.003 | 0.049 | 0.190 | 0.909 | -1.41 |
| K2V2 | 9.97 | 0.003 | 0.053 | 0.211 | 0.905 | -1.41 |

g32pp (group keys, prompt kept fp16) and g32pre (group keys, pre-RoPE,
nothing protected), the two reference cells:

| config | g32pp kl | g32pp top1 | g32pp eos | g32pre delta_nll | g32pre kl | g32pre top1 | g32pre eos |
|---|---|---|---|---|---|---|---|
| K4V4 | 0.001 | 0.994 | -1.00 | 0.008 | 0.007 | 0.966 | -1.00 |
| K4V3 | 0.001 | 0.992 | -1.00 | 0.011 | 0.010 | 0.955 | -1.01 |
| K4V2 | 0.003 | 0.984 | -0.98 | 0.012 | 0.036 | 0.919 | -1.27 |
| K3V4 | 0.001 | 0.989 | -1.00 | 0.080 | 0.101 | 0.903 | -1.72 |
| K3V3 | 0.002 | 0.988 | -1.01 | 0.081 | 0.111 | 0.898 | -1.88 |
| K3V2 | 0.003 | 0.982 | -0.98 | 0.082 | 0.133 | 0.873 | -2.31 |
| K2V4 | 0.015 | 0.964 | -1.01 | 3.24 | 3.87 | 0.270 | -12.7 |
| K2V3 | 0.015 | 0.965 | -1.03 | 3.16 | 3.79 | 0.274 | -12.6 |
| K2V2 | 0.015 | 0.965 | -1.03 | 2.92 | 3.55 | 0.291 | -13.4 |

(g32pp delta_nll is 0.000 to 0.011 at every config.)

Reading.

- Per-step damage is tiny wherever the audio was fine. pm4 and g32pp sit
  within 0.016 nats of fp16 at every config, the same regime as the VALL-E
  table (K2V2 there was +0.5 PPL on a base of 21, KL 0.04, top-1 0.83). The
  V2 rows of pm4 are even at or below fp16 on NLL while losing on KL, top-1
  and the stop decision, so PPL alone would not show the problem.
- The prompt carries the collapse. g32pre at K2 is destroyed under teacher
  forcing (PPL 870 to 1200, top-1 0.27, stop log-prob -13), which is the
  195/195 audio collapse seen from the model's distribution; K3 costs 0.08
  nats and K4 0.01. Protect the prompt (g32pp) and K2 costs 0.015 nats of
  KL. That matches the audio ordering g32pre K2V2 195/195, pm4 K2V2 7/195,
  g32pp K2V2 2/195.
- Which bits matter depends on the prompt. With the prompt exact (g32pp) the
  residual sensitivity is key bits (K2 0.015, K3 0.003, K4 0.001 KL) and value
  bits are nearly free. With the prompt at 4-bit min-max (pm4) key bits stop
  mattering (K2 and K4 differ by rounding) and value bits take over, with V2
  at KL 0.05, top-1 0.905 and the stop log-prob down to -1.41 (stop
  probability 0.24 against 0.37 for fp16). The 2-bit value error that is
  harmless on an exact prompt costs twenty times more on a 4-bit prompt. The
  interaction is not understood yet; a plausible mechanism is that prompt
  noise flattens the attention onto the prompt and shifts weight to the
  generated positions, where the value error then enters.
- The stop decision is the V2 signature. In pm4 every V2 config lowers the
  stop log-probability after the last true frame by 0.4 nats while V3 and V4
  stay within 0.07 of fp16. That is the end-of-sentence stutter-loop
  mechanism of the audio run, measured without any free running.
- Teacher forcing does not single out the collapsed sentences
  (`tools/qwen_ppl_vs_collapse.py --cell pm4 --results-dir results/mos/results --idx-file results/mos/docs/qwen_mos_idx_list.txt`).
  Across the 21 collapsed (sentence, config) pairs of pm4 the mean KL is
  higher (0.075 against 0.026) but that is carried by three sentences
  (4, 748 and 320, KL 0.31, 0.20 and 0.14, the top 1 % of their config);
  the others rank anywhere, and the stop log-probability of a collapsed
  sentence is as often above the config median as below (sentence 58 at
  K3V2 collapses with CER 3.95 and a teacher-forced stop log-prob of 0.00).
  So the per-step damage shifts the whole distribution a little and the
  collapse is what free running makes of that shift, the same conclusion as
  the VALL-E chapter. The two fp16 artifacts (131, 273) are fp16-level here
  too (PPL 9.6 and 4.9), confirming they are scoring artifacts.

## Results, MOS objective run, 195 sentences, 39 speakers (2026-11-24)

Audio only, seed 0, `docs/qwen_mos_idx_list.txt`. Collapse = CER > 0.5.
"Runaway" = collapsed with duration over 3x fp16's. Scores in
`results/mos/` on the laptop (`results/qwen_keyfix_<cell>_scores.csv` on the box).

| cell | config | CER | WER | collapse | runaways | spk_sim |
|---|---|---|---|---|---|---|
| pm4 | fp16 | 0.013 | 0.023 | 2 / 195 | 0 | |
| pm4 | K4V4@0 | 0.008 | 0.016 | 1 / 195 | 0 | 0.977 |
| pm4 | K3V4@0 | 0.010 | 0.022 | 1 / 195 | 0 | 0.977 |
| pm4 | K3V3@0 | 0.010 | 0.021 | 1 / 195 | 0 | 0.974 |
| pm4 | K2V3@0 | 0.017 | 0.034 | 2 / 195 | 1 | 0.974 |
| pm4 | K2V2@0 | 0.050 | 0.069 | 7 / 195 | 5 | 0.968 |
| pm4 | K3V2@0 | 0.078 | 0.101 | 9 / 195 | 8 | 0.969 |
| g32pp | K2V2@0 | 0.014 | 0.029 | 2 / 195 | 1 | 0.991 |
| g32pre | K2V2@0 | 0.928 | 1.107 | 195 / 195 | 192 | 0.785 |

The single non-runaway collapse in K3V3, K3V4, K4V4 and K2V3 is sentence
273, which fails under fp16 too (below). K2V3, K3V4 and K4V4 were added on
2026-11-25 (`CFGS="fp16,K2V3@0,K3V4@0,K4V4@0"`, same cell and list).

What it says

- fp16 is not a zero floor on this set: sentences 131 and 273 score CER 0.7
  to 0.8 at normal duration under fp16 in every cell (273 also under g32pp
  at both configs). They are transcript or reference mismatches, not
  generation failures, and must be excluded from the listening draw and
  reported as the floor. Net of them, pm4 K3V3 has 0 runaways in 195, the
  same as fp16, and g32pp K2V2 has 1.
- Value bits are the lever once the prompt is fixed. pm4 at 2-bit values
  runs away in 5 (K2V2) and 8 (K3V2) sentences; at 3-bit values in 1 (K2V3)
  and 0 (K3V3); at 4-bit values in 0. The two 2-bit-value sets overlap in
  only 2 sentences, so the runaways are sporadic sampling events at a rate
  of 3-4 %, not a fixed hard subset, and the K2V2 / K3V2 difference is
  within binomial noise. Key bits 2 versus 3 no longer matter for collapse.
- Operating points: K2V3 + pm4 (about 3.3 key / 3 value bits pooled) matches
  g32pp K2V2 (5.44 / 4.63) on collapse, 1 runaway each; K3V3 + pm4 (4.11 /
  3) matches fp16. K4V4 + pm4 is at the same budget as g32pp K2V2 and is the
  ceiling (CER 0.008).
- Speaker similarity rises with value bits only slightly (0.968 at V2, 0.974
  at V3, 0.977 at V4) and stays 0.014 below g32pp at every config, including
  K4V4 where the prompt values are 4 bit. So the remaining gap is the
  quantized prompt itself (4-bit min-max keys, 4-bit values), not the
  generated tokens. Pricing it would take a higher prompt precision cell
  (`--prefix-bits 6` on pm, optional).
- Collapse anatomy (transcripts in the scores CSVs). The two fp16 failures
  are scoring artifacts, not generation failures: 131 carries a noisy tail
  that Whisper hallucinates text on (same 6.0 s under every config), 273 is
  read correctly by every config ("You have come, Andela ...") and still
  scores CER 0.78, so its reference text is wrong. Both are excluded from
  the listening draw and reported as the floor. The 15 runaways across pm4
  and g32pp are end-of-sentence stutter loops: in 13 of 15 the model speaks
  67-100 % of the words correctly and then fails to stop, repeating the
  last word or syllable ("he, he, he", "fish, fish", "count, count") until
  the generation cap at 29-56 s. Only 748 (both 2-bit-value configs) and
  638 derail from the start. So the 2-bit-value failure is a stop decision
  that goes wrong after a correct sentence, not a loss of intelligibility,
  which also means a repetition or duration stop rule would catch nearly
  all of it at inference time.
- fp16 WER is narrow on 4-9 s sentences: 168 of 195 at or under 0.05, 24 in
  0.05-0.15, 3 above (two of them the fp16 failures). The listening draw's
  strata have to follow this spread rather than the VALL-E bands.

## Results, seed 0, 50 sentences (2026-11-10)

Paired: same sentences and seed in all four cells, plain cell re-run under the
same protocol and torch build (2.6.0+cu124).

| config | plain | g32 | pre | g32pre |
|---|---|---|---|---|
| K2V2 collapse % | 100 | 100 | 100 | 100 |
| K2V4 collapse % | 100 | 100 | 100 | 100 |
| K3V3 collapse % | 100 | 28 | 100 | 6 |
| K3V3 CER | 0.99 | 0.31 | 0.92 | 0.13 |
| K3V3 spk_sim | 0.73 | 0.93 | 0.75 | 0.96 |
| K2V2 talker attn_js | 0.232 | 0.078 | 0.236 | 0.061 |
| K3V3 talker attn_js | 0.102 | 0.015 | 0.102 | 0.011 |

What it says

- Group scaling (E1) lowers attention divergence in 50/50 sentences at every
  bit width (Wilcoxon p < 1e-14) and rescues 3-bit keys (28 % collapse vs
  100 %), but 2-bit keys still collapse in every sentence. The paper's fix
  transfers partially.
- Pre-RoPE (E2) alone changes nothing: per-layer curves sit on top of plain.
  RoPE is not the cause of the range drift.
- g32 vs g32pre at K3V3: 14 vs 3 collapses, disjoint sentence sets (no sentence
  collapses in both). Discordant-pair test p = 0.013, but the disjointness
  says collapse at this operating point is a per-run sampling event, not a
  sentence property. Needs seeds 1-2 before claiming the stack helps.
- Within g32 K3V3, per-sentence mean attn_js does not separate collapsed from
  surviving sentences (0.0146 vs 0.0149, p = 0.3; same at layer 5). The
  collapse is not predicted by average divergence; it is a step event. A
  per-step max/95th-percentile reduction would test that directly (raw CSVs
  are still on the box).
- Per-layer (talker only): plain peaks at layer 0 (0.66 at K2V2); g32 cuts
  layer 0 by 11x but layer 5 by only 2.4x, so layer 5 (0.225) becomes the
  peak of both g32 cells. Layer 5 is the group-scaling-resistant layer.
- Along the sequence: plain divergence grows with decode position (layer 0:
  0.26 at <64 steps to 0.47 at 512+), the drift signature; under g32 it falls
  with position (0.020 to 0.007). Group scaling removes the length dependence.

## Results, prompt protection, seed 0, 50 sentences (2026-11-17)

Cells `pp` (whole prefill kept in fp16, `protect_prefix=-1`) and `g32pp`
(same plus group scaling), configs fp16/K2V2/K3V3, same sentences and seed as
above, so every comparison is paired.

| config | plain | g32 | pp | g32pp |
|---|---|---|---|---|
| K2V2 collapse % | 100 | 100 | 100 | 0 |
| K2V2 CER | 1.04 | 0.95 | 1.00 | 0.003 |
| K2V2 spk_sim | 0.69 | 0.73 | 0.82 | 0.992 |
| K3V3 collapse % | 100 | 28 | 58 | 0 |
| K3V3 CER | 0.99 | 0.31 | 0.74 | 0.004 |
| K3V3 spk_sim | 0.73 | 0.93 | 0.92 | 0.992 |
| K2V2 talker attn_js | 0.248 | 0.075 | 0.164 | 0.019 |
| K2V2 talker attn_top1 | 0.42 | 0.62 | 0.71 | 0.89 |
| K3V3 talker attn_js | 0.110 | 0.014 | 0.073 | 0.003 |
| K2V2 layer-5 attn_js | 0.546 | 0.225 | 0.440 | 0.036 |

fp16 reference: CER 0.005. g32pp at K2V2 is indistinguishable from fp16 on
every audio metric.

What it says

- Neither fix alone rescues 2-bit keys; the two together rescue them
  completely (0/50 collapses, CER 0.003, spk_sim 0.992 at K2V2, and the same
  at K3V3). Prompt protection alone is the weaker single fix (K3V3 collapse
  58% vs 28% for g32).
- The two fixes act on different keys. g32 repairs the generated keys (their
  per-coordinate range drifts, section "Gaussianity diagnostic" in the
  handoff); the prompt keys do not drift but carry 23-73% of the attention
  mass, and a 2-bit code of them with the fixed codebook is what the g32 cells
  were still missing. Layer 5, the g32-resistant layer, drops from 0.225 to
  0.036 once the prompt is exact, which matches the diagnostic's reading that
  its low-rank queries point at the prompt.
- Mean divergence still does not predict collapse across cells: pp at K3V3
  has lower attn_js than plain (0.073 vs 0.110) and higher top-1 agreement
  (0.80 vs 0.58) yet collapses in 58% of sentences; g32 at K3V3 with top-1
  0.79 collapses in 28%. Collapse remains a threshold event on something the
  means do not capture.
- Bit accounting (section 8 of `keyfix_analysis.md` once the `_bylen.csv`
  files are reduced). The prefix is 44-67 keys and these LibriSpeech sentences
  are short (100-770 keys in total), so at K2 the g32pp cell costs about 5
  bits per key element pooled over the 50 sentences (2 code + 1 group metadata
  + the fp16 prefix), falling toward 3.7 for 1000-key sequences. The honest
  comparison is therefore against plain 4-bit keys at the same budget, and
  the honest claim is a mechanism claim: the 2-bit failure lives in the prompt
  keys plus the drift of the generated keys, not in the generated keys alone.
- Next cells to separate "prompt" from "sink" and to shrink the cost:
  `protect_prefix` 4 / 16 / 32 (fixed N) with g32 at K2V2. If N = 4 already
  rescues, it is an attention-sink effect; if only the full prompt does, the
  reference audio keys are the carrier.

## Results, prefix codebook, seed 0, 50 sentences (2026-11-19/20)

Cells `pk2` / `pk3` (prompt keys with per-coordinate k-means levels, 2 / 3
bit), `pm3` / `pm4` (one min-max window over the prompt, 3 / 4 bit), all with
`--key-group 32 --pre-rope-keys` on the generated keys, prompt values on the
ordinary codebook at the value bits. Same sentences and seed as above. pm4
also ran K3V3.

| config | g32pre | pk2 | pk3 | pm3 | pm4 | g32pp |
|---|---|---|---|---|---|---|
| K2V2 collapse % | 100 | 100 | 100 | 36 | 2 | 0 |
| K2V2 CER / WER | 1.04 / 1.26 | 0.99 / 1.06 | 0.97 / 1.02 | 0.33 / 0.44 | 0.034 / 0.057 | 0.003 / 0.010 |
| K2V2 spk_sim | 0.75 | 0.68 | 0.68 | 0.92 | 0.954 | 0.992 |
| K2V2 talker attn_js | 0.061 | 0.065 | 0.033 | 0.017 | 0.008 | 0.019 |
| K2V2 relmse_k | 0.016 | 0.011 | 0.005 | 0.006 | 0.004 | 0.015 |
| K2V2 key bits pooled (at S=1000) | 3.00 | 3.03 (3.01) | 3.43 (3.13) | 3.11 (3.03) | 3.30 (3.09) | 5.44 (3.73) |
| K3V3 collapse % | 6 | | | | 0 | 0 |
| K3V3 CER / WER | 0.13 / 0.18 | | | | 0.007 / 0.013 | 0.004 / 0.013 |
| K3V3 spk_sim | 0.957 | | | | 0.959 | 0.992 |
| K3V3 talker attn_js | 0.011 | | | | 0.004 | 0.003 |
| K3V3 key bits pooled (at S=1000) | 4.00 | | | | 4.11 (4.03) | 6.25 (4.67) |

fp16 reference: CER 0.005, WER 0.014. Value bits are the config's (2 or 3)
in every cell except g32pp (4.63 / 5.44 pooled, fp16 prompt values).

What it says

- K3V3 + pm4 is a fully quantized cache at fp16 intelligibility: 0/50
  collapses, CER 0.007, 4.11 key bits and 3 value bits per element pooled,
  against 6.25 / 5.44 for g32pp. K2V2 + pm4 is the aggressive point: 1/50 at
  3.30 key bits.
- The prompt keys are the carrier. pm3 to pm4 changes only the prompt key
  bits (3 to 4) and collapse goes 36% to 2%; prompt values stay at 2 bits in
  both. The prompt-values confound of the design is closed for collapse.
- Range, not shape. pk3 has the lowest key reconstruction error of any cell
  (relmse 0.005) and collapses every sentence; pm3 at the same 3 bits with a
  worse error collapses a third. k-means puts the levels at the quantile
  centres and shrinks the coordinate extremes that the attention logits
  depend on; min-max keeps each coordinate's minimum and maximum exact. More
  k-means variants are not worth running.
- The one pm4 K2V2 collapse is sentence 4 (fp16 5.4 s): a runaway to the
  31.3 s generation cap, the same sentence that runs to the cap under 16 of
  the other 20 quantized settings, including pm3, g32 at K3V3 and pp at
  K3V3. pm4 at K3V3 passes it (CER 0.06). Section 9 of the analysis: every
  collapse in pk2, pk3, pm3 and pm4 is a runaway, none an early stop.
- Divergence now agrees with the audio: pm4 has the lowest talker attn_js of
  any quantized cell (0.008 at K2V2, below g32pp's 0.019) and the layer-5
  peak falls to 0.028.
- Open: speaker similarity. pm4 sits at 0.954 / 0.959 and g32pp at 0.992; at
  K3V3 the only remaining difference is prompt values at 3 bits versus fp16.
  `CELLS="pm4" CFGS="fp16,K3V4@0"` (zero code) is the test if the thesis
  wants to price that 0.04.

## Qwen MOS study build (box, CPU)

The listening study mirrors the VALL-E one: 20 sentences, 5 speakers with 4
sentences each, six systems (natural, fp16, pm4 K4V4/K3V3/K2V2, pm4vg K2V2),
120 stimuli + 20 reference clips in 10 blocks. Sentences are stratified on
fp16 WER with the hard band filled first, otherwise the clean band locks all
five speaker slots before any hard sentence is reached. The selection was
verified on the laptop with `--plan-only` (torch-free); the expected picks
are in `results/mos_qwen_plan/manifest_plan.csv`.

On the box (needs librosa, same env as the VALL-E study build):

    git pull
    python tools/prepare_mos_study.py --with-similarity \
      --systems "natural,fp16,K4V4@0+g32+pre+pm4,K3V3@0+g32+pre+pm4,K2V2@0+g32+pre+pm4,K2V2@0+g32+vg32+pre+pm4" \
      --scores results/qwen_keyfix_pm4_scores.csv results/qwen_keyfix_pm4vg_scores.csv \
      --audio-dir models/Qwen3-TTS/benchmarks/outputs/keyfix_pm4 \
                  models/Qwen3-TTS/benchmarks/outputs/keyfix_pm4vg \
      --strata "0.1:0.35:3,0.02:0.1:5,0:0.02:12" \
      --max-speakers 5 --max-per-speaker 4 --blocks 10 \
      --data-dir data --out mos_study_qwen
    tar czf mos_study_qwen.tgz mos_study_qwen
    split -b 20m mos_study_qwen.tgz mos_study_qwen.tgz.part_  # JupyterLab caps at 24 MiB

Compare the printed selection with the plan manifest; a mismatch means a wav
or reference recording is missing on the box. Back on the laptop, extract and
build the survey (SMOS on the same four-system pattern as VALL-E):

    python tools/make_qualtrics.py --manifest mos_study_qwen/manifest.csv \
      --base-url https://YOUR_HOST/mos_qwen_clips \
      --similarity-configs "fp16,K4V4@0+g32+pre+pm4,K3V3@0+g32+pre+pm4,K2V2@0+g32+pre+pm4" \
      --out mos_study_qwen/qualtrics_import.txt
