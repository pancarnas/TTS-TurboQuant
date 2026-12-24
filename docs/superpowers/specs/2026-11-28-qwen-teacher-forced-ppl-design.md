# Qwen3-TTS teacher-forced perplexity, design

Date 2026-11-28. Branch `exp/keyfix-group-prerope`.

## Intent

Give the Qwen3-TTS cells (pm4, g32pre, g32pp) the same teacher-forced
diagnostic the VALL-E-X chapter already has: perplexity, top-1 agreement and
KL against fp16 per config, on the same 195 sentences the MOS objective run
used. The thesis table for VALL-E is the per-config mean of `ppl`,
`top1_agree` and `kl_mean` from `results/vallex_ppl_cl.csv`; the Qwen table
must come out of the same columns so the two chapters read alike.

## Protocol (mirrors `models/VALL-E-X/benchmarks/vallex_ppl_divergence.py`)

Per librispeech_pc sentence with a ground-truth recording:

1. Encode the ground truth with the 12 Hz speech tokenizer, giving a
   `(T, 16)` frame table. Cap at `--max-forced-tokens` (default 240 = 20 s).
2. Build the exact voice-clone prompt the audio runs used (ref audio, ref
   text, target text) and prefill the talker through the same cache class
   generation uses (`DynamicCache` for fp16, `TurboQuantKVCache` for a
   config).
3. Feed the true frames one step at a time. The step input is the sum of all
   16 codebook embeddings of frame t plus the trailing text hidden for step t
   (or the tts pad embedding once the text is used up), exactly as the
   talker's decode step builds it. No sampling, no code predictor, so runs
   pair exactly across configs.
4. Score codebook 0 of frame t with the logits of step t-1 (prefill logits
   for frame 0). After the last frame record the log-probability of the stop
   token (`eos_logp`), the quantity behind the stutter-loop collapses.

Per (sentence, config) row: the VALL-E columns (`n_tokens`, `nll`, `ppl`,
`delta_nll`, `kl_mean`, `kl_p95`, `top1_agree`, `first_flip`,
`fp16_margin_mean`, `fp16_margin_p10`) plus `eos_logp`, plus the run-wide
cell columns the recorder writes (`protected_layers`, `key_group`,
`pre_rope`, `protect_prefix`, `prefix_codebook`, `prefix_bits`).

## Non-goals

- Attention-divergence rows. The recorder runs already produced them.
- A single full-sequence pass. Faster, but under pm4 the whole recording
  would count as prompt, which is not what the audio runs did.
- Preset-voice mode. All Qwen runs were clone mode; items without a
  reference are skipped.

## Approaches considered

- Forced decoding through HF `generate` with a logits processor. Rejected,
  the code predictor would still sample codebooks 1 to 15.
- One full-sequence forward. Rejected, see non-goals.
- Prefill plus per-frame steps through the real cache (chosen). Same cache
  semantics as generation, deterministic, one small refactor.

## How it gets made

- `Qwen3TTSForConditionalGeneration.generate` splits its prompt-building
  half into `build_talker_inputs(...)` and its cache construction into
  `build_talker_cache(turboquant_config)`. Pure moves, generation unchanged.
- `models/Qwen3-TTS/benchmarks/ppl_metrics.py`: torch-only helpers (frame
  embedding sum, step input, NLL, KL and flips, margins, resume keys) so the
  laptop suite can test them without the model.
- `models/Qwen3-TTS/benchmarks/qwen_ppl.py`: the script, same CLI shape as
  the recorder (`--configs`, `--idx-file`, cell flags, `--resume`), output
  `results/qwen_ppl_<cell>.csv`, prints the per-config mean table at the end.
- `scripts/gpu/16_qwen_ppl.sh`: loops `CELLS` over the cell flag table,
  nine configs K4V4..K2V2 at protected_layers 0, `IDXFILE` default
  `docs/qwen_mos_idx_list.txt`. The cell table moves to
  `scripts/gpu/_cells.sh` so 14 and 16 share it.
- Run book section in `docs/keyfix_experiment.md`.

## Left to the builder

Exact tensor plumbing in the step loop, column order, test fixtures.
