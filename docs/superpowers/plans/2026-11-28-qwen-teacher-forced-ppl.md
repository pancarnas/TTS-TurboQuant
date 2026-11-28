# Qwen3-TTS teacher-forced PPL, implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Teacher-forced PPL, KL and top-1 per config for the Qwen3-TTS cells, same columns as the VALL-E table.

**Architecture:** Pure helpers in `ppl_metrics.py` (tested on the laptop), a thin GPU script `qwen_ppl.py` that reuses the recorder's config parsing and the model's prompt builder, a run script sharing the cell table with `14_qwen_keyfix.sh`.

**Tech Stack:** torch, transformers (box only), pandas, pytest.

**Spec:** `docs/superpowers/specs/2026-11-28-qwen-teacher-forced-ppl-design.md`

## Global Constraints

- Laptop tests model-free: `./.venv/bin/pytest tests/` (torch CPU is in the venv).
- Never `uv sync` / `uv run`; use `./.venv/bin/...`.
- Functions 50 lines, new files 300 lines, type hints on every signature.
- No edits under `turboquant/`.
- Commits one sentence, no attribution trailer.

## Review Focus

- Ground truth shorter than 8 frames: skip with a message, no row.
- Item without `ref_audio` (preset-only group): skipped and counted.
- `--resume` on a file written by a different cell: rows are keyed by
  (group, idx, config) only, so one output file per cell is the contract.
- Frame table with a codebook count different from `num_code_groups`:
  raise, do not silently truncate.
- `first_flip` is `''` when fp16 and config argmax agree on every step.

---

### Task 1: Split prompt building out of `generate`

**Files:**
- Modify: `models/Qwen3-TTS/qwen_tts/core/models/modeling_qwen3_tts.py:2074-2285`
- Test: `tests/test_qwen_ppl.py`

**Interfaces:**
- Produces: `Qwen3TTSForConditionalGeneration.build_talker_inputs(self, input_ids, instruct_ids, ref_ids, voice_clone_prompt, languages, speakers, non_streaming_mode) -> tuple[Tensor, Tensor, Tensor, Tensor]` returning `(talker_input_embeds, talker_attention_mask, trailing_text_hiddens, tts_pad_embed)`.
- Produces: `build_talker_cache(self, turboquant_config) -> Cache`.

- [ ] **Step 1: Failing source-level test**

```python
def test_generate_delegates_prompt_building():
    src = open(_MODEL_PATH).read()
    assert "def build_talker_inputs(" in src
    assert "def build_talker_cache(" in src
    gen = src[src.index("    def generate("):]
    assert "self.build_talker_inputs(" in gen and "self.build_talker_cache(" in gen
```

- [ ] **Step 2: Run, expect FAIL on the first assert**
- [ ] **Step 3: Move lines 2074-2275 into `build_talker_inputs`, lines 2278-2285 into `build_talker_cache`; `generate` calls both**
- [ ] **Step 4: Run, expect PASS**
- [ ] **Step 5: Commit** `Split talker prompt building and cache construction out of generate`

### Task 2: `ppl_metrics.py` helpers

**Files:**
- Create: `models/Qwen3-TTS/benchmarks/ppl_metrics.py`
- Test: `tests/test_qwen_ppl.py`

**Interfaces:**
- `frame_embeds(cb0_embed: nn.Module, rest_embeds: Sequence[nn.Module], codes: Tensor) -> Tensor` `(T, G)` long to `(1, T, D)`.
- `step_input(frames: Tensor, trailing: Tensor, tts_pad: Tensor, t: int) -> Tensor` `(1, 1, D)`.
- `nll_of(logits: Tensor, targets: Tensor) -> float` mean negative log-likelihood, logits `(T, V)`.
- `kl_and_flips(logits_ref: Tensor, logits_q: Tensor) -> tuple[Tensor, float, int | str]` as VALL-E.
- `margin_stats(logits: Tensor) -> tuple[float, float]` as VALL-E.
- `done_keys(out_path: str) -> set[tuple[str, int, str]]`.

- [ ] **Step 1: Failing tests** (one per helper: embedding sum equals manual sum; step_input picks trailing then pad; nll of a one-hot-confident logit is ~0; identical logits give kl 0, agree 1, flip ''; done_keys reads a 2-row csv)
- [ ] **Step 2: Run, expect FAIL with ModuleNotFoundError**
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run, expect PASS**
- [ ] **Step 5: Commit** `Add torch-only helpers for the Qwen teacher-forced PPL script`

### Task 3: `qwen_ppl.py`

**Files:**
- Create: `models/Qwen3-TTS/benchmarks/qwen_ppl.py`

**Interfaces:**
- Consumes: `parse_configs`, `FP16_SPEC`, `config_label`, `make_config`, `load_idx_file`, `select_idxs` from the recorder; `build_talker_inputs`, `build_talker_cache` from Task 1; helpers from Task 2.
- `quant_specs(spec: str) -> list[tuple[int, int, int]]` (fp16 token dropped, error when empty).
- `teacher_forced_logits(talker, prefill, frames, trailing, tts_pad, cache) -> Tensor` `(T+1, V)` float32 CPU.

- [ ] **Step 1: Failing test for `quant_specs` via the `_single` loader**
- [ ] **Step 2: Run, expect FAIL**
- [ ] **Step 3: Write the script** (docstring with run line, `PPL_COLUMNS`, prompt builder, GT encoder, main loop as in the VALL-E script, summary print)
- [ ] **Step 4: Run, expect PASS; `./.venv/bin/ruff check` clean**
- [ ] **Step 5: Commit** `Add the Qwen3-TTS teacher-forced PPL script mirroring the VALL-E protocol`

### Task 4: run script and run book

**Files:**
- Create: `scripts/gpu/_cells.sh`, `scripts/gpu/16_qwen_ppl.sh`
- Modify: `scripts/gpu/14_qwen_keyfix.sh` (source `_cells.sh`), `docs/keyfix_experiment.md`, `docs/keyfix_reproduce.md`

- [ ] **Step 1: Move `cell_flags` to `_cells.sh`; `bash -n` both scripts**
- [ ] **Step 2: Write `16_qwen_ppl.sh`** (CELLS default `pm4 g32pre g32pp`, nine configs, IDXFILE default the 195 list, `--resume`, log per cell)
- [ ] **Step 3: Run book section with the box command and the summary read**
- [ ] **Step 4: Full suite** `./.venv/bin/pytest tests/ -q`
- [ ] **Step 5: Commit** `Add the Qwen teacher-forced PPL run script and run book entry`
