"""Teacher-forced PPL + KL diagnostic for the Qwen3-TTS talker.

Qwen counterpart of models/VALL-E-X/benchmarks/vallex_ppl_divergence.py. For
each librispeech_pc sentence with a ground-truth recording: encode the recording
with the 12 Hz speech tokenizer, build the same voice-clone prompt the audio
runs used, prefill the talker, then feed the true frames one step at a time
(all codebook embeddings summed plus the trailing text hidden, exactly as the
decode step does) and score codebook 0 — once at fp16, once per config. No
sampling, no code predictor, so runs pair exactly across configs. The codec
control ids generate() suppresses (pad, bos, think, language) are masked out
of every scored distribution; only eos stays. Recordings longer than
--max-forced-tokens are skipped, never truncated, so the stop row is real.

Per (sentence, config) row (--out): the VALL-E columns (nll, ppl, delta_nll,
kl_mean, kl_p95, top1_agree, first_flip, fp16 margins) plus eos_logp, the
log p(stop) after the last true frame (the stutter-loop quantity), plus the
run-wide cell columns the recorder writes, and rotation_seed. One invocation =
one cell, one output file; --resume keys rows by (group, idx, config).

The forced pass is deterministic, so the only source of run-to-run variance is
the random rotation of the quantizer: --rotation-seed (default 42, the seed of
every run so far) re-draws it. Runs at different rotation seeds go to different
--out files (scripts/gpu/16_qwen_ppl.sh RSEED) and are pooled offline.

Run from the repo root (GPU box):
  python models/Qwen3-TTS/benchmarks/qwen_ppl.py \
      --groups librispeech_pc --idx-file docs/qwen_mos_idx_list.txt \
      --configs "K4V4@0,K3V3@0,K2V2@0" --protected-layers 0 \
      --key-group 32 --pre-rope-keys --protect-prefix -1 \
      --prefix-codebook minmax --prefix-bits 4 \
      --out results/qwen_ppl_pm4.csv --resume
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import Any

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from benchmark_qwen3tts_real import Qwen3TTSModel
from kv_attn_divergence_experiment import (
    FP16_SPEC,
    config_label,
    load_idx_file,
    make_config,
    parse_configs,
    select_idxs,
)
from ppl_metrics import (
    PPL_COLUMNS,
    check_header,
    done_keys,
    frame_embeds,
    mask_control_ids,
    score_rows,
    step_input,
)

from turboquant.eval_sentences import iter_eval_items

MIN_FRAMES = 8


def quant_specs(specs: list[tuple]) -> list[tuple[int, int, int]]:
    """Drop the fp16 token (the reference always runs); error when nothing is left."""
    out = [s for s in specs if s != FP16_SPEC]
    if not out:
        raise SystemExit("--configs contained no quantized configs")
    return out


def gt_frames(wrapper: Qwen3TTSModel, gt_path: str) -> torch.Tensor:
    """All-codebook 12 Hz tokens of the ground-truth recording, (T, G) long."""
    wav, sr = wrapper._normalize_audio_inputs([gt_path])[0]
    codes = wrapper.model.speech_tokenizer.encode(wav, sr=sr).audio_codes[0]
    return codes.long().to(wrapper.model.talker.device)


def build_prompt(
    wrapper: Qwen3TTSModel, text: str, ref_audio: str, ref_text: str
) -> tuple:
    """Prefill embeds for one clone-mode sentence, as generate_voice_clone builds them.

    Returns (talker_input_embeds, attention_mask, trailing_text_hidden, tts_pad_embed).
    """
    items = wrapper.create_voice_clone_prompt(ref_audio=ref_audio, ref_text=ref_text)
    prompt = wrapper._prompt_items_to_voice_clone_prompt(items)
    input_ids = wrapper._tokenize_texts([wrapper._build_assistant_text(text)])
    ref_ids = wrapper._tokenize_texts([wrapper._build_ref_text(ref_text)])
    return wrapper.model.build_talker_inputs(
        input_ids, None, ref_ids, prompt, ["English"], None, False
    )


def teacher_forced_logits(
    core: Any,
    cfg: Any,
    prefill: torch.Tensor,
    frames: torch.Tensor,
    trailing: torch.Tensor,
    tts_pad: torch.Tensor,
) -> torch.Tensor:
    """Prefill, then one decode step per forced frame; logits (T+1, V) float32 on CPU.

    ``cfg`` None = fp16 (DynamicCache), else the TurboQuant cache generate() uses.
    Row t scores frame t (row 0 comes from the prefill); row T is the step after
    the last frame, i.e. the stop decision. Batch 1, no padding, so the default
    cache-position rope indices equal what generate() computes.
    """
    talker, cache = core.talker, core.build_talker_cache(cfg)
    out = talker.model(inputs_embeds=prefill, past_key_values=cache, use_cache=True)
    rows = [talker.codec_head(out.last_hidden_state[:, -1])]
    for t in range(frames.shape[1]):
        x = step_input(frames, trailing, tts_pad, t)
        out = talker.model(inputs_embeds=x, past_key_values=cache, use_cache=True)
        rows.append(talker.codec_head(out.last_hidden_state[:, -1]))
    tcfg = core.config.talker_config
    return mask_control_ids(
        torch.cat(rows).float().cpu(), tcfg.vocab_size, tcfg.codec_eos_token_id
    )


def cell_config(args: Any) -> dict:
    """The run-wide cell flags as make_config keyword arguments (CELL_COLUMNS order)."""
    return dict(
        protected_layers=args.protected_layers,
        key_group=args.key_group,
        value_group=args.value_group,
        pre_rope_keys=args.pre_rope_keys,
        protect_prefix=args.protect_prefix,
        prefix_codebook=args.prefix_codebook,
        prefix_bits=args.prefix_bits,
        rotation_seed=args.rotation_seed,
    )


def sentence_rows(
    wrapper: Qwen3TTSModel,
    item: Any,
    todo: list,
    need_fp16: bool,
    cell_cfg: dict,
    max_frames: int,
) -> list[list]:
    """fp16 row (if needed) plus one row per config in ``todo`` for one sentence."""
    core = wrapper.model
    frames = gt_frames(wrapper, item.ground_truth_audio)
    if not MIN_FRAMES <= frames.shape[0] <= max_frames:
        # never truncate: the stop row (eos_logp) must follow the real last frame
        print(
            f"  ground truth {frames.shape[0]} frames, outside {MIN_FRAMES}..{max_frames}; skipped"
        )
        return []
    prefill, _, trailing, tts_pad = build_prompt(
        wrapper, item.text, item.ref_audio, item.ref_text
    )
    embeds = frame_embeds(
        core.talker.get_input_embeddings(),
        list(core.talker.code_predictor.get_input_embeddings()),
        frames,
    )
    targets = frames[:, 0].cpu()
    eos = core.config.talker_config.codec_eos_token_id
    cell = [int(v) if isinstance(v, bool) else v for v in cell_cfg.values()]
    ref = teacher_forced_logits(core, None, prefill, embeds, trailing, tts_pad)
    rows = []
    if need_fp16:
        rows.append(["fp16", "", "", ""] + cell + score_rows(ref, None, targets, eos))
    for kb, vb, rw in todo:
        logits = teacher_forced_logits(
            core,
            make_config(kb, vb, rw, **cell_cfg),
            prefill,
            embeds,
            trailing,
            tts_pad,
        )
        rows.append(
            [config_label(kb, vb, rw), kb, vb, rw]
            + cell
            + score_rows(ref, logits, targets, eos)
        )
    print(f"  {len(targets)} frames, {len(rows)} rows")
    return rows


def run(args: Any, wrapper: Qwen3TTSModel) -> None:
    specs = quant_specs(parse_configs(args.configs))
    cell_cfg = cell_config(args)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    allowed = load_idx_file(args.idx_file)
    max_per_group = None if allowed is not None else args.max_per_group
    items = select_idxs(
        [
            (g, i, it)
            for g in groups
            for i, it in enumerate(iter_eval_items([g], max_per_group, args.data_dir))
        ],
        allowed,
    )
    if args.resume:
        check_header(args.out)
    done = done_keys(args.out) if args.resume else set()
    append = args.resume and os.path.exists(args.out) and os.path.getsize(args.out) > 0
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    skipped = 0
    with open(args.out, "a" if append else "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if not append:
            writer.writerow(PPL_COLUMNS)
        for group, idx, item in items:
            gt = getattr(item, "ground_truth_audio", None)
            if not gt or not os.path.exists(gt) or not getattr(item, "ref_audio", None):
                skipped += 1
                continue
            todo = [s for s in specs if (group, idx, config_label(*s)) not in done]
            need_fp16 = (group, idx, "fp16") not in done
            if not todo and not need_fp16:
                continue
            print(f"{group}#{idx}")
            for row in sentence_rows(
                wrapper, item, todo, need_fp16, cell_cfg, args.max_forced_tokens
            ):
                writer.writerow([group, idx] + row)
            fh.flush()
    if skipped:
        print(f"note: {skipped} items had no ground truth or no reference; skipped")


def print_summary(out_path: str) -> None:
    try:
        import pandas as pd

        df = pd.read_csv(out_path)
        print(f"\n== teacher-forced summary ({len(df)} rows) ==")
        cols = ["ppl", "delta_nll", "kl_mean", "top1_agree", "eos_logp"]
        print(df.groupby("config")[cols].mean().round(4))
    except Exception as exc:  # noqa: BLE001 - summary is best-effort
        print(f"(summary skipped: {exc})")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--groups", default="librispeech_pc")
    ap.add_argument("--max-per-group", type=int, default=50)
    ap.add_argument(
        "--idx-file",
        default=None,
        help="one sentence idx per line; overrides --max-per-group",
    )
    ap.add_argument("--configs", default="K4V4@0,K3V3@0,K2V2@0")
    ap.add_argument("--protected-layers", type=int, default=0)
    ap.add_argument("--key-group", type=int, default=0)
    ap.add_argument("--value-group", type=int, default=0)
    ap.add_argument("--pre-rope-keys", action="store_true")
    ap.add_argument("--protect-prefix", type=int, default=0)
    ap.add_argument("--prefix-codebook", choices=["", "kmeans", "minmax"], default="")
    ap.add_argument("--prefix-bits", type=int, default=0)
    ap.add_argument(
        "--rotation-seed",
        type=int,
        default=42,
        help="seed of the quantizer's random rotations (42 = all runs so far); "
        "the only run-to-run variance of a teacher-forced pass",
    )
    ap.add_argument(
        "--max-forced-tokens",
        type=int,
        default=240,
        help="skip recordings longer than this many frames (240 = 20 s at 12 Hz); never truncated",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", default="results/qwen_ppl.csv")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.prefix_codebook and args.protect_prefix != -1:
        raise SystemExit("--prefix-codebook requires --protect-prefix -1")
    if args.prefix_bits and not args.prefix_codebook:
        raise SystemExit("--prefix-bits requires --prefix-codebook")
    return args


def main() -> None:
    args = parse_args()
    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    print(f"loading {args.model} on {args.device} ({args.dtype})")
    wrapper = Qwen3TTSModel.from_pretrained(
        args.model, device_map=args.device, dtype=dtype.get(args.dtype, torch.bfloat16)
    )
    with torch.inference_mode():
        run(args, wrapper)
    print_summary(args.out)


if __name__ == "__main__":
    main()
