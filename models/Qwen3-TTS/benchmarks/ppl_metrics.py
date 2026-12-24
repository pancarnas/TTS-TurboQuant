"""Torch-only helpers for the Qwen3-TTS teacher-forced PPL script (qwen_ppl.py).

Kept model-free so the laptop suite (tests/test_qwen_ppl.py) covers them.
``kl_and_flips`` and ``margin_stats`` are the VALL-E definitions
(models/VALL-E-X/benchmarks/vallex_ppl_divergence.py) so both tables agree.
"""

from __future__ import annotations

import csv
import math
import os
from collections.abc import Sequence

import torch
import torch.nn.functional as F


def frame_embeds(
    cb0_embed: torch.nn.Module,
    rest_embeds: Sequence[torch.nn.Module],
    codes: torch.Tensor,
) -> torch.Tensor:
    """Sum of all codebook embeddings per frame; codes (T, G) long -> (1, T, D).

    Same arithmetic as the talker's decode step (``codec_hiddens.sum(1)``):
    codebook 0 through the talker embedding, codebooks 1..G-1 through the code
    predictor's per-codebook embeddings.
    """
    if codes.shape[1] != len(rest_embeds) + 1:
        raise ValueError(
            f"frame table has {codes.shape[1]} codebooks, model expects {len(rest_embeds) + 1}"
        )
    out = cb0_embed(codes[:, 0])
    for i, emb in enumerate(rest_embeds, start=1):
        out = out + emb(codes[:, i])
    return out.unsqueeze(0)


def step_input(
    frames: torch.Tensor, trailing: torch.Tensor, tts_pad: torch.Tensor, t: int
) -> torch.Tensor:
    """Decode-step input for forced frame t: its embedding plus the trailing text
    hidden for step t, or the tts pad embedding once the text is used up."""
    text = trailing[:, t : t + 1] if t < trailing.shape[1] else tts_pad
    return frames[:, t : t + 1] + text


def nll_of(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Mean negative log-likelihood of targets (T,) under logits (T, V)."""
    logp = F.log_softmax(logits.float(), dim=-1)
    return float(-logp.gather(1, targets.view(-1, 1)).mean())


def kl_and_flips(
    logits_ref: torch.Tensor, logits_q: torch.Tensor
) -> tuple[torch.Tensor, float, int | str]:
    """KL(ref||q) per step, top-1 agreement, first argmax flip ('' if none)."""
    logp_ref = F.log_softmax(logits_ref.float(), dim=-1)
    logp_q = F.log_softmax(logits_q.float(), dim=-1)
    # ids masked to -inf in both (control tokens) contribute 0, not -inf - -inf = nan
    diff = (logp_ref - logp_q).masked_fill(logp_ref == float("-inf"), 0.0)
    kl = (logp_ref.exp() * diff).sum(-1)
    agree = logits_ref.argmax(-1) == logits_q.argmax(-1)
    flips = (~agree).nonzero()
    first_flip: int | str = int(flips[0]) if len(flips) else ""
    return kl, float(agree.float().mean()), first_flip


def margin_stats(logits: torch.Tensor) -> tuple[float, float]:
    """(mean, p10) of the top1-top2 logit gap per step; logits (T, V)."""
    top2 = logits.float().topk(2, dim=-1).values
    margin = top2[:, 0] - top2[:, 1]
    return float(margin.mean()), float(margin.quantile(0.10))


def mask_control_ids(
    logits: torch.Tensor, vocab_size: int, eos_id: int, n_control: int = 1024
) -> torch.Tensor:
    """Remove the codec control ids (last ``n_control`` of the vocab: pad, bos,
    think, language) from the distribution, keeping only eos among them, the
    way generate() suppresses them. logits (T, V) -> masked copy."""
    out = logits.clone()
    keep_eos = out[:, eos_id].clone()
    out[:, vocab_size - n_control :] = float("-inf")
    out[:, eos_id] = keep_eos
    return out


def eos_logp(row: torch.Tensor, eos_id: int) -> float:
    """log p(stop) from the logits of the step after the last true frame."""
    return float(F.log_softmax(row.float(), -1)[eos_id])


METRIC_COLUMNS = [
    "n_tokens",
    "nll",
    "ppl",
    "delta_nll",
    "kl_mean",
    "kl_p95",
    "top1_agree",
    "first_flip",
    "eos_logp",
    "fp16_margin_mean",
    "fp16_margin_p10",
]
ID_COLUMNS = ["group", "idx", "config", "key_bits", "value_bits", "rw"]
CELL_COLUMNS = [
    "protected_layers",
    "key_group",
    "value_group",
    "pre_rope",
    "protect_prefix",
    "prefix_codebook",
    "prefix_bits",
    "rotation_seed",  # seed of the rotation matrices (42 = the first runs)
]
PPL_COLUMNS = ID_COLUMNS + CELL_COLUMNS + METRIC_COLUMNS


def check_header(out_path: str) -> None:
    """Refuse to append to a CSV whose header differs from PPL_COLUMNS.

    Files written before the ``rotation_seed`` column have one column fewer;
    appending to them would misalign every new row. Use a fresh --out instead.
    """
    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        return
    with open(out_path, newline="", encoding="utf-8") as fh:
        have = next(csv.reader(fh), [])
    if have != PPL_COLUMNS:
        raise SystemExit(
            f"--resume: {out_path} has a different header than this branch writes "
            f"({len(have)} vs {len(PPL_COLUMNS)} columns); use a fresh --out"
        )


def score_rows(
    ref: torch.Tensor, logits: torch.Tensor | None, targets: torch.Tensor, eos_id: int
) -> list:
    """METRIC_COLUMNS values for one config; ``logits`` None = the fp16 reference row.

    ``ref``/``logits`` are (T+1, V): rows 0..T-1 score the T true frames, row T
    is the stop decision. Rounding matches the VALL-E table.
    """
    nll_ref = nll_of(ref[:-1], targets)
    m_mean, m_p10 = margin_stats(ref[:-1])
    if logits is None:
        nll, delta, kl_mean, kl_p95, agree, flip = nll_ref, 0.0, 0.0, 0.0, 1.0, ""
        last = ref[-1]
    else:
        nll = nll_of(logits[:-1], targets)
        delta = nll - nll_ref
        kl, agree, flip = kl_and_flips(ref[:-1], logits[:-1])
        kl_mean, kl_p95 = float(kl.mean()), float(kl.quantile(0.95))
        last = logits[-1]
    return [
        int(targets.numel()),
        round(nll, 6),
        round(math.exp(nll), 4),
        round(delta, 6),
        round(kl_mean, 6),
        round(kl_p95, 6),
        round(agree, 4),
        flip,
        round(eos_logp(last, eos_id), 4),
        round(m_mean, 4),
        round(m_p10, 4),
    ]


def done_keys(out_path: str) -> set[tuple[str, int, str]]:
    """(group, idx, config) rows already in the CSV; empty when absent."""
    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        return set()
    with open(out_path, newline="", encoding="utf-8") as fh:
        return {(r["group"], int(r["idx"]), r["config"]) for r in csv.DictReader(fh)}
