"""Torch-only helpers for the Qwen3-TTS teacher-forced PPL script (qwen_ppl.py).

Kept model-free so the laptop suite (tests/test_qwen_ppl.py) covers them.
``kl_and_flips`` and ``margin_stats`` are the VALL-E definitions
(models/VALL-E-X/benchmarks/vallex_ppl_divergence.py) so both tables agree.
"""

from __future__ import annotations

import csv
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
    kl = (logp_ref.exp() * (logp_ref - logp_q)).sum(-1)
    agree = logits_ref.argmax(-1) == logits_q.argmax(-1)
    flips = (~agree).nonzero()
    first_flip: int | str = int(flips[0]) if len(flips) else ""
    return kl, float(agree.float().mean()), first_flip


def margin_stats(logits: torch.Tensor) -> tuple[float, float]:
    """(mean, p10) of the top1-top2 logit gap per step; logits (T, V)."""
    top2 = logits.float().topk(2, dim=-1).values
    margin = top2[:, 0] - top2[:, 1]
    return float(margin.mean()), float(margin.quantile(0.10))


def done_keys(out_path: str) -> set[tuple[str, int, str]]:
    """(group, idx, config) rows already in the CSV; empty when absent."""
    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        return set()
    with open(out_path, newline="", encoding="utf-8") as fh:
        return {(r["group"], int(r["idx"]), r["config"]) for r in csv.DictReader(fh)}
