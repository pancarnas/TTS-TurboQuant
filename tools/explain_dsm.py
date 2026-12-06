#!/usr/bin/env python3
"""Explain Delayed Streams Modeling (DSM, Kyutai, arXiv 2509.08753) with figures.

DSM puts every modality on one shared time grid (Mimi codec, 12.5 Hz) and
models all streams jointly with one decoder-only Transformer. The only thing
that distinguishes ASR from TTS is WHICH stream is delayed by tau steps:

  * delay the TEXT stream  -> streaming ASR  (tau = 2.5 s default, 0.25-4 s)
  * delay the AUDIO stream -> streaming TTS  (tau = 16 steps ~ 1.28 s)

Generates four PNGs (model-free, CPU-only, matplotlib):
  dsm_1_core_idea.png      the delayed-streams trick, ASR vs TTS
  dsm_2_asr_vs_whisper.png DSM-ASR vs Whisper mechanics + WER comparison
  dsm_3_tts_mechanics.png  DSM-TTS token grid (action stream, lookahead, delay)
  dsm_4_architecture.png   Mimi codec + temporal backbone + depth sampler

Usage:
  uv run python tools/explain_dsm.py [--out docs/figures/dsm_explainer]

All numbers come from the paper (v1, Sep 2025) and its Tables 1-6.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Palette (validated light-mode set; identity by fixed slot order)
BLUE = "#257de0"    # slot 1: audio stream
ORANGE = "#f47230"  # slot 2: text stream
AQUA = "#00b894"    # slot 3: action stream
YELLOW = "#f2a600"  # slot 4: lookahead stream
INK = "#191919"
SEC = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"
PADFILL = "#efefef"
WHITE = "#ffffff"

plt.rcParams.update({
    "font.family": "sans-serif",
    "text.color": INK,
    "axes.edgecolor": BASELINE,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "savefig.dpi": 170,
})


# ---------------------------------------------------------------- helpers
def cell(ax, x, y, label, fc, tc=WHITE, w=0.92, h=0.72, fs=7.5, bold=False,
         ec="none"):
    ax.add_patch(FancyBboxPatch(
        (x + (1 - w) / 2, y), w, h,
        boxstyle="round,pad=0,rounding_size=0.10",
        fc=fc, ec=ec, lw=0.8))
    if label:
        ax.text(x + 0.5, y + h / 2, label, ha="center", va="center",
                fontsize=fs, color=tc,
                fontweight="bold" if bold else "normal")


def rowlabel(ax, y, text, color=SEC, x=-0.35, fs=9):
    ax.text(x, y + 0.36, text, ha="right", va="center", fontsize=fs,
            color=color, fontweight="bold")


def box(ax, x, y, w, h, title, lines=(), fc=WHITE, ec=BASELINE, tfs=10,
        lfs=8.5, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0,rounding_size=0.12",
                                fc=fc, ec=ec, lw=1.2))
    cy = y + h - 0.16 - 0.12
    ax.text(x + w / 2, cy, title, ha="center", va="center", fontsize=tfs,
            fontweight="bold", color=tc)
    for ln in lines:
        cy -= 0.34
        ax.text(x + w / 2, cy, ln, ha="center", va="center", fontsize=lfs,
                color=SEC)


def arrow(ax, p0, p1, color=SEC, lw=1.4, style="-|>", mut=11, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, color=color,
                                 lw=lw, mutation_scale=mut, linestyle=ls,
                                 shrinkA=2, shrinkB=2))


def off(ax, xlim, ylim):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")


# ------------------------------------------------------- figure 1: core idea
def fig_core_idea(out: Path):
    fig, axes = plt.subplots(2, 1, figsize=(13, 8.6))
    fig.suptitle("DSM in one picture — every modality on one 12.5 Hz token grid,"
                 " then delay ONE stream by τ", fontsize=14,
                 fontweight="bold", y=0.985)

    n, tau = 20, 4
    words = [("the", 2), ("cat", 5), ("sat", 9)]  # (word, start step)

    # ---- panel A: ASR = text stream delayed
    ax = axes[0]
    off(ax, (-3.2, n + 0.4), (-1.3, 4.6))
    ax.text(-3.1, 4.25, "ASR  —  delay the TEXT stream", fontsize=12,
            fontweight="bold", color=INK, ha="left")

    # spoken words brackets above the audio row
    for w, s in words:
        e = s + 3
        ax.plot([s + 0.1, e - 0.1], [3.15, 3.15], color=SEC, lw=1.2)
        ax.plot([s + 0.1, s + 0.1], [3.02, 3.15], color=SEC, lw=1.2)
        ax.plot([e - 0.1, e - 0.1], [3.02, 3.15], color=SEC, lw=1.2)
        ax.text((s + e) / 2, 3.38, f'"{w}" spoken', ha="center", fontsize=8,
                color=SEC, style="italic")

    rowlabel(ax, 2.0, "audio tokens (input)\nMimi, 80 ms each")
    for t in range(n):
        cell(ax, t, 2.0, "∿", BLUE, fs=9)

    rowlabel(ax, 0.4, "text tokens (output,\ndelayed by τ)")
    emitted = {s + tau: w for w, s in words}
    for t in range(n):
        if t in emitted:
            cell(ax, t, 0.4, emitted[t], ORANGE, bold=True)
        elif t < tau:
            cell(ax, t, 0.4, "∅", PADFILL, tc=SEC)
        else:
            cell(ax, t, 0.4, "PAD", PADFILL, tc=SEC, fs=6.5)

    # delay arrow for "cat"
    arrow(ax, (5.5, 1.95), (9.5, 1.2), color=INK, lw=1.6)
    ax.text(8.0, 1.62, "τ = 2.5 s lookahead", fontsize=9, color=INK,
            fontweight="bold", ha="center")
    ax.text(n / 2, -0.75,
            "At step t the model has heard audio up to t and writes the word spoken τ earlier — "
            "every word gets τ of FUTURE audio context.\n"
            "DSM-ASR: τ = 2.5 s ≈ 31 steps (drawn as 4); one model serves any τ in 0.25–4 s via delay conditioning.",
            ha="center", fontsize=9, color=SEC)

    # ---- panel B: TTS = audio stream delayed
    ax = axes[1]
    off(ax, (-3.2, n + 0.4), (-1.3, 4.6))
    ax.text(-3.1, 4.25, "TTS  —  delay the AUDIO stream (same model family,"
            " streams swapped)", fontsize=12, fontweight="bold", color=INK)

    rowlabel(ax, 2.6, "text tokens (input)")
    given = {s: w for w, s in words}
    for t in range(n):
        if t in given:
            cell(ax, t, 2.6, given[t], ORANGE, bold=True)
        else:
            cell(ax, t, 2.6, "PAD", PADFILL, tc=SEC, fs=6.5)

    rowlabel(ax, 1.0, "audio tokens (output,\ndelayed by τ)")
    for t in range(n):
        if t < tau:
            cell(ax, t, 1.0, "∅", PADFILL, tc=SEC)
        else:
            cell(ax, t, 1.0, "∿", BLUE, fs=9)

    arrow(ax, (5.5, 2.55), (9.5, 1.8), color=INK, lw=1.6)
    ax.text(8.1, 2.22, "τ = 16 steps ≈ 1.28 s", fontsize=9, color=INK,
            fontweight="bold", ha="center")
    ax.text(n / 2, -0.15,
            "The audio frame for step t is generated only at step t+τ, so the model already READS τ of upcoming text\n"
            "when it chooses prosody. Same trick, opposite stream. Both streams are embedded, summed, and fed to ONE\n"
            "decoder-only Transformer per step; the loss (and sampling) applies only to the delayed output stream.",
            ha="center", fontsize=9, color=SEC)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "dsm_1_core_idea.png", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------- figure 2: ASR, DSM vs Whisper
def fig_asr_vs_whisper(out: Path):
    fig = plt.figure(figsize=(13, 9.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.30,
                          wspace=0.08)
    fig.suptitle("ASR — how Whisper does it vs how DSM does it",
                 fontsize=14, fontweight="bold", y=0.98)

    # ---- Whisper mechanics
    ax = fig.add_subplot(gs[0, 0])
    off(ax, (0, 10), (0, 10))
    ax.text(5, 9.6, "Whisper — offline encoder–decoder", ha="center",
            fontsize=12, fontweight="bold")
    box(ax, 0.6, 7.0, 8.8, 1.5, "30 s mel-spectrogram window",
        ["must be complete (padded) before anything is transcribed"],
        fc="#f9f9f9")
    arrow(ax, (5, 7.0), (5, 6.3), color=INK)
    box(ax, 2.3, 5.0, 5.4, 1.3, "audio encoder",
        ["full self-attention over the whole 30 s"], fc="#f9f9f9")
    arrow(ax, (5, 5.0), (5, 4.3), color=INK)
    box(ax, 2.3, 3.0, 5.4, 1.3, "text decoder",
        ["cross-attends to the entire window"], fc="#f9f9f9")
    arrow(ax, (5, 3.0), (5, 2.65), color=INK)
    ax.text(5, 2.4, '"the cat sat ..." (all at once, after the audio)',
            ha="center", fontsize=9, color=SEC, style="italic")
    ax.text(5, 0.85,
            "To “stream” (Whisper-Streaming): re-run the encoder on a growing\n"
            "prefix every few hundred ms — repeated recompute, no batching,\n"
            "latency depends on the chunking policy and varies a lot.",
            ha="center", fontsize=8.5, color=SEC)

    # ---- DSM mechanics
    ax = fig.add_subplot(gs[0, 1])
    off(ax, (0, 10), (0, 10))
    ax.text(5, 9.6, "DSM-ASR — streaming decoder-only", ha="center",
            fontsize=12, fontweight="bold")

    nts = 9
    x0, cw = 0.9, 0.92
    ax.text(0.78, 8.45, "audio in", ha="right", fontsize=8.5, color=SEC,
            fontweight="bold")
    ax.text(0.78, 6.55, "text out", ha="right", fontsize=8.5, color=SEC,
            fontweight="bold")
    for t in range(nts):
        x = x0 + t * cw
        cell(ax, x, 8.1, "∿", BLUE, w=0.8, h=0.7, fs=8)
        lab = ["∅", "∅", "∅", "the", "PAD", "cat", "PAD", "PAD",
               "sat"][t]
        fc = ORANGE if lab not in ("PAD", "∅") else PADFILL
        tc = WHITE if fc is ORANGE else SEC
        cell(ax, x, 6.2, lab, fc, tc=tc, w=0.8, h=0.7, fs=6.5,
             bold=fc is ORANGE)
        arrow(ax, (x + 0.5, 8.1), (x + 0.5, 6.98), color=BASELINE, lw=1.0,
              mut=7)
    # lookahead shading note: "cat" is spoken at step 3 and written at step 5,
    # so audio steps 3-5 are the extra context the delay buys it
    bx, bw = x0 + 3 * cw, 2.92 * cw
    ax.add_patch(FancyBboxPatch((bx, 7.9), bw, 1.15,
                                boxstyle="round,pad=0,rounding_size=0.1",
                                fc="none", ec=INK, lw=1.2, ls=(0, (3, 2))))
    ax.text(bx + bw / 2, 9.28,
            "the extra τ of audio heard before committing “cat”",
            ha="center", fontsize=8, color=INK)
    ax.text(5, 4.3, "one decoder step per 80 ms frame; audio and text\n"
            "embeddings are summed, text is sampled with KV caching,\n"
            "like an ordinary LLM — nothing is ever recomputed",
            ha="center", fontsize=8.5, color=SEC)
    ax.text(5, 2.6,
            "latency ≈ τ, picked at inference time (delay conditioning),\n"
            "held within ≈ ±300 ms of target.\n"
            "Throughput: 400 real-time streams on one H100 —\n"
            "about 100× Whisper-Streaming.",
            ha="center", fontsize=8.5, color=INK, fontweight="bold")

    # ---- WER comparison (paper Table 1, short-form avg over 8 suites)
    ax = fig.add_subplot(gs[1, :])
    models = [
        ("Whisper large-v3 (streaming wrap)", 9.4, True),
        ("Whisper medium.en (streaming wrap)", 9.0, True),
        ("Whisper medium.en", 8.1, False),
        ("Whisper large-v3", 7.5, False),
        ("CrisperWhisper", 6.7, False),
        ("DSM-ASR  (streaming, τ = 2.5 s)", 6.4, True),
        ("Parakeet-TDT-v2", 6.1, False),
        ("Canary-Qwen-2.5B", 5.6, False),
    ]
    ypos = range(len(models))[::-1]
    for y, (name, wer, streaming) in zip(ypos, models):
        is_dsm = name.startswith("DSM")
        fc = BLUE if streaming else BASELINE
        ax.barh(y, wer, height=0.58, color=fc, zorder=3)
        ax.text(wer + 0.12, y, f"{wer:.1f}", va="center", fontsize=9,
                color=INK, fontweight="bold" if is_dsm else "normal")
        ax.text(-0.15, y, name, va="center", ha="right", fontsize=9,
                color=INK, fontweight="bold" if is_dsm else "normal")
    ax.set_xlim(0, 10.4)
    ax.set_ylim(-0.6, len(models) - 0.4)
    ax.set_yticks([])
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=SEC, labelsize=8.5)
    ax.set_xlabel("word error rate, % (lower is better)", fontsize=9,
                  color=SEC)
    ax.set_title("Short-form ASR, average WER over 8 benchmark suites"
                 " (paper Table 1)", fontsize=11, fontweight="bold", pad=10,
                 loc="left")
    ax.barh(-10, 0, color=BLUE, label="streaming")
    ax.barh(-10, 0, color=BASELINE, label="offline (needs full audio)")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.text(1.0, -0.22,
            "DSM-ASR is the only streaming system among the top ASR models — "
            "it beats both Whisper offline variants while hearing only 2.5 s ahead.\n"
            "(SeamlessStreaming, the other streaming baseline: 19.7, off scale.)",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
            color=SEC)

    fig.savefig(out / "dsm_2_asr_vs_whisper.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------- figure 3: TTS mechanics
def fig_tts_mechanics(out: Path):
    fig, ax = plt.subplots(figsize=(13.5, 8.2))
    n, tau = 17, 5  # tau = 5 for illustration, as in the paper's own Fig. 3
    off(ax, (-4.6, n + 0.4), (-3.6, 8.3))
    ax.set_title('DSM-TTS — generating "hello world", step by step'
                 "  (τ drawn as 5 steps; real model: 16 steps ≈ 1.28 s)",
                 fontsize=13, fontweight="bold", pad=14)

    # stream contents
    look = ["wor", "ld", "∅", "∅", "∅", "∅", "∅",
            "∅", "∅", "∅", "∅", "∅", "∅",
            "∅", "∅", "∅", "∅"]
    text = ["W", "hel", "lo", "PAD", "W", "wor", "ld", "PAD", "PAD", "PAD",
            "PAD", "PAD", "PAD", "PAD", "PAD", "PAD", "PAD"]
    action = [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

    y_look, y_text, y_act, y_a1, y_a2, y_a3 = 6.3, 5.1, 3.9, 2.3, 1.4, 0.5

    rowlabel(ax, y_look, "lookahead text (l = 2\nwords ahead, input)")
    for t, lab in enumerate(look):
        if lab == "∅":
            cell(ax, t, y_look, "", PADFILL, tc=SEC)
        else:
            cell(ax, t, y_look, lab, YELLOW, tc=INK, bold=True)

    rowlabel(ax, y_text, "text stream (input)")
    for t, lab in enumerate(text):
        if lab == "PAD":
            cell(ax, t, y_text, "PAD", PADFILL, tc=SEC, fs=6.5)
        elif lab == "W":
            cell(ax, t, y_text, "WORD", ORANGE, fs=6, bold=True)
        else:
            cell(ax, t, y_text, lab, ORANGE, bold=True)

    rowlabel(ax, y_act, 'action stream (output):\n"ready for next word?"')
    for t, a in enumerate(action):
        cell(ax, t, y_act, "word!" if a else "·", AQUA if a else PADFILL,
             tc=WHITE if a else SEC, fs=6.5, bold=bool(a))

    rowlabel(ax, y_a2 + 0.45, "audio codes (output,\ndelayed by τ)\nMimi RVQ × 32")
    for y, lab in ((y_a1, "codebook 1"), (y_a2, "codebook 2"),
                   (y_a3, "⋮  × 32")):
        for t in range(n):
            if t < tau:
                cell(ax, t, y, "∅", PADFILL, tc=SEC, h=0.66)
            else:
                cell(ax, t, y, "∿", BLUE, h=0.66, fs=8)
        ax.text(n + 0.1, y + 0.33, lab, fontsize=7.5, color=SEC, va="center")

    # delay arrow: text step 0 -> audio step tau
    arrow(ax, (0.5, 3.82), (tau + 0.4, 3.02), color=INK, lw=1.6)
    ax.text(2.7, 3.50, "delay τ", fontsize=9.5, color=INK,
            fontweight="bold")

    # action -> next word fed at the following step
    arrow(ax, (3.5, y_act + 0.75), (4.5, y_text - 0.05), color=AQUA, lw=1.4)

    # speaker conditioning box (bottom left, clear of the row labels)
    box(ax, -4.45, -3.1, 3.3, 2.3, "speaker conditioning",
        ["≤5 ref clips, 10 s each", "Mimi-like speaker encoder",
         "→ cross-attention", "into every backbone layer"], fc="#f9f9f9",
        tfs=9.5, lfs=8)

    ax.text(-0.9, -0.95,
            'when the action head outputs "word!", the next word\'s tokens are fed into the text stream from the following step on;\n'
            "until then the model is fed PAD. The model decides word timing and pauses itself — that is how text gets aligned onto the 12.5 Hz grid.",
            fontsize=8.8, color=INK, ha="left", va="top")
    ax.text(-0.9, -2.05,
            "Classifier-free guidance on text+speaker: logits = uncond + α·(cond − uncond), α = 2 (distilled into the public model).\n"
            "Generation is causal and text is read as it arrives, so TTS streams: 150 ms to first audio (batch 1, H100), and it keeps\n"
            "up to 64 voices in parallel at ≥ 2× real time each. Long-form synthesis (whole dialogs) comes free from the same scheme.",
            fontsize=9, color=SEC, ha="left", va="top")

    fig.savefig(out / "dsm_3_tts_mechanics.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------- figure 4: architecture
def fig_architecture(out: Path):
    fig, ax = plt.subplots(figsize=(13, 6.4))
    off(ax, (0, 26), (0, 11))
    ax.set_title("DSM architecture — one temporal backbone, a depth sampler"
                 " across codebooks, Mimi as the audio tokenizer",
                 fontsize=13, fontweight="bold", pad=12)

    # left column: tokenizers
    box(ax, 0.4, 7.4, 5.2, 2.8, "Mimi codec (frozen)",
        ["24 kHz waveform → 12.5 Hz frames",
         "RVQ: 32 codebooks × 2048 entries",
         "80 ms per step"], fc="#f9f9f9")
    box(ax, 0.4, 3.0, 5.2, 2.8, "text tokenizer",
        ["4k vocab (ASR) / 8k (TTS)",
         "WORD + PAD on the same grid",
         "word at s → index ⌊s·12.5⌋"], fc="#f9f9f9")

    # sum node
    box(ax, 7.0, 5.2, 4.2, 2.6, "embed + SUM",
        ["one vector per 80 ms step,", "all streams added together"],
        fc="#f9f9f9")
    arrow(ax, (5.6, 8.6), (7.0, 6.9), color=BLUE, lw=1.8)
    arrow(ax, (5.6, 4.4), (7.0, 6.0), color=ORANGE, lw=1.8)

    # backbone
    box(ax, 12.6, 4.6, 6.0, 3.8, "temporal Transformer",
        ["decoder-only, RoPE, KV-cached",
         "ASR: 2.6B / 48 layers / width 2048",
         "TTS: ~1B / 16 layers (+ cross-attn",
         "to speaker embeddings)"])
    arrow(ax, (11.2, 6.5), (12.6, 6.5), color=INK, lw=1.8)

    # heads
    box(ax, 20.0, 7.0, 5.6, 2.6, "ASR head",
        ["linear → text logits", "sample word / PAD"], fc="#f9f9f9")
    box(ax, 20.0, 2.6, 5.6, 3.4, "TTS depth sampler",
        ["small Transformer along the", "32 codebooks (width 1024,",
         "4 layers each, shared in", "groups of 8) → audio codes"],
        fc="#f9f9f9")
    arrow(ax, (18.6, 7.1), (20.0, 8.2), color=ORANGE, lw=1.8)
    arrow(ax, (18.6, 5.8), (20.0, 4.4), color=BLUE, lw=1.8)
    ax.text(22.8, 1.9, "→ Mimi decoder → 24 kHz waveform",
            ha="center", fontsize=9, color=SEC)

    ax.text(0.4, 1.4,
            "Training: the delayed stream is shifted by τ and the loss is computed only on output-stream tokens (input tokens are masked).\n"
            "Setting τ to the whole sequence length recovers an ordinary seq2seq model — DSM is the streaming generalization of it.\n"
            "ASR recipe: 2.5M h pseudo-labeled (Whisper-medium teacher, itself 8.1% WER) → DSM reaches 7.1%, then 6.4% after fine-tuning on 24k h of real transcripts.",
            fontsize=9, color=SEC, ha="left", va="top")

    fig.savefig(out / "dsm_4_architecture.png", bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path,
                   default=Path("docs/figures/dsm_explainer"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fig_core_idea(args.out)
    fig_asr_vs_whisper(args.out)
    fig_tts_mechanics(args.out)
    fig_architecture(args.out)
    for f in sorted(args.out.glob("dsm_*.png")):
        print(f)


if __name__ == "__main__":
    main()
