"""Bar chart of SECS vs the original reference voice, per system.

Plots the output of tools/score_secs_ref.py: WavLM x-vector cosine of each MOS
stimulus against the real LibriSpeech reference it was cloned from. 'natural'
(a different real recording of the same speaker) is the ceiling any clone can
aim for; the quantized systems show what compression costs in reference
similarity. Torch-free.

  python tools/plot_secs_ref.py --scores results/secs_ref.csv \
      --out presentation/figures/valle/secs_ref_rw0.png
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# dataviz reference palette (light mode)
BLUE = "#2a78d6"
MUTEDBAR = "#b7cdea"   # lighter step of the same hue for the natural anchor
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

ORDER = ["natural", "fp16", "K4V4@0", "K3V3@0", "K4V2@0", "K2V2@0"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scores", default="results/secs_ref.csv")
    ap.add_argument("--out", default="presentation/figures/valle/secs_ref_rw0.png")
    args = ap.parse_args()

    d = pd.read_csv(args.scores)
    g = d.groupby("system")["secs"].agg(["mean", "std"])
    order = [s for s in ORDER if s in g.index]
    means = [g.loc[s, "mean"] for s in order]
    stds = [g.loc[s, "std"] for s in order]

    fig, ax = plt.subplots(figsize=(7.0, 4.0), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    colors = [MUTEDBAR if s == "natural" else BLUE for s in order]
    xs = range(len(order))
    ax.bar(xs, means, width=0.62, color=colors, zorder=3)
    ax.errorbar(xs, means, yerr=stds, fmt="none", ecolor=INK2,
                elinewidth=1, capsize=3, zorder=4)
    for x, v in zip(xs, means):
        ax.text(x, v + (max(stds) if stds else 0.01) + 0.01, f"{v:.3f}",
                ha="center", va="bottom", fontsize=9, color=INK2)

    ax.set_xticks(list(xs))
    ax.set_xticklabels(order, fontsize=9, color=INK)
    ax.set_ylabel("speaker similarity vs original recording\n(WavLM x-vector cosine)",
                  fontsize=9, color=INK2)
    lo = min(m - s for m, s in zip(means, stds)) - 0.03
    ax.set_ylim(max(0.0, lo), min(1.0, max(means) + max(stds) + 0.06))
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.set_title("Reference-voice similarity  (natural = same-speaker ceiling; "
                 "mean ± sd over 78 sentences)", fontsize=10, color=INK)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
