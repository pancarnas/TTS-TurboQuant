"""Cross-model collapse contrast: VALL-E (MHA) vs Qwen (GQA), grouped bars.

The headline comparison of the campaign in one figure: at matched bit-widths
(same quantizer, same sentences, librispeech_pc, rw0/pl0) Qwen collapses on
54-100% of clips while VALL-E stays at ~0%. Bars are collapse% (CER > 0.5) with
95% Wilson intervals computed from (collapse_pct, n_wav), so the zero bars
still show how firmly zero is pinned.

Reads the per-(model, group, config) summary:
  results_archive_8spk_20260804/combined_clone_summary.csv

  python tools/plot_cross_model_collapse.py \
      --out presentation/figures/cross_model/collapse_bars.png
"""

from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# dataviz reference palette (light mode) — categorical slots 1 & 2 (CVD-safe pair)
VALLE = "#2a78d6"   # blue  — slot 1
QWEN = "#eb6834"    # orange — slot 2
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

CONFIGS = ["fp16", "K4V4@0", "K4V3@0", "K3V3@0", "K4V2@0", "K2V2@0"]


def wilson(p_pct: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval (in %) for a rate given as a percentage."""
    p = p_pct / 100.0
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--summary",
                    default="results_archive_8spk_20260804/combined_clone_summary.csv")
    ap.add_argument("--group", default="librispeech_pc")
    ap.add_argument("--out",
                    default="presentation/figures/cross_model/collapse_bars.png")
    args = ap.parse_args()

    df = pd.read_csv(args.summary)
    df = df[(df.group == args.group) & df.config.isin(CONFIGS)]

    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    width = 0.38
    for off, (model, color, label) in enumerate(
            [("valle", VALLE, "VALL-E-X (MHA, 75 Hz)"),
             ("qwen", QWEN, "Qwen (GQA, 12.5 Hz)")]):
        sub = df[df.model == model].set_index("config")
        xs, ys, his, lo_err, hi_err = [], [], [], [], []
        for i, cfg in enumerate(CONFIGS):
            if cfg not in sub.index:
                continue
            row = sub.loc[cfg]
            lo, hi = wilson(row.collapse_pct, int(row.n_wav))
            xs.append(i + (off - 0.5) * width)
            ys.append(row.collapse_pct)
            his.append(hi)
            lo_err.append(max(0.0, row.collapse_pct - lo))
            hi_err.append(max(0.0, hi - row.collapse_pct))
        ax.bar(xs, ys, width=width * 0.92, color=color, label=label, zorder=3)
        ax.errorbar(xs, ys, yerr=[lo_err, hi_err], fmt="none",
                    ecolor=INK2, elinewidth=1, capsize=2.5, zorder=4)
        for x, y, hi in zip(xs, ys, his):
            ax.text(x, hi + 2.0, f"{y:.0f}", ha="center", va="bottom",
                    fontsize=8, color=INK2)

    ax.set_xticks(range(len(CONFIGS)))
    ax.set_xticklabels(CONFIGS, fontsize=9, color=INK)
    ax.set_ylabel("collapse rate  (% of clips with CER > 0.5)",
                  fontsize=9, color=INK2)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.set_title("Same quantizer, same bits — opposite fates "
                 f"({args.group}, 95% Wilson CI)", fontsize=10.5, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK2)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, facecolor=SURFACE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
