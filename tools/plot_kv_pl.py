"""Key×Value heatmap per protection level (pl), from grid score CSVs.

x-axis = key bits, y-axis = value bits; one panel per pl, sharing a single
color scale so pl2 vs pl0 is directly comparable. Each cell is the chosen
metric averaged over residual window AND datasets (AR configs only; fp16 is
not a K/V cell, its value is shown in the title as a reference).

  python tools/plot_kv_pl.py \
      --scores pl2=results/grid_pl2_scores.csv pl0=results/grid_pl0_scores.csv \
      --metric cer --out results/figures/kv_pl_cer.png

Needs matplotlib (pip install --user matplotlib if absent).
"""

from __future__ import annotations

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_AR = re.compile(r"^K(\d+)V(\d+)@(\d+)$")  # AR only; excludes fp16 / -nar / -both
_LABELS = {"cer": "CER", "wer": "WER", "spk_sim": "speaker sim"}
_ERROR = {"cer", "wer"}


def _grid(path: str, metric: str, rw=None, exclude=()):
    """(pivot key_bits×value_bits mean of metric, fp16 mean) from a score CSV.

    If ``rw`` is given, average only that residual window; else over all rw.
    ``exclude`` drops whole dataset groups (e.g. ellav_hard). fp16 has no rw so
    its mean is always over all remaining fp16 rows.
    """
    d = pd.read_csv(path)
    d = d[d["group"] != "smoke"]
    if exclude:
        d = d[~d["group"].isin(exclude)]
    fp16 = float(d[d["config"].astype(str).str.lower() == "fp16"][metric].mean())
    ar = d[d["config"].astype(str).str.match(_AR)].copy()
    ar["key_bits"] = ar["key_bits"].astype(int)
    ar["value_bits"] = ar["value_bits"].astype(int)
    ar["rw"] = ar["rw"].astype(int)
    if rw is not None:
        ar = ar[ar["rw"] == rw]
    piv = ar.pivot_table(index="key_bits", columns="value_bits",
                         values=metric, aggfunc="mean")
    return piv, fp16


def _draw(ax, piv, ks, vs, cmap, vmin, vmax, span, title):
    """One K×V heatmap panel; (0,0)=K4V4 top-left. Returns the image handle."""
    grid = np.full((len(ks), len(vs)), np.nan)
    for i, k in enumerate(ks):
        for j, v in enumerate(vs):
            if k in piv.index and v in piv.columns:
                grid[i, j] = piv.loc[k, v]
    im = ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(vs)), [f"V{v}" for v in vs])
    ax.set_yticks(range(len(ks)), [f"K{k}" for k in ks])
    ax.set_xlabel("value bits")
    ax.set_ylabel("key bits")
    ax.set_title(title, fontweight="bold", fontsize=10)
    for i in range(len(ks)):
        for j in range(len(vs)):
            if not np.isnan(grid[i, j]):
                # pick text color from the actual cell luminance so it stays
                # readable with reversed colormaps too
                r, g, b, _ = cmap((grid[i, j] - vmin) / span)
                dark = 0.299 * r + 0.587 * g + 0.114 * b < 0.5
                ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center",
                        fontsize=8, color="white" if dark else "black")
    ax.set_xticks(np.arange(-0.5, len(vs), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ks), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    return im


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", nargs="+", required=True,
                    metavar="label=path", help="one or more pl panels")
    ap.add_argument("--metric", default="cer", choices=list(_LABELS))
    ap.add_argument("--by-rw", action="store_true",
                    help="add rw as a dimension: rows=pl, columns=rw (each cell "
                    "a K×V heatmap). Default: average over rw.")
    ap.add_argument("--rw", type=int, default=None,
                    help="restrict to one residual window (single panel, no rw "
                    "in labels) instead of averaging over rw. Ignored with --by-rw.")
    ap.add_argument("--exclude-groups", default="ellav_hard",
                    help="comma list of datasets to drop (default ellav_hard, "
                    "whose ~0.5 fp16 CER inflates the means). Empty to keep all.")
    ap.add_argument("--out", default="results/figures/kv_pl.png")
    args = ap.parse_args()

    excl = [g.strip() for g in args.exclude_groups.split(",") if g.strip()]
    srcs = [spec.split("=", 1) for spec in args.scores]  # [(label, path), ...]
    # dark = worse everywhere: plain Blues for error metrics, reversed for
    # higher-is-better ones (spk_sim).
    cmap = plt.get_cmap("Blues" if args.metric in _ERROR else "Blues_r")
    label = _LABELS[args.metric]

    # rw columns (only when --by-rw); union across files (post-exclude).
    rws = None
    if args.by_rw:
        vals = set()
        for _, p in srcs:
            dd = pd.read_csv(p)
            dd = dd[~dd["group"].isin(excl)]
            dd = dd[dd["config"].astype(str).str.match(_AR)]
            vals |= set(dd["rw"].astype(int))
        rws = sorted(vals)

    # Build every (pl, rw) pivot once; collect fp16 per pl and a shared scale.
    cells = {}          # (row_i, col_j) -> pivot
    fp16 = {}           # label -> fp16 mean
    for ri, (lab, path) in enumerate(srcs):
        cols = rws if args.by_rw else [args.rw]
        for cj, rw in enumerate(cols):
            piv, f = _grid(path, args.metric, rw, exclude=excl)
            cells[(ri, cj)] = piv
            fp16[lab] = f

    allv = np.concatenate([p.to_numpy(dtype=float).ravel() for p in cells.values()])
    allv = allv[~np.isnan(allv)]
    vmin, vmax = float(allv.min()), float(allv.max())
    span = (vmax - vmin) or 1.0
    ks = sorted(set().union(*[p.index for p in cells.values()]), reverse=True)
    vs = sorted(set().union(*[p.columns for p in cells.values()]), reverse=True)

    nrows, ncols = len(srcs), (len(rws) if args.by_rw else 1)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(3.4 * ncols + 0.5, 3.4 * nrows + 0.8),
                             squeeze=False, constrained_layout=True)
    for ri, (lab, _path) in enumerate(srcs):
        cols = rws if args.by_rw else [None]
        for cj, rw in enumerate(cols):
            title = f"{lab} rw{rw}" if args.by_rw else lab
            _draw(axes[ri][cj], cells[(ri, cj)], ks, vs, cmap,
                  vmin, vmax, span, title)

    # fp16 is pl-independent (no quantization), so report a single value.
    # spk_sim is measured VS the fp16 output, so fp16 itself has no value (NaN).
    fp16_val = sum(fp16.values()) / len(fp16)
    if np.isnan(fp16_val):
        fig.suptitle(f"{label}   (vs fp16 output)", fontsize=14, fontweight="bold")
    else:
        fig.suptitle(f"{label}   (fp16 {label} {fp16_val:.3f})",
                     fontsize=14, fontweight="bold")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.out}  ({nrows}x{ncols} panels, metric={args.metric})")


if __name__ == "__main__":
    main()
