"""Per-config summary of the 195-sentence Qwen key-fix audio runs across sampling seeds.

Reads results/qwen_keyfix_<cell>_scores.csv (tools/score_wav_dir.py output; one
row per wav, columns idx, seed, config, cer, wer, spk_sim, dur_s) for every cell
present, keeps the idxs of --idx-file when given, and writes one markdown report:

  * per (cell, config): WER mean +- std over seeds (the statistic of the VALL-E
    table), CER, collapses (CER > 0.5) per seed and pooled with a 95% Wilson
    interval, runaways (collapsed and longer than 3x the same seed's fp16
    rendering), spk_sim, and the paired WER difference to the same (idx, seed)
    fp16 rendering with a bootstrap 95% CI over the pairs;
  * a paper-format table (setting | WER | dWER [CI] | CER | collapsed | spk).

Model-free, pandas only. Example:

  python tools/analyze_mos_keyfix.py --scores-dir results/mos/results \
      --idx-file results/mos/docs/qwen_mos_idx_list.txt \
      --out results/mos/mos_keyfix_analysis.md
"""

from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

COLLAPSE_CER = 0.5
RUNAWAY_RATIO = 3.0
DEFAULT_CELLS = ["pm4", "pm4nog", "pm4vg", "g32pp", "g32pre"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval of k/n (both ends in [0, 1]); (nan, nan) when n == 0."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def paired_boot(diff: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    """Percentile bootstrap 95% CI of the mean of paired differences."""
    if len(diff) == 0:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def load_idx_file(path: str | None) -> set[int] | None:
    if not path:
        return None
    with open(path, encoding="utf-8") as fh:
        return {int(line.split("#")[0]) for line in fh if line.split("#")[0].strip()}


def load_scores(path: str, idxs: set[int] | None) -> pd.DataFrame:
    """One cell's scores with base config, collapse flag and runaway flag."""
    s = pd.read_csv(path)
    if idxs is not None:
        s = s[s["idx"].isin(idxs)]
    s = s.drop_duplicates(["idx", "seed", "config"]).copy()
    s["base"] = s["config"].astype(str).str.split("+").str[0]
    s["collapse"] = (s["cer"] > COLLAPSE_CER).astype(int)
    ref = s[s["base"] == "fp16"].set_index(["idx", "seed"])
    key = list(zip(s["idx"], s["seed"]))
    s["fp16_dur"] = [ref["dur_s"].get(k, np.nan) for k in key]
    s["fp16_wer"] = [ref["wer"].get(k, np.nan) for k in key]
    s["runaway"] = ((s["collapse"] == 1) & (s["dur_s"] > RUNAWAY_RATIO * s["fp16_dur"])).astype(int)
    return s


def per_config(s: pd.DataFrame, n_boot: int, rng: np.random.Generator) -> pd.DataFrame:
    """Summary rows per base config of one cell (fp16 first, then by key/value bits)."""
    rows = []
    for base, g in s.groupby("base", sort=False):
        seeds = sorted(g["seed"].unique())
        per_seed_wer = g.groupby("seed")["wer"].mean()
        per_seed_col = g.groupby("seed")["collapse"].sum()
        k, n = int(g["collapse"].sum()), len(g)
        lo, hi = wilson(k, n)
        paired = g.dropna(subset=["fp16_wer"])
        diff = (paired["wer"] - paired["fp16_wer"]).to_numpy(dtype=float)
        if base == "fp16":
            d_mean, ci = float("nan"), (float("nan"), float("nan"))
        else:
            d_mean, ci = float(diff.mean()) if len(diff) else float("nan"), paired_boot(diff, n_boot, rng)
        rows.append(
            {
                "config": base,
                "n_seeds": len(seeds),
                "n": n,
                "wer": float(g["wer"].mean()),
                "wer_seed_std": float(per_seed_wer.std(ddof=0)) if len(seeds) > 1 else float("nan"),
                "dwer": d_mean,
                "dwer_lo": ci[0],
                "dwer_hi": ci[1],
                "cer": float(g["cer"].mean()),
                "collapse": k,
                "collapse_per_seed": "/".join(str(int(per_seed_col.get(x, 0))) for x in seeds),
                "collapse_pct": 100.0 * k / n if n else float("nan"),
                "collapse_lo": 100.0 * lo,
                "collapse_hi": 100.0 * hi,
                "runaway": int(g["runaway"].sum()),
                "spk": float(g["spk_sim"].mean()) if base != "fp16" else float("nan"),
                "dur": float(g["dur_s"].mean()),
            }
        )
    out = pd.DataFrame(rows)

    def _key(c):  # fp16 first, then high to low key bits, then value bits
        m = re.match(r"K(\d)V(\d)", c)
        return (-99, -99) if c == "fp16" else ((-int(m.group(1)), -int(m.group(2))) if m else (9, 9))

    return out.iloc[sorted(range(len(out)), key=lambda i: _key(out.loc[i, "config"]))].reset_index(drop=True)


def md_table(df: pd.DataFrame, cols: list[str], fmt: dict[str, str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float) and np.isnan(v):
                cells.append("---")
            elif c in fmt and isinstance(v, (float, np.floating, int, np.integer)):
                cells.append(fmt[c].format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def paper_rows(summary: pd.DataFrame) -> pd.DataFrame:
    """The columns of the paper table, formatted."""
    out = summary.copy()
    out["WER"] = [
        f"{w:.3f}" + (f" ± {s:.3f}" if not np.isnan(s) else "") for w, s in zip(out["wer"], out["wer_seed_std"])
    ]
    out["dWER"] = [
        "---" if np.isnan(d) else f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        for d, lo, hi in zip(out["dwer"], out["dwer_lo"], out["dwer_hi"])
    ]
    out["collapsed"] = [f"{k}/{n}" for k, n in zip(out["collapse"], out["n"])]
    out["CER"] = [f"{c:.3f}" for c in out["cer"]]
    out["spk"] = ["---" if np.isnan(v) else f"{v:.3f}" for v in out["spk"]]
    return out[["config", "WER", "dWER", "CER", "collapsed", "spk", "runaway", "n_seeds"]]


def report(scores: dict[str, pd.DataFrame], n_boot: int, seed: int) -> tuple[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    lines = ["# Qwen key-fix audio runs across sampling seeds", ""]
    all_rows = []
    for cell, s in scores.items():
        summ = per_config(s, n_boot, rng)
        summ.insert(0, "cell", cell)
        all_rows.append(summ)
        seeds = sorted(int(x) for x in s["seed"].unique())
        n_idx = s["idx"].nunique()
        lines += [
            f"## {cell}: {n_idx} sentences, seeds {seeds}",
            "",
            "Collapse = CER > 0.5; runaway = collapsed and duration > 3x the same seed's fp16 rendering; "
            "dWER = paired difference to the same (sentence, seed) fp16 rendering, 95% bootstrap CI; "
            "WER ± = std of the per-seed means.",
            "",
            md_table(
                paper_rows(summ),
                ["config", "WER", "dWER", "CER", "collapsed", "spk", "runaway", "n_seeds"],
                {},
            ),
            "",
            md_table(
                summ,
                ["config", "n", "collapse_per_seed", "collapse_pct", "collapse_lo", "collapse_hi", "dur"],
                {"collapse_pct": "{:.1f}", "collapse_lo": "{:.1f}", "collapse_hi": "{:.1f}", "dur": "{:.2f}"},
            ),
            "",
        ]
    table = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    return "\n".join(lines), table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores-dir", required=True, help="directory holding qwen_keyfix_<cell>_scores.csv")
    ap.add_argument("--cells", default=",".join(DEFAULT_CELLS), help="cells to report when their CSV exists")
    ap.add_argument("--idx-file", default=None, help="keep only these sentence idxs (one per line)")
    ap.add_argument("--out", required=True, help="markdown report; a CSV with the same stem is written too")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    idxs = load_idx_file(args.idx_file)
    scores = {}
    for cell in [c.strip() for c in args.cells.split(",") if c.strip()]:
        p = os.path.join(args.scores_dir, f"qwen_keyfix_{cell}_scores.csv")
        if os.path.exists(p):
            scores[cell] = load_scores(p, idxs)
    if not scores:
        raise SystemExit(f"no qwen_keyfix_<cell>_scores.csv under {args.scores_dir} for cells {args.cells}")
    md, table = report(scores, args.boot, args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(md)
    table.to_csv(os.path.splitext(args.out)[0] + ".csv", index=False)
    print(md)
    extra = [p for p in glob.glob(os.path.join(args.scores_dir, "qwen_keyfix_*_scores.csv"))
             if not any(p.endswith(f"qwen_keyfix_{c}_scores.csv") for c in scores)]
    if extra:
        print(f"\n(not reported, add to --cells: {', '.join(os.path.basename(p) for p in extra)})")


if __name__ == "__main__":
    main()
