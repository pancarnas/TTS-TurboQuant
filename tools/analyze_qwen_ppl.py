"""Teacher-forced PPL / top-1 / KL summary for the Qwen3-TTS talker, pooled over rotation seeds.

Reads every results/qwen_ppl_<cell>.csv and results/qwen_ppl_<cell>_rs<seed>.csv
(models/Qwen3-TTS/benchmarks/qwen_ppl.py; the seed-42 files predate the
rotation_seed column and are tagged 42 here), keeps the idxs of --idx-file when
given, and writes a markdown report with, per (cell, config):

  * PPL, top-1 agreement and KL(fp16 || quantized), each the mean of the
    per-sentence values (the VALL-E table statistic), with the std over
    rotation seeds when more than one seed is present;
  * the paired delta-NLL to the same sentence's fp16 pass with a bootstrap 95% CI
    over (sentence, seed) pairs, and the mean eos_logp.

Model-free, pandas only. Example:

  python tools/analyze_qwen_ppl.py --results-dir results/mos/results \
      --idx-file results/mos/docs/qwen_mos_idx_list.txt \
      --out results/mos/qwen_ppl_analysis.md
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from tools.analyze_mos_keyfix import load_idx_file, md_table, paired_boot  # noqa: E402

DEFAULT_CELLS = ["pm4", "g32pp", "g32pre", "pm4nog", "pm4vg"]
_FILE_RE = re.compile(r"qwen_ppl_(?P<cell>[a-z0-9]+)(?:_rs(?P<rs>\d+))?\.csv$")


def find_files(results_dir: str, cells: list[str]) -> dict[str, list[tuple[str, int]]]:
    """cell -> [(path, rotation_seed)] for every matching file."""
    out: dict[str, list[tuple[str, int]]] = {}
    for p in sorted(glob.glob(os.path.join(results_dir, "qwen_ppl_*.csv"))):
        m = _FILE_RE.search(os.path.basename(p))
        if not m or m.group("cell") not in cells:
            continue
        out.setdefault(m.group("cell"), []).append((p, int(m.group("rs") or 42)))
    return out


def load_ppl(files: list[tuple[str, int]], idxs: set[int] | None) -> pd.DataFrame:
    frames = []
    for path, rs in files:
        d = pd.read_csv(path)
        if "rotation_seed" not in d.columns:
            d["rotation_seed"] = rs
        d["rotation_seed"] = d["rotation_seed"].fillna(rs).astype(int)
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    if idxs is not None:
        d = d[d["idx"].isin(idxs)]
    return d.drop_duplicates(["idx", "config", "rotation_seed"]).reset_index(drop=True)


def summarize_ppl(d: pd.DataFrame, n_boot: int, rng: np.random.Generator) -> pd.DataFrame:
    """One row per config: means of per-sentence ppl / top1 / kl, std over rotation seeds, paired dNLL CI."""
    fp16 = d[d["config"] == "fp16"].drop_duplicates("idx").set_index("idx")["nll"]
    rows = []
    for cfg, g in d.groupby("config", sort=False):
        seeds = sorted(g["rotation_seed"].unique())
        by_seed = g.groupby("rotation_seed")[["ppl", "top1_agree", "kl_mean"]].mean()
        diff = (g["nll"] - g["idx"].map(fp16)).dropna().to_numpy(dtype=float)
        if cfg == "fp16":
            d_mean, ci = float("nan"), (float("nan"), float("nan"))
        else:
            d_mean, ci = float(diff.mean()), paired_boot(diff, n_boot, rng)
        rows.append(
            {
                "config": cfg,
                "n_seeds": len(seeds),
                "n": int(g["idx"].nunique()),
                "ppl": float(g["ppl"].mean()),
                "ppl_std": float(by_seed["ppl"].std(ddof=0)) if len(seeds) > 1 else float("nan"),
                "top1": float(g["top1_agree"].mean()),
                "top1_std": float(by_seed["top1_agree"].std(ddof=0)) if len(seeds) > 1 else float("nan"),
                "kl": float(g["kl_mean"].mean()),
                "kl_std": float(by_seed["kl_mean"].std(ddof=0)) if len(seeds) > 1 else float("nan"),
                "dnll": d_mean,
                "dnll_lo": ci[0],
                "dnll_hi": ci[1],
                "eos_logp": float(g["eos_logp"].mean()) if "eos_logp" in g else float("nan"),
            }
        )
    out = pd.DataFrame(rows)

    def _key(c):  # fp16 first, then high to low key bits, then value bits
        m = re.match(r"K(\d)V(\d)", c)
        return (-99, -99) if c == "fp16" else ((-int(m.group(1)), -int(m.group(2))) if m else (9, 9))

    return out.iloc[sorted(range(len(out)), key=lambda i: _key(out.loc[i, "config"]))].reset_index(drop=True)


def paper_rows(summary: pd.DataFrame) -> pd.DataFrame:
    def pm(v, s, f):
        return f"{v:{f}}" + ("" if np.isnan(s) else f" ± {s:{f}}")

    out = summary.copy()
    out["PPL"] = [pm(v, s, ".2f") for v, s in zip(out["ppl"], out["ppl_std"])]
    out["top-1"] = [pm(v, s, ".3f") for v, s in zip(out["top1"], out["top1_std"])]
    out["KL"] = [pm(v, s, ".4f") for v, s in zip(out["kl"], out["kl_std"])]
    out["dNLL"] = [
        "---" if np.isnan(d) else f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"
        for d, lo, hi in zip(out["dnll"], out["dnll_lo"], out["dnll_hi"])
    ]
    return out[["config", "PPL", "top-1", "KL", "dNLL", "eos_logp", "n", "n_seeds"]]


def report(cells: dict[str, pd.DataFrame], n_boot: int, seed: int) -> tuple[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    lines = ["# Qwen3-TTS teacher-forced PPL / top-1 / KL across rotation seeds", ""]
    tables = []
    for cell, d in cells.items():
        summ = summarize_ppl(d, n_boot, rng)
        summ.insert(0, "cell", cell)
        tables.append(summ)
        lines += [
            f"## {cell}: {d['idx'].nunique()} sentences, rotation seeds "
            f"{sorted(int(x) for x in d['rotation_seed'].unique())}",
            "",
            "Means of the per-sentence values; ± = std over rotation seeds; KL = KL(fp16 || quantized) in nats; "
            "dNLL = paired difference to the sentence's fp16 NLL, 95% bootstrap CI over (sentence, seed) pairs.",
            "",
            md_table(paper_rows(summ), ["config", "PPL", "top-1", "KL", "dNLL", "eos_logp", "n", "n_seeds"],
                     {"eos_logp": "{:.3f}"}),
            "",
        ]
    table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    return "\n".join(lines), table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", required=True, help="directory holding qwen_ppl_<cell>[_rs<seed>].csv")
    ap.add_argument("--cells", default=",".join(DEFAULT_CELLS))
    ap.add_argument("--idx-file", default=None)
    ap.add_argument("--out", required=True, help="markdown report; a CSV with the same stem is written too")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cells = [c.strip() for c in args.cells.split(",") if c.strip()]
    files = find_files(args.results_dir, cells)
    if not files:
        raise SystemExit(f"no qwen_ppl_<cell>.csv under {args.results_dir} for cells {cells}")
    idxs = load_idx_file(args.idx_file)
    data = {c: load_ppl(files[c], idxs) for c in cells if c in files}
    md, table = report(data, args.boot, args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(md)
    table.to_csv(os.path.splitext(args.out)[0] + ".csv", index=False)
    print(md)


if __name__ == "__main__":
    main()
