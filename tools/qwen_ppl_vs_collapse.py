"""Do the teacher-forced numbers predict which sentences collapsed in the audio run?

Joins one cell's teacher-forced rows (results/qwen_ppl_<cell>.csv, from
models/Qwen3-TTS/benchmarks/qwen_ppl.py) with the same cell's audio scores
(results/qwen_keyfix_<cell>_scores.csv) on (idx, config) and prints: the mean
teacher-forced metrics of collapsed (CER > 0.5) against non-collapsed rows, and
for every collapsed row where its eos_logp and kl_mean rank within its config
(fraction of sentences lower / higher). Model-free, runs on the laptop.

  python tools/qwen_ppl_vs_collapse.py --cell pm4 --results-dir results/mos/results \
      --idx-file results/mos/docs/qwen_mos_idx_list.txt
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

COLLAPSE_CER = 0.5
METRICS = ["delta_nll", "kl_mean", "kl_p95", "top1_agree", "eos_logp"]


def join_cell(
    scores: pd.DataFrame, ppl: pd.DataFrame, idxs: set[int] | None
) -> pd.DataFrame:
    """Inner join on (idx, config); the scores' config label drops its cell suffix."""
    s = scores if idxs is None else scores[scores.idx.isin(idxs)]
    s = s.assign(cfg=s.config.str.split("+").str[0], collapsed=s.cer > COLLAPSE_CER)
    p = ppl.rename(columns={"config": "cfg"})
    return s.merge(p, on=["idx", "cfg"], how="inner")


def report(joined: pd.DataFrame) -> str:
    q = joined[joined.cfg != "fp16"]
    lines = [
        f"rows {len(joined)}, quantized {len(q)}, collapsed: {int(q.collapsed.sum())}",
        q.groupby("collapsed")[METRICS].mean().round(4).to_string(),
    ]
    for cfg, g in q.groupby("cfg"):
        for _, r in g[g.collapsed].iterrows():
            lines.append(
                f"  {cfg} idx {int(r.idx)} cer {r.cer:.2f} dur {r.dur_s:.1f}s: "
                f"eos_logp {r.eos_logp:.2f} (frac lower {(g.eos_logp < r.eos_logp).mean():.2f}), "
                f"kl {r.kl_mean:.3f} (frac higher {(g.kl_mean > r.kl_mean).mean():.2f}), "
                f"delta_nll {r.delta_nll:.3f}"
            )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cell", default="pm4")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--idx-file", default=None, help="restrict to these sentence idxs")
    args = ap.parse_args()
    idxs = None
    if args.idx_file:
        with open(args.idx_file, encoding="utf-8") as fh:
            idxs = {int(x) for x in fh if x.strip() and not x.startswith("#")}
    scores = pd.read_csv(
        os.path.join(args.results_dir, f"qwen_keyfix_{args.cell}_scores.csv")
    )
    ppl = pd.read_csv(os.path.join(args.results_dir, f"qwen_ppl_{args.cell}.csv"))
    print(f"== {args.cell} ==")
    print(report(join_cell(scores, ppl, idxs)))


if __name__ == "__main__":
    main()
