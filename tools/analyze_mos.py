"""Analyze a Qualtrics MOS + SMOS export for the VALL-E KV-quant listening study.

Reads the Qualtrics CSV (3-row header: text / importId / data), joins each
`nat_<clip_id>` and `sim_<clip_id>` answer to the study manifest by clip_id, and
reports per-system MOS (naturalness) and per-config SMOS (similarity) with 95% CIs,
plus a naturalness-vs-WER correlation and the per-listener quality/attention gate.

  python tools/analyze_mos.py --responses export.csv --manifest mos_study_clone/manifest.csv

Quality gate (a listener is kept only if all hold):
  * Finished == True (or Progress == 100)
  * Duration >= --min-duration seconds
  * attention: their mean `natural` naturalness > their mean `K2V2@0` naturalness
    (someone not listening rates the real recording no higher than the worst codec)
Use --keep-all to report the gate without dropping anyone.

Values parse from either numeric ("4") or choice-text ("4 - Good") export.
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

NAT_ANCHOR = "natural"      # ground-truth recording — should score highest
SIM_TOP = "fp16"            # uncompressed clone — should be most similar
WORST = "K2V2@0"            # 2-bit floor — should score lowest


def _num(v: str):
    m = re.match(r"\s*([1-5])", str(v))
    return int(m.group(1)) if m else None


def _ci95(x: np.ndarray):
    """mean and half-width of the 95% CI (normal approx on the SEM)."""
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return np.nan, np.nan, 0
    if n == 1:
        return float(x[0]), np.nan, 1
    sem = x.std(ddof=1) / np.sqrt(n)
    return float(x.mean()), float(1.96 * sem), n


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--responses", required=True, help="Qualtrics CSV export")
    ap.add_argument("--manifest", default="mos_study_clone/manifest.csv")
    ap.add_argument("--min-duration", type=float, default=60.0,
                    help="drop responses faster than this many seconds")
    ap.add_argument("--keep-all", action="store_true",
                    help="report the quality gate but keep every response")
    ap.add_argument("--last", type=int, default=None,
                    help="use only the last N responses (drops earlier pilots)")
    ap.add_argument("--out", default=None, help="optional CSV of per-clip long data")
    args = ap.parse_args()

    raw = pd.read_csv(args.responses, dtype=str, keep_default_na=False)
    data = raw.iloc[2:].reset_index(drop=True)          # rows 0,1 are Qualtrics headers
    if args.last is not None:
        data = data.iloc[-args.last:].reset_index(drop=True)
    cols = list(raw.columns)
    natc = [c for c in cols if c.startswith("nat_")]
    simc = [c for c in cols if c.startswith("sim_")]

    man = pd.read_csv(args.manifest)
    sysof = dict(zip(man.clip_id, man.system))
    werof = dict(zip(man.clip_id, man.orig_wer))
    cerof = dict(zip(man.clip_id, man.orig_cer))

    def dur(row):
        d = row.get("Duration (in seconds)", "")
        return float(d) if str(d).replace(".", "", 1).isdigit() else np.nan

    def finished(row):
        return str(row.get("Finished", "")).lower() in ("true", "1") or \
            str(row.get("Progress", "")) == "100"

    # ---- per-listener quality / attention gate ----
    kept, dropped = [], []
    for i, row in data.iterrows():
        nat_scores = {c: _num(row[c]) for c in natc if row[c] != ""}
        nat_by_sys: dict[str, list] = {}
        for c, s in nat_scores.items():
            sys = sysof.get(c[4:])
            if s is not None and sys is not None:
                nat_by_sys.setdefault(sys, []).append(s)
        anchor = np.mean(nat_by_sys.get(NAT_ANCHOR, [np.nan]))
        worst = np.mean(nat_by_sys.get(WORST, [np.nan]))
        d = dur(row)
        reasons = []
        if not finished(row):
            reasons.append("unfinished")
        if not np.isnan(d) and d < args.min_duration:
            reasons.append(f"fast({d:.0f}s)")
        if not np.isnan(anchor) and not np.isnan(worst) and anchor < worst:
            reasons.append(f"attn(nat{anchor:.1f}<K2V2{worst:.1f})")
        (dropped if reasons else kept).append((i, reasons, d))

    print(f"responses: {len(data)}  kept: {len(kept)}  flagged: {len(dropped)}")
    for i, reasons, d in dropped:
        rid = data.iloc[i].get("ResponseId", f"row{i}")
        print(f"  FLAG {rid}: {', '.join(reasons)}")

    use_idx = [i for i, _, _ in kept] if not args.keep_all else list(range(len(data)))
    use = data.iloc[use_idx]

    # ---- long form ----
    rows = []
    for _, row in use.iterrows():
        rid = row.get("ResponseId", "")
        for c in natc:
            if row[c] != "":
                cid = c[4:]
                rows.append((rid, "MOS", sysof.get(cid), cid, _num(row[c]),
                             werof.get(cid), cerof.get(cid)))
        for c in simc:
            if row[c] != "":
                cid = c[4:]
                rows.append((rid, "SMOS", sysof.get(cid), cid, _num(row[c]),
                             werof.get(cid), cerof.get(cid)))
    long = pd.DataFrame(rows, columns=["response", "kind", "system", "clip_id",
                                       "score", "orig_wer", "orig_cer"]).dropna(subset=["score"])
    if args.out:
        long.to_csv(args.out, index=False)
        print(f"\nwrote {args.out} ({len(long)} ratings)")

    def table(kind, order):
        sub = long[long.kind == kind]
        print(f"\n=== {kind} (n listeners kept = {len(use_idx)}) ===")
        print(f"{'system':<10} {'n':>4} {'mean':>6} {'95% CI':>16}")
        present = [s for s in order if s in set(sub.system)]
        for s in present + [s for s in sorted(set(sub.system)) if s not in present]:
            m, h, n = _ci95(sub[sub.system == s].score.to_numpy(dtype=float))
            ci = f"[{m-h:.2f}, {m+h:.2f}]" if not np.isnan(h) else "n/a"
            print(f"{s:<10} {n:>4} {m:>6.2f} {ci:>16}")

    table("MOS", [NAT_ANCHOR, SIM_TOP, "K4V4@0", "K4V2@0", "K3V3@0", WORST])
    table("SMOS", [SIM_TOP, "K4V4@0", "K3V3@0", WORST])

    # ---- naturalness vs objective WER (per-clip means, synthetic systems only) ----
    syn = long[(long.kind == "MOS") & (long.system != NAT_ANCHOR)]
    per_clip = syn.groupby("clip_id").agg(mos=("score", "mean"),
                                          wer=("orig_wer", "first"),
                                          cer=("orig_cer", "first")).dropna()
    if len(per_clip) >= 3:
        pw = float(np.corrcoef(per_clip.mos, per_clip.wer)[0, 1])
        pc = float(np.corrcoef(per_clip.mos, per_clip.cer)[0, 1])
        print(f"\n=== naturalness vs objective error (per-clip, {len(per_clip)} clips) ===")
        print(f"  MOS vs WER: Pearson {pw:+.2f}  Spearman {_spearman(per_clip.mos.to_numpy(), per_clip.wer.to_numpy()):+.2f}")
        print(f"  MOS vs CER: Pearson {pc:+.2f}  Spearman {_spearman(per_clip.mos.to_numpy(), per_clip.cer.to_numpy()):+.2f}")
        print("  (negative = higher error rates get lower naturalness, as expected)")


if __name__ == "__main__":
    main()
