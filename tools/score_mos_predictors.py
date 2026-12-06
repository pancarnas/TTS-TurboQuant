"""Score the listening-study clips with objective MOS predictors.

Runs UTMOS22-strong (torch.hub, tarepan/SpeechMOS) and DNSMOS (speechmos
package, ONNX) over every clip in the study manifest, on CPU. Writes a
per-clip CSV and a markdown summary per system (mean with a 95% t-interval),
and, when the Qualtrics ratings file is given, the clip-level and
system-level correlation between each predictor and the human MOS.

Needs torch + speechmos, so it does NOT run in the repo's model-free venv;
use a scratch venv (see docs/keyfix_experiment.md). The aggregation half is
pure pandas and importable without torch.

Example:
    python tools/score_mos_predictors.py \
        --clips-dir mos_study_clone/clips \
        --manifest mos_study_clone/manifest.csv \
        --ratings results/final_39speaker/tables/mos_ratings_long.csv \
        --out results/mos_predictors.md
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

TARGET_SR = 16000


# --------------------------------------------------------------------------
# scoring (torch / onnx; imported lazily so the module loads without them)
# --------------------------------------------------------------------------

def _load_wav_16k(path):
    import soundfile as sf
    from scipy.signal import resample_poly

    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != TARGET_SR:
        from math import gcd

        g = gcd(sr, TARGET_SR)
        wav = resample_poly(wav, TARGET_SR // g, sr // g).astype(np.float32)
    return wav


def score_clips(paths, progress=True, hub_dir=None):
    """Return a DataFrame with utmos / dnsmos_* per clip path."""
    import torch
    from speechmos import dnsmos

    if hub_dir:  # a local, reviewed checkout of tarepan/SpeechMOS
        utmos_model = torch.hub.load(hub_dir, "utmos22_strong", source="local")
    else:
        utmos_model = torch.hub.load("tarepan/SpeechMOS:v1.2.0",
                                     "utmos22_strong", trust_repo=True)
    utmos_model.eval()
    rows = []
    for i, p in enumerate(paths):
        wav = _load_wav_16k(p)
        with torch.no_grad():
            u = float(utmos_model(torch.from_numpy(wav).unsqueeze(0), TARGET_SR))
        d = dnsmos.run(wav, TARGET_SR)
        rows.append({
            "clip_id": os.path.splitext(os.path.basename(p))[0],
            "utmos": u,
            "dnsmos_ovrl": float(d["ovrl_mos"]),
            "dnsmos_sig": float(d["sig_mos"]),
            "dnsmos_bak": float(d["bak_mos"]),
            "dnsmos_p808": float(d["p808_mos"]),
        })
        if progress and (i + 1) % 20 == 0:
            print(f"  scored {i + 1}/{len(paths)}", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# aggregation (pure pandas)
# --------------------------------------------------------------------------

def t_ci(x, level=0.95):
    """Mean and half-width of the t-interval, matching analyze_mos.py."""
    from scipy import stats

    x = np.asarray(x, dtype=float)
    m = x.mean()
    if len(x) < 2:
        return m, 0.0
    h = stats.sem(x) * stats.t.ppf((1 + level) / 2, len(x) - 1)
    return m, h


def summarize(scored, manifest):
    df = scored.merge(manifest[["clip_id", "system", "sentence_idx"]],
                      on="clip_id", how="left")
    out = []
    order = ["natural", "fp16", "K4V4@0", "K3V3@0", "K4V2@0", "K2V2@0",
             "reference"]
    systems = [s for s in order if s in set(df["system"])] + sorted(
        set(df["system"]) - set(order))
    for sys_name in systems:
        g = df[df["system"] == sys_name]
        row = {"system": sys_name, "n": len(g)}
        for col in ["utmos", "dnsmos_ovrl", "dnsmos_sig", "dnsmos_bak"]:
            m, h = t_ci(g[col])
            row[col] = f"{m:.2f} [{m - h:.2f}, {m + h:.2f}]"
        out.append(row)
    return df, pd.DataFrame(out)


def correlations(df, ratings):
    """Clip- and system-level correlation of each predictor with human MOS."""
    from scipy import stats

    nat = ratings[ratings["kind"] == "MOS"]
    human = nat.groupby("clip_id")["score"].mean().rename("human_mos")
    j = df.merge(human, on="clip_id", how="inner")
    j = j[j["system"] != "reference"]
    lines = []
    for col in ["utmos", "dnsmos_ovrl"]:
        sp = stats.spearmanr(j[col], j["human_mos"])
        pe = stats.pearsonr(j[col], j["human_mos"])
        lines.append({"predictor": col, "level": f"clip (n={len(j)})",
                      "spearman": f"{sp.statistic:.3f} (p={sp.pvalue:.3g})",
                      "pearson": f"{pe[0]:.3f} (p={pe[1]:.3g})"})
        s = j.groupby("system")[[col, "human_mos"]].mean()
        sp = stats.spearmanr(s[col], s["human_mos"])
        pe = stats.pearsonr(s[col], s["human_mos"])
        lines.append({"predictor": col, "level": f"system (n={len(s)})",
                      "spearman": f"{sp.statistic:.3f} (p={sp.pvalue:.3g})",
                      "pearson": f"{pe[0]:.3f} (p={pe[1]:.3g})"})
    return pd.DataFrame(lines)


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clips-dir", default="mos_study_clone/clips")
    ap.add_argument("--manifest", default="mos_study_clone/manifest.csv")
    ap.add_argument("--ratings", default=None,
                    help="mos_ratings_long.csv for the human correlation")
    ap.add_argument("--out", required=True,
                    help="markdown report; per-clip CSV uses the same stem")
    ap.add_argument("--hub-dir", default=None,
                    help="local checkout of tarepan/SpeechMOS to load UTMOS "
                         "from instead of torch.hub's remote fetch")
    args = ap.parse_args()

    manifest = pd.read_csv(args.manifest)
    csv_path = os.path.splitext(args.out)[0] + ".csv"

    paths = [os.path.join(args.clips_dir, f"{c}.wav")
             for c in manifest["clip_id"]]
    paths = [p for p in paths if os.path.exists(p)]

    if os.path.exists(csv_path):  # resume
        scored = pd.read_csv(csv_path)
        done = set(scored["clip_id"])
        todo = [p for p in paths
                if os.path.splitext(os.path.basename(p))[0] not in done]
        print(f"resume: {len(done)} scored, {len(todo)} to go", flush=True)
        if todo:
            scored = pd.concat([scored, score_clips(todo, hub_dir=args.hub_dir)],
                               ignore_index=True)
    else:
        print(f"scoring {len(paths)} clips on CPU", flush=True)
        scored = score_clips(paths, hub_dir=args.hub_dir)
    scored.to_csv(csv_path, index=False)

    df, summary = summarize(scored, manifest)
    parts = ["# Objective MOS predictors over the listening-study clips", "",
             f"{len(df)} clips, UTMOS22-strong + DNSMOS, CPU, 16 kHz mono.",
             "", md_table(summary), ""]
    if args.ratings:
        ratings = pd.read_csv(args.ratings)
        parts += ["## Correlation with human MOS (natural + synthetic stimuli)",
                  "", md_table(correlations(df, ratings)), ""]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))
    print(f"wrote {args.out} and {csv_path}")


if __name__ == "__main__":
    main()
