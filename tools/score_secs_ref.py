"""SECS vs the ORIGINAL reference voice, from the MOS study package.

The campaign spk_sim measures consistency vs the model's own fp16 output; this
scores true reference similarity (SECS): WavLM x-vector cosine of every MOS
stimulus clip against the real LibriSpeech reference recording it was cloned
from. Uses mos_study_clone/{manifest.csv,clips/} — 6 systems x 78 sentences,
all rw0/pl0, references included — so no benchmark outputs are needed.

Needs torch + transformers + soundfile (GPU box, e.g. Eddie; CPU also works,
~470 clips). Plotting the result is torch-free (tools/plot_secs_ref.py).

  python tools/score_secs_ref.py --study mos_study_clone \
      --out results/secs_ref.csv
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from tools.score_wav_dir import WavLMEmbedder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--study", default="mos_study_clone",
                    help="MOS package dir containing manifest.csv + clips/")
    ap.add_argument("--device", default=None,
                    help="cuda | cpu (default: cuda if available)")
    ap.add_argument("--out", default="results/secs_ref.csv")
    args = ap.parse_args()

    if args.device is None:
        import torch
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    m = pd.read_csv(os.path.join(args.study, "manifest.csv"))
    clips_dir = os.path.join(args.study, "clips")
    embed = WavLMEmbedder(args.device)

    cache = {}

    def emb(clip_id: str):
        if clip_id not in cache:
            cache[clip_id] = embed(os.path.join(clips_dir, f"{clip_id}.wav"))
        return cache[clip_id]

    rows = []
    stim = m[m["role"] != "reference"]
    for i, r in enumerate(stim.itertuples(), 1):
        secs = float((emb(r.clip_id) * emb(r.ref_clip_id)).sum())
        rows.append({"clip_id": r.clip_id, "system": r.system,
                     "sentence_idx": r.sentence_idx,
                     "ref_clip_id": r.ref_clip_id, "secs": round(secs, 6)})
        if i % 50 == 0:
            print(f"  {i}/{len(stim)}")

    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out}  ({len(out)} clips)")
    print(out.groupby("system")["secs"].agg(["mean", "std", "count"])
             .round(4).to_string())


if __name__ == "__main__":
    main()
