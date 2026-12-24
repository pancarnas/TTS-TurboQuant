"""Build a local HTML page for listening to the Qwen keyfix clips.

Collects every row of the keyfix score CSVs whose WER is above a threshold,
plus every quantized clip that is already on this machine, and writes one
page per run with an audio player, the fp16 counterpart when it is local,
the target text, the Whisper transcript, and the scores, sorted worst-first
inside each cell. Clips whose wav only exists on the GPU box go into a
plain-text pull list next to the page, with rsync-ready relative paths.

Pure pandas + stdlib; no model code.

Example:
    python tools/make_listening_page.py --out results/listening_check.html
"""

from __future__ import annotations

import argparse
import glob
import html
import os

import pandas as pd

SCORES_GLOB = "results/box/TTS-TurboQuant/results/qwen_keyfix_*_scores.csv"
WAV_DIRS = ["results/mos/collapse_wavs", "presentation_samples/qwen",
            "models/Qwen3-TTS/benchmarks/outputs", "failures_small"]
# clips pulled from the box may be transcoded (tools/pack_failures.py), so
# files are matched on the filename stem, any of these extensions
AUDIO_EXTS = (".wav", ".ogg", ".opus", ".mp3", ".flac")
# tab-separated: ref id, ref dur, ref text, target id, target dur, target text;
# a scores row's idx is the 0-based line number here
SENTS = {"librispeech_pc":
         "data/librispeech_pc/librispeech_pc_test_clean_cross_sentence.lst"}
# wav paths in the score CSVs are bare file names; on the box they live in
# models/Qwen3-TTS/benchmarks/outputs/keyfix_<cell>/
BOX_PREFIX = "models/Qwen3-TTS/benchmarks/outputs"


def _stem(name: str) -> str:
    return os.path.splitext(os.path.basename(name))[0]


def wav_index(dirs):
    """stem -> path; earlier dirs and the listing order above win, so an
    original wav outranks a transcoded copy."""
    idx = {}
    for d in dirs:
        for ext in AUDIO_EXTS:
            for p in glob.glob(os.path.join(d, "**", "*" + ext), recursive=True):
                idx.setdefault(_stem(p), p)
    return idx


def load_rows(threshold):
    frames = []
    for f in sorted(glob.glob(SCORES_GLOB)):
        cell = f.split("qwen_keyfix_")[1].split("_scores")[0]
        d = pd.read_csv(f)
        d["cell"] = cell
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d = d.drop_duplicates(subset=["cell", "wav"], keep="first")
    d["seed"] = d["seed"].fillna(0).astype(int)
    return d, d[(d["config"] != "fp16") & (d["wer"] >= threshold)]


def load_texts():
    texts = {}
    for group, path in SENTS.items():
        if os.path.exists(path):
            for i, line in enumerate(open(path, encoding="utf-8")):
                texts[(group, i)] = line.rstrip("\n").split("\t")[5]
    return texts


def row_html(r, wavs, rel, fp16_local, texts):
    def player(name):
        p = wavs.get(_stem(name)) if name else None
        if not p:
            return "<em>on the box</em>"
        return f'<audio controls preload="none" src="{html.escape(os.path.relpath(p, rel))}"></audio>'

    tr = r.get("transcript", "")
    tr = "" if pd.isna(tr) else tr
    return (
        f"<tr><td>{html.escape(str(r['config']))}<br><small>{r['group']} idx {r['idx']}"
        f" seed {r['seed']}</small></td>"
        f"<td>{r['wer']:.2f}</td><td>{r['cer']:.2f}</td>"
        f"<td>{r['dur_s']:.1f}s</td><td>{r['spk_sim']:.2f}</td>"
        f"<td>{player(r['wav'])}</td><td>{player(fp16_local.get((r['cell'], r['group'], r['idx'], r['seed']), ''))}</td>"
        f"<td><div class=t>{html.escape(texts.get((r['group'], r['idx']), '(text not in a local list)'))}</div>"
        f"<div class=h>{html.escape(str(tr))}</div></td></tr>"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--threshold", type=float, default=0.2,
                    help="WER at and above which a clip is listed (default 0.2)")
    ap.add_argument("--out", default="results/listening_check.html")
    args = ap.parse_args()

    wavs = wav_index(WAV_DIRS)
    texts = load_texts()
    allrows, hi = load_rows(args.threshold)

    # quantized clips already local, whatever their WER (same sentence across
    # configs makes an A/B set), joined with the high-WER selection
    local_q = allrows[(allrows["config"] != "fp16")
                      & allrows["wav"].map(lambda w: _stem(w) in wavs)]
    rows = pd.concat([hi, local_q]).drop_duplicates(subset=["cell", "wav"])

    # fp16 counterpart per (cell, group, idx, seed)
    fp = allrows[allrows["config"] == "fp16"]
    fp16_local = {(r.cell, r.group, r.idx, r.seed): r.wav
                  for r in fp.itertuples() if _stem(r.wav) in wavs}

    rel = os.path.dirname(args.out) or "."
    parts = ["<!DOCTYPE html><html><head><meta charset='utf-8'>"
             "<title>Qwen keyfix listening check</title><style>"
             "body{font-family:sans-serif;margin:24px;max-width:1300px}"
             "table{border-collapse:collapse;width:100%;margin-bottom:28px}"
             "td,th{border:1px solid #ccc;padding:6px 8px;font-size:13px;"
             "vertical-align:top;text-align:left}"
             "audio{width:230px}h2{margin-top:36px}"
             ".t{color:#222}.h{color:#a33;margin-top:4px}"
             "small{color:#666}</style></head><body>"
             "<h1>Qwen keyfix listening check</h1>"
             f"<p>Every quantized clip with WER &ge; {args.threshold}, plus every "
             "quantized clip already on this machine. Black text is the target "
             "sentence, red is what Whisper heard. Clips not downloaded from "
             "the box yet say so; the pull list sits next to this file.</p>"]

    missing = []
    rows = rows.assign(_local=rows["wav"].map(lambda w: _stem(w) in wavs))
    # cells with playable clips first, most-playable on top
    cell_order = sorted(rows["cell"].unique(),
                        key=lambda c: (-int(rows[rows["cell"] == c]["_local"].sum()), c))
    for cell in cell_order:
        g = rows[rows["cell"] == cell].sort_values("wer", ascending=False)
        n_local = int(g["_local"].sum())
        parts.append(f"<h2>{cell} &mdash; {len(g)} clips, {n_local} local</h2>")
        parts.append("<table><tr><th>config</th><th>WER</th><th>CER</th>"
                     "<th>dur</th><th>spk</th><th>clip</th><th>fp16</th>"
                     "<th>text / heard</th></tr>")
        for _, r in g.iterrows():
            parts.append(row_html(r, wavs, rel, fp16_local, texts))
            if _stem(r["wav"]) not in wavs:
                missing.append(f"{BOX_PREFIX}/keyfix_{cell}/{r['wav']}")
        parts.append("</table>")
    parts.append("</body></html>")

    os.makedirs(rel, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))
    lst = os.path.splitext(args.out)[0] + "_boxlist.txt"
    with open(lst, "w", encoding="utf-8") as fh:
        fh.write("\n".join(dict.fromkeys(missing)) + "\n")
    print(f"wrote {args.out} ({len(rows)} clips, {len(set(missing))} on the box; "
          f"pull list {lst})")


if __name__ == "__main__":
    main()
