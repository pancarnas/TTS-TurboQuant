"""Transcode every high-WER Qwen keyfix clip for download (runs on the box).

Reads the keyfix score CSVs, takes every quantized row with WER at or above
the threshold, and writes a compressed mono copy of each clip (Opus when the
available ffmpeg has libopus, else MP3) under --out, one folder per cell.
Speech at 64 kbps mono is a ~15x size cut against the 24 kHz wavs, which
turns the full failure set (~1.8 GB) into a downloadable archive.

Needs an ffmpeg binary. If the box has none:  pip install imageio-ffmpeg

    python tools/pack_failures.py            # on the box, from the repo root
    tar czf failures_small.tgz failures_small
    split -b 20m failures_small.tgz failures_small.tgz.part_

On the laptop, extract at the repo root; tools/make_listening_page.py also
indexes failures_small/ and matches clips by filename stem, so the players
light up whatever the extension.
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys

import pandas as pd


def find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        sys.exit("no ffmpeg found; run: pip install imageio-ffmpeg")


def pick_codec(ffmpeg: str) -> tuple[list[str], str]:
    enc = subprocess.run([ffmpeg, "-hide_banner", "-encoders"],
                         capture_output=True, text=True).stdout
    if "libopus" in enc:
        return ["-c:a", "libopus", "-b:a", "64k"], ".ogg"
    return ["-c:a", "libmp3lame", "-b:a", "64k"], ".mp3"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores-glob", default="results/qwen_keyfix_*_scores.csv")
    ap.add_argument("--outputs-root",
                    default="models/Qwen3-TTS/benchmarks/outputs")
    ap.add_argument("--threshold", type=float, default=0.2)
    ap.add_argument("--out", default="failures_small")
    args = ap.parse_args()

    ffmpeg = find_ffmpeg()
    codec, ext = pick_codec(ffmpeg)
    print(f"ffmpeg: {ffmpeg}  ->  {ext} 64k mono")

    done = skipped = missing = 0
    for f in sorted(glob.glob(args.scores_glob)):
        cell = f.split("qwen_keyfix_")[1].split("_scores")[0]
        d = pd.read_csv(f)
        d = d[(d["config"] != "fp16")
              & (d["wer"] >= args.threshold)].drop_duplicates("wav")
        os.makedirs(os.path.join(args.out, f"keyfix_{cell}"), exist_ok=True)
        for name in d["wav"]:
            src = os.path.join(args.outputs_root, f"keyfix_{cell}", name)
            dst = os.path.join(args.out, f"keyfix_{cell}",
                               os.path.splitext(name)[0] + ext)
            if not os.path.exists(src):
                missing += 1
                continue
            if os.path.exists(dst):  # resume
                skipped += 1
                continue
            r = subprocess.run([ffmpeg, "-nostdin", "-loglevel", "error", "-y",
                                "-i", src, "-ac", "1", *codec, dst])
            if r.returncode == 0:
                done += 1
            else:
                missing += 1
        print(f"keyfix_{cell}: {len(d)} failures")
    print(f"transcoded {done}, resumed past {skipped}, missing/failed {missing}")
    print(f"next: tar czf {args.out}.tgz {args.out} && "
          f"split -b 20m {args.out}.tgz {args.out}.tgz.part_")


if __name__ == "__main__":
    main()
