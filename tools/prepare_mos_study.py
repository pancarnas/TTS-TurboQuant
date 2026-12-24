"""Prepare a MOS + SMOS listening-test clip set (KV-quant) for Qualtrics.

Works for both models. VALL-E clips are found by the historical filename
pattern; for Qwen (or any newer run) pass the keyfix score CSVs, whose ``wav``
column names each clip, plus the output dirs they live in:

  python tools/prepare_mos_study.py --with-similarity \
      --systems "natural,fp16,K4V4@0+g32+pre+pm4,K3V3@0+g32+pre+pm4,K2V2@0+g32+pre+pm4,K2V2@0+g32+vg32+pre+pm4" \
      --scores results/qwen_keyfix_pm4_scores.csv results/qwen_keyfix_pm4vg_scores.csv \
      --audio-dir models/Qwen3-TTS/benchmarks/outputs/keyfix_pm4 \
                  models/Qwen3-TTS/benchmarks/outputs/keyfix_pm4vg \
      --strata "0:0.02:12,0.02:0.1:5,0.1:0.35:3" \
      --max-speakers 5 --max-per-speaker 4 --blocks 10 \
      --data-dir data --out mos_study_qwen

``--plan-only`` runs the sentence selection from the score CSVs alone (no
torch, no audio on disk) and writes manifest_plan.csv, so the design can be
checked on a laptop before running the real build where the wavs live.

Selects clean librispeech_pc sentences and, for each, gathers the 6 systems
(natural ground-truth + fp16 + K4V4@0 + K4V2@0 + K3V3@0 + K2V2@0). With
--with-similarity it ALSO emits each sentence's reference / cloning-prompt clip,
so the survey can pair reference + stimulus for a speaker-similarity (SMOS)
rating. Every clip is loudness-normalized, resampled to 24 kHz, and given an
anonymized id so the system is not guessable; the manifest maps each id back to
sentence / system / block plus the objective CER/WER.

Runs on the box where the wavs live (clone grid pl0 output) + the LibriSpeech
ground-truth/reference audio.

  python tools/prepare_mos_study.py --with-similarity --unique-speakers \
      --stratify-by wer --strata "0:0.05:15,0.05:0.15:10,0.15:0.30:5" --blocks 2 \
      --scores results/grid_cl_pl0_scores.csv \
      --audio-dir models/VALL-E-X/benchmarks/outputs/grid_cl_pl0 \
      --data-dir data --out mos_study_clone

Sentences are WER-stratified (fp16 word-error bands) so the set spans the model's
easy/medium/hard range rather than only its cleanest outputs, giving the analysis a
real error-rate spread; --unique-speakers keeps every reference speaker distinct.
Omit --strata to fall back to cleanest-first on --stratify-by, up to --n-sentences.

A sentence is only selected if all 6 clips exist (ground truth + 5 systems), so
the design stays balanced; --with-similarity additionally needs the item's
reference recording. After auditioning, rerun with --exclude-idx N [N ...] to
swap out any sentence whose fp16/natural/reference clip has a defect unrelated to
quantization; the next-cleanest candidates fill in.

Notes written into the README:
  * pl0 audio (deployment config); seed 0.
  * natural anchor = LibriSpeech recording (resampled to 24 kHz), band-limited vs
    the synthetic clips, so it anchors "is this real speech" (attention check)
    more than a strict fidelity ceiling.
  * the reference clip is the cloning prompt (a DIFFERENT utterance by the same
    speaker), used only for the similarity rating.
  * clips are RMS-normalized to a common level (MOS is biased by loudness).
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

# librosa / numpy / soundfile / turboquant are imported lazily so that
# --plan-only runs without torch or audio libraries.

GROUP = "librispeech_pc"
SYSTEMS = ["natural", "fp16", "K4V4@0", "K4V2@0", "K3V3@0", "K2V2@0"]
TARGET_SR = 24000
TARGET_RMS_DBFS = -20.0
SEED = 0  # RNG seed for the (deterministic) clip-order shuffle


def _rms_normalize(wav):
    import numpy as np

    wav = np.asarray(wav, dtype=np.float64)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    rms = float(np.sqrt(np.mean(wav ** 2))) + 1e-9
    wav = wav * (10 ** (TARGET_RMS_DBFS / 20) / rms)
    peak = float(np.abs(wav).max())
    if peak > 0.99:
        wav = wav * (0.99 / peak)  # prevent clipping after gain
    return wav


def _load24k(path: str, max_sec: float | None = None):
    """Load any wav/flac as mono 24 kHz float (librosa resamples as needed)."""
    import librosa

    wav, _ = librosa.load(path, sr=TARGET_SR, mono=True, duration=max_sec)
    return wav


def _parse_lst_speakers_texts(data_dir: str) -> list[tuple[str, str]]:
    """(speaker, target text) per idx straight from the .lst, mirroring
    parse_librispeech_pc_lst (TAB split, skip <6-field lines) so the
    enumeration matches iter_eval_items. Used by --plan-only (torch-free)."""
    path = os.path.join(data_dir, GROUP,
                        "librispeech_pc_test_clean_cross_sentence.lst")
    out = []
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            parts = raw.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            out.append((parts[3].strip().split("-")[0], parts[5].strip()))
    return out


DEFAULT_STRATA = [(0.0, 0.05, 15), (0.05, 0.15, 10), (0.15, 0.30, 5)]


def _parse_strata(spec: str) -> list[tuple[float, float, int]]:
    """'lo:hi:quota,lo:hi:quota,...' -> [(lo, hi, quota), ...] on the fp16 metric."""
    bands = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        lo, hi, quota = part.split(":")
        bands.append((float(lo), float(hi), int(quota)))
    return bands


def _select_sentences(scores: pd.DataFrame, n: int, exclude: set[int], complete,
                      speaker_of=None, unique_speakers: bool = False,
                      max_per_speaker: int | None = None,
                      max_speakers: int | None = None,
                      stratify_by: str = "wer",
                      strata: list[tuple[float, float, int]] | None = None):
    """Choose 4-9 s sentence idxs, WER-stratified when `strata` is given.

    fp16 rows are filtered to 4-9 s. With `strata` (bands (lo, hi, quota) on the
    `stratify_by` metric), each band is filled with its lowest-metric *complete*
    sentences. Two speaker limits can be applied (shared across bands): a per-speaker
    cap (`max_per_speaker`, else 1 when `unique_speakers`) and a cap on the *number*
    of distinct speakers (`max_speakers`). Without `strata` this falls back to
    cleanest-first on `stratify_by` (cer/wer), up to `n`.

    Returns (idxs, band_of) where band_of maps idx -> "lo-hi" band label ("" in the
    cleanest-first fallback) so the caller can record it in the manifest.
    """
    d = scores
    fp = d[(d["group"] == GROUP) & (d["config"].astype(str).str.lower() == "fp16")]
    fp = fp[(fp["dur_s"] >= 4.0) & (fp["dur_s"] <= 9.0)]
    metric = stratify_by if stratify_by in ("wer", "cer") else "cer"

    # per-speaker cap: explicit --max-per-speaker, else 1 for --unique-speakers, else off
    cap = max_per_speaker if max_per_speaker is not None else (1 if unique_speakers else None)
    spk_count: Counter = Counter()  # keys = speakers already accepted

    def _take(cands: list[int], quota: int) -> tuple[list[int], list[int]]:
        """Up to `quota` complete idxs, respecting per-speaker + speaker-count caps."""
        picked, skipped_missing = [], []
        for idx in cands:
            if idx in exclude:
                continue
            if not complete(idx):
                skipped_missing.append(idx)
                continue
            if speaker_of is not None and (cap is not None or max_speakers is not None):
                spk = speaker_of(idx)
                # cap on NUMBER of distinct speakers: reject a new speaker once full
                if (max_speakers is not None and spk not in spk_count
                        and len(spk_count) >= max_speakers):
                    continue
                # cap on sentences PER speaker
                if cap is not None and spk_count[spk] >= cap:
                    continue
                spk_count[spk] += 1
            picked.append(idx)
            if len(picked) == quota:
                break
        return picked, skipped_missing

    if strata:
        idxs: list[int] = []
        band_of: dict[int, str] = {}
        all_missing: list[int] = []
        for lo, hi, quota in strata:
            band = fp[(fp[metric] >= lo) & (fp[metric] < hi)].sort_values(metric)
            picked, missing = _take([int(x) for x in band["idx"]], quota)
            all_missing += missing
            label = f"{lo:g}-{hi:g}"
            for idx in picked:
                band_of[idx] = label
            idxs += picked
            tag = "" if len(picked) == quota else "  <-- SHORT"
            print(f"{metric} band [{lo:g},{hi:g}): {len(picked)}/{quota}{tag}")
        if all_missing:
            print(f"skipped {len(all_missing)} candidates with missing clips: "
                  f"{all_missing[:12]}")
        if len(idxs) < n:
            print(f"WARNING: {len(idxs)}/{n} sentences selected (bands underfilled); "
                  "adjust --strata or check feasibility")
        return idxs, band_of

    # cleanest-first fallback (original behaviour), sorted on the chosen metric.
    # n <= 0 means "take ALL complete sentences" (used when the audio dir was already
    # built to the exact target set, e.g. the speaker-diverse MOS campaign).
    order = fp.sort_values(metric)
    cand = [int(x) for x in order["idx"]]
    take_all = n <= 0
    picked, skipped = _take(cand, len(cand) if take_all else n)
    if skipped:
        print(f"skipped {len(skipped)} candidates with missing clips: {skipped}")
    if take_all:
        print(f"selected all {len(picked)} complete sentences")
    elif len(picked) < n:
        raise SystemExit(f"only {len(picked)} usable sentences found; lower --n-sentences")
    return picked, {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", nargs="+",
                    default=["results/grid_cl_pl0_scores.csv"],
                    help="score CSV(s); several are concatenated so systems can "
                         "come from different cells' files")
    ap.add_argument("--audio-dir", nargs="+",
                    default=["models/VALL-E-X/benchmarks/outputs/grid_cl_pl0"],
                    help="dir(s) holding the generated wavs; each clip is looked "
                         "up in order")
    ap.add_argument("--systems", default=",".join(SYSTEMS),
                    help="comma list of systems; 'natural' means the LibriSpeech "
                         "recording, the rest must be config strings from the "
                         "score CSVs (default: the VALL-E ladder)")
    ap.add_argument("--gen-seed", type=int, default=0,
                    help="sampling seed row to use when the scores have a seed "
                         "column (default 0)")
    ap.add_argument("--plan-only", action="store_true",
                    help="select sentences from the score CSVs alone and write "
                         "manifest_plan.csv; no torch, no audio needed")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--n-sentences", type=int, default=20,
                    help="sentence count for cleanest-first selection; ignored when "
                         "--strata is given (N = sum of band quotas)")
    ap.add_argument("--stratify-by", choices=["wer", "cer", "none"], default="wer",
                    help="fp16 metric to rank/stratify sentences by (default wer)")
    ap.add_argument("--strata", default="",
                    help="WER/CER bands 'lo:hi:quota,...' e.g. "
                         "'0:0.05:15,0.05:0.15:10,0.15:0.30:5'; enables stratified "
                         "selection and sets N = sum of quotas")
    ap.add_argument("--unique-speakers", action="store_true",
                    help="never reuse a reference speaker (shorthand for "
                         "--max-per-speaker 1)")
    ap.add_argument("--max-per-speaker", type=int, default=None,
                    help="cap sentences per reference speaker (e.g. 3); overrides "
                         "--unique-speakers when both are given")
    ap.add_argument("--max-speakers", type=int, default=None,
                    help="cap the NUMBER of distinct reference speakers (e.g. 5); "
                         "combine with --max-per-speaker for K speakers x M sentences")
    ap.add_argument("--with-similarity", action="store_true",
                    help="also emit each sentence's reference/cloning-prompt clip "
                         "so the survey can pair reference + stimulus (SMOS)")
    ap.add_argument("--blocks", type=int, default=1,
                    help="split the sentences into N balanced blocks (recorded in "
                         "the manifest) to cap per-listener load")
    ap.add_argument("--ref-max-sec", type=float, default=10.0,
                    help="cap the reference clip length (seconds)")
    ap.add_argument("--exclude-idx", type=int, nargs="*", default=[],
                    help="sentence idxs to skip (e.g. rejected during audition)")
    ap.add_argument("--out", default="mos_study")
    args = ap.parse_args()

    systems = [s.strip() for s in args.systems.split(",") if s.strip()]

    scores = pd.concat([pd.read_csv(p) for p in args.scores], ignore_index=True)
    if "seed" in scores.columns:
        scores = scores[scores["seed"].fillna(0).astype(int) == args.gen_seed]
    scores = scores[scores["group"] == GROUP].drop_duplicates(
        subset=["idx", "config"], keep="first")

    # clip filename per (config, idx): the scores' own wav column when present
    # (Qwen keyfix runs), else the historical VALL-E pattern
    wavmap = ({(str(r.config), int(r.idx)): r.wav
               for r in scores.itertuples() if isinstance(r.wav, str)}
              if "wav" in scores.columns else {})

    def _gen_path(idx: int, config: str) -> str:
        name = wavmap.get((config, idx),
                          f"vallex_{GROUP}_{idx}_sampling_s0_{config}.wav")
        cands = [os.path.join(d, name) for d in args.audio_dir]
        return next((p for p in cands if os.path.exists(p)), cands[0])

    if args.plan_only:
        plan_items = _parse_lst_speakers_texts(args.data_dir)
        have = set(zip(scores["config"].astype(str), scores["idx"].astype(int)))

        def _complete(idx: int) -> bool:
            return idx < len(plan_items) and all(
                (s, idx) in have for s in systems if s != "natural")

        def _speaker(idx: int) -> str:
            return plan_items[idx][0] if idx < len(plan_items) else str(idx)

        def _text(idx: int) -> str:
            return plan_items[idx][1] if idx < len(plan_items) else ""
    else:
        from turboquant.eval_sentences import iter_eval_items

        items = iter_eval_items([GROUP], None, args.data_dir)

        def _complete(idx: int) -> bool:
            if idx >= len(items):
                return False
            gt = getattr(items[idx], "ground_truth_audio", None)
            if not gt or not os.path.exists(gt):
                return False
            if args.with_similarity:
                ref = getattr(items[idx], "ref_audio", None)
                if not ref or not os.path.exists(ref):
                    return False
            return all(os.path.exists(_gen_path(idx, s))
                       for s in systems if s != "natural")

        def _speaker(idx: int) -> str:
            if idx >= len(items):
                return str(idx)
            ref = (getattr(items[idx], "ref_audio", None)
                   or getattr(items[idx], "ground_truth_audio", None))
            return os.path.basename(ref).split("-")[0] if ref else str(idx)

        def _text(idx: int) -> str:
            return items[idx].text

    strata = _parse_strata(args.strata) if args.strata else None
    n_sent = sum(q for _, _, q in strata) if strata else args.n_sentences
    idxs, band_of = _select_sentences(
        scores, n_sent, set(args.exclude_idx), _complete,
        speaker_of=_speaker, unique_speakers=args.unique_speakers,
        max_per_speaker=args.max_per_speaker, max_speakers=args.max_speakers,
        stratify_by=args.stratify_by, strata=strata)

    # balanced blocks: round-robin over the cleanest-first order
    block_of = {idx: (rank % max(args.blocks, 1)) for rank, idx in enumerate(idxs)}

    clips_dir = os.path.join(args.out, "clips")
    if not args.plan_only:
        os.makedirs(clips_dir, exist_ok=True)

    def _cer_wer(idx, system):
        if system == "natural":
            return "", ""
        r = scores[(scores["group"] == GROUP) & (scores["idx"] == idx)
                   & (scores["config"] == system)]
        if r.empty:
            return "", ""
        return float(r["cer"].iloc[0]), float(r["wer"].iloc[0])

    def _write(clip_id, wav):
        import soundfile as sf

        sf.write(os.path.join(clips_dir, f"{clip_id}.wav"),
                 _rms_normalize(wav), TARGET_SR)

    manifest, missing = [], []

    # reference clips (one per sentence) — assigned r-ids, used for SMOS
    ref_id = {}
    if args.with_similarity:
        for n, idx in enumerate(idxs, start=1):
            rid = f"r{n:03d}"
            if not args.plan_only:
                ref = getattr(items[idx], "ref_audio", None)
                if not ref or not os.path.exists(ref):
                    missing.append((idx, "reference")); continue
                _write(rid, _load24k(ref, max_sec=args.ref_max_sec))
            ref_id[idx] = rid
            manifest.append({
                "clip_id": rid, "block": block_of[idx], "role": "reference",
                "system": "reference", "sentence_idx": idx, "ref_clip_id": "",
                "text": _text(idx), "orig_cer": "", "orig_wer": "",
                "wer_band": band_of.get(idx, ""),
            })

    # stimuli — shuffled within each block, then anonymized c001..cNNN
    by_block: dict[int, list[tuple[int, str]]] = {}
    for idx in idxs:
        for s in systems:
            by_block.setdefault(block_of[idx], []).append((idx, s))
    rng = random.Random(SEED)
    cnt = 0
    for b in sorted(by_block):
        lst = by_block[b][:]
        rng.shuffle(lst)
        for idx, system in lst:
            cnt += 1
            cid = f"c{cnt:03d}"
            if not args.plan_only:
                src = (getattr(items[idx], "ground_truth_audio", None)
                       if system == "natural" else _gen_path(idx, system))
                if not src or not os.path.exists(src):
                    missing.append((idx, system)); continue
                _write(cid, _load24k(src))
            cer, wer = _cer_wer(idx, system)
            manifest.append({
                "clip_id": cid, "block": b, "role": "stimulus", "system": system,
                "sentence_idx": idx, "ref_clip_id": ref_id.get(idx, ""),
                "text": _text(idx), "orig_cer": cer, "orig_wer": wer,
                "wer_band": band_of.get(idx, ""),
            })

    cols = ["clip_id", "block", "role", "system", "sentence_idx", "ref_clip_id",
            "text", "orig_cer", "orig_wer", "wer_band"]
    os.makedirs(args.out, exist_ok=True)
    manifest_name = "manifest_plan.csv" if args.plan_only else "manifest.csv"
    with open(os.path.join(args.out, manifest_name), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(manifest)

    n_stim = sum(1 for m in manifest if m["role"] == "stimulus")
    n_ref = sum(1 for m in manifest if m["role"] == "reference")

    if args.plan_only:
        df = pd.DataFrame([m for m in manifest if m["role"] == "stimulus"
                           and m["system"] != "natural"])
        df["orig_wer"] = pd.to_numeric(df["orig_wer"])
        print(f"\nplan: {len(idxs)} sentences x {len(systems)} systems "
              f"({n_stim} stimuli + {n_ref} refs), {args.blocks} block(s)")
        print("speakers:", dict(Counter(_speaker(i) for i in idxs)))
        print("\nobjective WER of the planned clips, per system:")
        print(df.groupby("system")["orig_wer"]
                .agg(["mean", "median", "max"]).round(3).to_string())
        print(f"\nmanifest -> {os.path.join(args.out, manifest_name)}")
        return

    with open(os.path.join(args.out, "README.txt"), "w", encoding="utf-8") as fh:
        fh.write(
            "MOS + SMOS listening study - KV-cache quantization\n"
            f"{len(idxs)} sentences x {len(systems)} systems = {n_stim} stimuli"
            + (f" + {n_ref} reference clips" if args.with_similarity else "") + ".\n"
            f"{args.blocks} block(s); seed {args.gen_seed}; RMS-normalized to a "
            "common level.\n"
            "clip_id is anonymized; manifest.csv maps clip_id -> block/role/system/"
            "sentence, and each stimulus's ref_clip_id points at its sentence's "
            "reference clip for the similarity rating.\n"
            "Naturalness (MOS): 5-point ACR, 'rate the naturalness/quality'.\n"
            "Similarity (SMOS): play reference (r***) then stimulus, 'how similar "
            "is the speaker'.\n"
            "natural = LibriSpeech recording resampled to 24 kHz (band-limited vs "
            "synthetic) - attention check / upper anchor.\n"
            "Attention checks: 'natural' clips score high; the lowest-bit "
            f"system's clips ({systems[-1]}) score low. Drop listeners "
            "failing both.\n"
        )

    print(f"wrote {n_stim} stimuli" + (f" + {n_ref} references" if args.with_similarity else "")
          + f" -> {clips_dir}")
    print(f"blocks: " + ", ".join(f"{b}={sum(1 for i in idxs if block_of[i]==b)} sentences"
                                  for b in sorted(set(block_of.values()))))
    print(f"manifest -> {os.path.join(args.out, 'manifest.csv')}")
    if missing:
        print(f"WARNING: {len(missing)} clips missing (sentence,system): {missing[:8]}")


if __name__ == "__main__":
    main()
