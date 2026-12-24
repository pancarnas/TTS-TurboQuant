# MOS + SMOS listening study — build & launch plan (clone audio)

## Context
The VALL-E-X vs Qwen KV-cache-quantization thesis is experimentally complete on
**genuinely cloned audio** (the earlier "clone" runs were accidentally fixed-preset;
re-run + validated — see `memory/project-vallex-campaign-results.md` for the full
state). What remains is the **subjective listening study**: naturalness (MOS)
across the compression ladder + speaker-similarity (SMOS) against the cloning
reference. This doc rebuilds the MOS package to the final design and launches it.

**Fresh-session prereqs to read first:** `memory/project-vallex-campaign-results.md`
(campaign state), `docs/results_provenance.md` (file map), `tools/prepare_mos_study.py`,
`tools/make_qualtrics.py`.

**Key locations:**
- Eddie repo: `/exports/chss/eddie/ppls/groups/slpgpustorage/users/s2801778/tts_cw/TTS-TurboQuant`
- Clone grid audio (Eddie): `models/VALL-E-X/benchmarks/outputs/grid_clone_pl0/` (2800 wavs, seed 0)
- Clone scores (local+Eddie): `results/clone/grid_clone_pl0_scores.csv`
- Host: GitHub Pages, **public** repo → `https://pancarnas.github.io/TTS-TurboQuant/mos_clips/` (served from `docs/mos_clips/`)
- Local torch-free interpreter: `.venv/bin/python` (pandas/numpy/matplotlib/scipy; NO torch/librosa locally)
- GitHub push needs the user's PAT (osxkeychain); Eddie needs the user's SSH password.

## Final design
- **30 sentences, each a DISTINCT reference speaker** (LibriSpeech-PC has ~39 speakers → 30 unique is feasible; verify in step 1).
- **Naturalness (MOS):** all 6 systems — `natural, fp16, K4V4@0, K4V2@0, K3V3@0, K2V2@0` → 30×6 = 180 stimuli.
- **Similarity (SMOS), reference = anchor:** 4 configs — `fp16, K4V4@0, K3V3@0, K2V2@0` → 30×4 = 120 (the SMOS question already plays reference `r***` + stimulus `c***` and asks similarity to the reference; only the config list changes).
- **References:** 30 clips (one per sentence). Total clips = 180 stimuli + 30 refs = **210**.
- **Blocks: 4** (RECOMMENDED) → ~7–8 sentences/respondent → ~75 questions ≈ **~25 min**, ~6 listeners/group for a 25-person pool. (Alternative: 3 blocks → 10 sent, ~100 q, ~33 min, ~8/group. Decide before building; the rest is identical.)
- **Pool:** 20–30 listeners, randomly assigned to one group.

## Step 1 — feasibility check (Eddie, read-only)
Confirm ≥30 speakers each have a clean (low fp16 CER), 4–9 s sentence with all clips + a reference. Speaker id = first `-`-split token of the ref utterance filename (`SPK-CHAP-UTT`). A quick python over `iter_eval_items(["librispeech_pc"], None, "data")` + `results/clone/grid_clone_pl0_scores.csv` (fp16 rows, dur 4–9, cer ascending), dedup by speaker, count. If <30, drop `--n-sentences` accordingly.

## Step 2 — patch `tools/prepare_mos_study.py` (add `--unique-speakers`)
Small, four-part edit (was prototyped and reverted this session):
1. **Signature:** `def _select_sentences(scores, n, exclude, complete, speaker_of=None, unique_speakers=False):`
2. **Selection loop:** track `used_spk=set()`; before accepting an idx, if `unique_speakers and speaker_of`: `spk=speaker_of(idx); if spk in used_spk: continue; used_spk.add(spk)`.
3. **argparse:** add `ap.add_argument("--unique-speakers", action="store_true", ...)`.
4. **main:** add helper
   ```python
   def _speaker(idx):
       ref = (getattr(items[idx],"ref_audio",None) or getattr(items[idx],"ground_truth_audio",None))
       return os.path.basename(ref).split("-")[0] if ref else str(idx)
   ```
   and call `_select_sentences(..., speaker_of=_speaker, unique_speakers=args.unique_speakers)`.
`py_compile`, commit (no Claude co-author trailer — repo rule), push.

## Step 3 — rebuild on Eddie
```
git pull
rm -rf mos_study_clone     # avoid orphan clips from prior builds
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/prepare_mos_study.py --with-similarity --unique-speakers --blocks 4 \
  --n-sentences 30 --scores results/clone/grid_clone_pl0_scores.csv \
  --audio-dir models/VALL-E-X/benchmarks/outputs/grid_clone_pl0 --data-dir data \
  --out mos_study_clone
ls mos_study_clone/clips | wc -l     # expect 210 (180 stimuli + 30 refs)
```
Verify: 30 distinct speakers among the references; fp16 voices vary (F0 spread >20 Hz, using the F0 helper used all session — median autocorrelation pitch per fp16 clip). No onset-trim needed (clone audio is clean — confirmed by ear/F0 this session).

## Step 4 — host + regenerate survey (laptop)
```
REMOTE=s2801778@eddie.ecdf.ed.ac.uk:/exports/chss/eddie/ppls/groups/slpgpustorage/users/s2801778/tts_cw/TTS-TurboQuant
rm -rf mos_study_clone && scp -r "$REMOTE/mos_study_clone" .
rm -f docs/mos_clips/*.wav && cp mos_study_clone/clips/*.wav docs/mos_clips/
ls docs/mos_clips/*.wav | wc -l      # expect 210
git add docs/mos_clips && git commit -q -m "MOS: 30 unique-speaker sentences, 4 blocks" && git push
.venv/bin/python tools/make_qualtrics.py --manifest mos_study_clone/manifest.csv \
  --base-url https://pancarnas.github.io/TTS-TurboQuant/mos_clips \
  --similarity-configs "fp16,K4V4@0,K3V3@0,K2V2@0" \
  --out mos_study_clone/qualtrics_import.txt
```
Expect generator to print **180 naturalness + 120 similarity = 300 questions, ~75 per respondent** (4 blocks). `.gitignore` already un-ignores `docs/mos_clips/*.wav`.

## Step 5 — Qualtrics
- Verify Pages serves new audio: `curl -sI https://pancarnas.github.io/TTS-TurboQuant/mos_clips/c001.wav | head -1` → `HTTP/2 200`.
- **Import Survey** (Advanced Format) `qualtrics_import.txt` → 8 blocks (Block A–D × Naturalness/Similarity).
- Per-block **Question Randomization** on all 8.
- **Survey Flow → Randomizer** ("present **1**, evenly") → **4 Groups** A/B/C/D, each containing its Naturalness then Similarity block.
- Add **intro/consent** block at the very top (headphones, rate each clip independently, consent). Set participant-facing display name to something neutral like "Speech Quality Listening Study" (not "KV cache quantization").
- **Preview** → confirm ~75 questions (one group), audio plays, a similarity item shows reference + clip as two different voices. **Publish** → Distributions → Anonymous Link → send to 20–30 listeners.

## Step 6 — analysis (after responses; not yet built)
Write `tools/analyze_mos.py` (pandas only, local): Qualtrics CSV export ("Use numeric values") + `mos_study_clone/manifest.csv` joined on question ID (`nat_c###` / `sim_c###`) → per-system **MOS** and **SMOS** mean ± CI, **MOS-vs-CER** correlation, and attention-check filtering (drop listeners who score `natural` low or `K2V2@0` high on naturalness). manifest columns: `clip_id, block, role, system, sentence_idx, ref_clip_id, text, orig_cer, orig_wer`.

## Verification
- Build: 210 clips; 30 unique reference speakers; fp16 F0 spread >20 Hz (real cloning).
- Host: `c001.wav` returns 200 after the push.
- Survey: preview shows one group ≈75 questions, audio plays, SMOS pairs ref+stimulus.
- Analysis (later): per-system MOS ordering `natural ≥ fp16 ≈ K4V4 ≈ K3V3 ≥ K4V2 > K2V2`; SMOS ~flat/high (timbre preserved); attention checks separate natural (high) from K2V2 (low).

## Open follow-up (independent of this study)
User raised whether the *objective* speaker metric should compare vs the reference (standard SECS) instead of vs the fp16 output (current consistency measure). Optional re-score of `score_wav_dir.py` against `item.ref_audio` — separate from the MOS; note in the thesis which one the reported spk_sim is (currently vs-fp16 = "timbre consistency", with SMOS carrying reference-matching).
