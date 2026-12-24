# Listening-test manifests

Clip lists for the two listening tests (20 sentences, 6 systems and 20 speaker
references each, 140 clips per study).

| file | study | clips |
|---|---|---|
| `vallex_manifest.csv` | VALL-E X | `docs/mos_clips/` |
| `qwen_manifest.csv` | Qwen3-TTS | `docs/mos_qwen_clips/` |

- `clip_id`: file name of the clip, and the suffix of the survey question (`nat_<clip_id>`, `sim_<clip_id>`).
- `system`: `natural`, `fp16` or the quantized setting; `reference` for the speaker recording used in the similarity question.
- `sentence_idx`: position in the LibriSpeech-PC test-clean list. `speaker`: LibriSpeech speaker ID.
- `ref_clip_id`: the reference clip a stimulus was compared with.
- `orig_cer`, `orig_wer`: ASR error of the source clip.

The Qwen study was built with `tools/prepare_mos_study.py` on the branch
`exp/keyfix-group-prerope`; the command is in `docs/keyfix_experiment.md` there,
under "Qwen MOS study build". Where that text and this manifest differ on the
selected speakers, the manifest is correct.
