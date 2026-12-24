# Deep-research review of `paper.tex` (Compression Trade-offs of KV-Cache Quantization for Efficient Text-to-Speech)

Date: 2026-12-01. Mode: `deep-research` review mode (editor-in-chief, devil's advocate, ethics) plus source verification, a literature check of the novelty claim, and a number-by-number audit of the draft against `results/box_analysis/`. Inputs: `paper/TTS_Turboquant_Paper/paper.tex` (markup applied: `\added` kept, `\deleted` dropped), `refs.bib`, the three reports and two CSVs in `results/box_analysis/`, and `docs/keyfix_experiment.md`, `docs/keyfix_handoff.md`, `docs/paper_parked_findings.md`, the score CSVs under `results/mos/` and the tables under `results/final_39speaker/` for provenance only. This document was produced with AI assistance; every number in it is traced to one of those files or to a URL in Part A.

## Verdicts

| Reviewer | Verdict |
|---|---|
| Editor-in-chief | MAJOR REVISION (weighted 3.2/5: originality 4, rigor 3, evidence 3, coherence 3, writing 3) |
| Devil's advocate (checkpoint 3) | REVISE, two Critical items block |
| Ethics / integrity | CONDITIONAL, no Critical item |
| Source verification | 25 references: 23 PASS, 2 PARTIAL, 0 FAIL |
| Novelty ("first evaluation of KV-cache quantization in AR TTS") | Supported by the search if phrased narrowly |

## Executive summary

The science holds up and `results/box_analysis/` strengthens it. The draft, however, was written before those runs came back, and five statements in it are now wrong or superseded by the authors' own data. Nothing requires new science; it is bookkeeping, one factual correction and a rewrite of one mechanism paragraph, plus a cut of roughly a page and a half.

1. **The "2-bit values set the limit" conclusion is overturned by pm4vg.** With the same per-32-token min-max scaling applied to the values, K3V2 reaches WER 0.020 (paired dWER −0.000 [−0.005, +0.005], 1/195 collapsed) and K2V2 0.029 (+0.009 [−0.003, +0.024], 2/195) on the 195-sentence list (`mos_keyfix_analysis.md`). The abstract, the Full-list paragraph, the Per-step-damage paragraph and the Conclusion ("3 value bits") need rewriting. The g32pp teacher-forced table (`qwen_ppl_analysis.md`) shows that the 0.05-nat per-step cost the paper attributes to generated-value drift sits on the 2-bit *prompt* values: with the prompt exact, 2-bit values cost 0.003 nats (K4V2) and 0.015 (K2V2) instead of 0.046 and 0.052. The honest caveat is that value group scaling adds the same +1 bit of fp16 metadata as key scaling, so pm4vg K3V2 costs the same 3.0 effective value bits as pm4 K3V3; the gain is mechanistic, not a cheaper operating point, unless the scalars are stored compactly.
2. **The Qwen decoding statement is wrong.** The paper says "We decode greedily with seed 0 in bfloat16". The score CSVs carry `temperature=0.9` and wav names `_sampling_s0_t0.9`, and the three sampling seeds give different collapse counts (7/3/7 at K2V2), which greedy decoding cannot produce. Only the teacher-forced pass and the key-statistics pass are deterministic.
3. **Every Qwen number should move to the 3-seed values** (sampling seeds 0-2 for pm4 and g32pp K2V2; rotation seeds 42-44 for the teacher-forced table). The seed-0 ordering K3V2 worse than K2V2 (0.101 vs 0.069) was noise (0.067 ± 0.024 vs 0.059 ± 0.013), "7 to 9 runaways" conflates collapses with runaways, and the Table II row "868 / 0.29 / 3.55" becomes 947 ± 62 / 0.253 ± 0.028 / 3.97 ± 0.31.
4. **Two definitions are inconsistent.** Every pm cell quantizes the generated keys pre-RoPE (`--pre-rope-keys`), so "+g32+pm4" (Table IV) and "+g32+pre+pm4" (Table II) describe the same cell and the Method section lists pre-RoPE under "we also tried". And the memory accounting contradicts itself: Section 3.4 says 3-bit indices cost the same bytes as 4-bit, while the Qwen headline ("3 to 4 key bits", "K3V3 at 4.0 bits") uses a bits-per-element count that assumes tight packing.
5. **The novelty claim survives, the QJL justification now has citable evidence, and one related-work sentence is partly wrong.** No 2024-2026 work quantizes the KV cache of a speech-output model under speech metrics; the nearest are OCTOPUS (general audio, signal metrics), two full-duplex speech papers that *evict or compress* the cache (arXiv 2609.31224, 2610.34991), and OmniKVQuant. The TurboQuant paper never mentions softmax, but OCTOPUS §4.4 and Table 3, D'Alberto (arXiv 2605.08114) and Ben-Basat et al. (arXiv 2604.18555) support dropping the QJL stage. OmniKVQuant's captioning benchmarks do read generated tokens back from the quantized cache after a 128-token fp16 window, so "no generated token is read back" must be reworded.

Two items outside the science: the draft has no Generative-AI-use disclosure although its comments show AI-assisted drafting, and a public GitHub repository (`pancarnas/TTS-TurboQuant`) reproduces the paper's exact numbers, which de-anonymises the submission if the venue is double-blind.

---

## Part A. Source verification and literature (source_verification_agent, bibliography_agent)

### A.1 References (`refs.bib`, 25 entries; searched 2026-12-01)

Every arXiv entry was checked on its abstract page; venue claims on iclr.cc, neurips.cc, PMLR, ACL Anthology, Semantic Scholar single-paper records and the GitHub API. No FAIL.

| key | verdict | note |
|---|---|---|
| hu2026qwen3tts | PASS | arXiv 2601.15621, 16 authors match |
| lee2026wand | PASS, venue upgrade | arXiv comments now say "Accepted at Interspeech 2026" |
| lee2026tldr | PASS | arXiv 2606.09019 |
| yoo2026omnikvquant | PASS | arXiv 2609.11582, preprint |
| boss2026octopus | PASS | NeurIPS 2026 confirmed (neurips.cc poster 152912); official title capitalisation "Under optimal Squared error quantization" |
| lu2026speechkv | PASS | arXiv 2607.06827, "Submitted to SLT2026", keep as arXiv |
| zandieh2025turboquant | PASS | ICLR 2026 confirmed (iclr.cc poster 10006985) |
| tonbi2025turboquantrepo | PARTIAL | repo created 2026-03-25, so year 2026; it is a third-party from-scratch reimplementation, not "its open-source PyTorch version" |
| plachtaa2023vallexrepo | PASS | "Songting" is the GitHub profile name of Plachtaa; repo archived 21 Nov 2025 |
| zandieh2024qjl | PASS | AAAI 2025 39(24):25805-25813, DOI 10.1609/aaai.v39i24.34773 |
| liu2024kivi | PASS | PMLR 235:32332-32344 (pages addable) |
| all other entries (wang2023valle, defossez2022encodec, zhang2023vallex, du2024cosyvoice, han2024valler, ainslie2023gqa, xiao2024streamingllm, hooper2024kvquant, meister2023librispeechpc, chen2024f5tts, radford2023whisper, chen2022wavlm, lloyd1982, max1960) | PASS | venues and pages confirmed |

Limitations: OpenReview, IEEE Xplore, AAAI OJS and dblp are bot-walled; Semantic Scholar keyword search was rate-limited; Google Scholar was not available. The comment in `paper.tex` "verified against arXiv on 2026-11-05" predates several entries; this check replaces it.

### A.2 Novelty claim

Searched: arXiv API (five query families over KV cache × TTS / speech / audio / full-duplex / codec LM, 48 hits), extended web search over named TTS systems (VALL-E, CosyVoice, Qwen3-TTS, Spark-TTS, IndexTTS, Llasa, Fish-Speech, XTTS, MiniMax-Speech), speech-to-speech models (Moshi, GLM-4-Voice, Kimi-Audio, Step-Audio), omni Talkers, MusicGen/AudioLM, and the related-work sections of WAND and TLDR (neither cites any KV quantization applied to TTS).

| candidate | what it does | pre-empts the claim? |
|---|---|---|
| OCTOPUS (NeurIPS 2026, 2605.21226) | §4.3 quantizes the KV cache of AAR, a next-scale autoregressive general-audio model; LSD, log-mel MSE, SNR | Partly: nearest prior work; not speech, not next-token, no intelligibility or listener metrics. Already cited |
| OmniKVQuant (2609.11582) | 2-bit cache for Qwen2.5/3-Omni, audio-video input, text output | No. Already cited |
| Acoustic-to-Text KV Compression for Full-Duplex Speech Models (2609.31224, Shim group) | evicts older acoustic KV states in a speaking model (MiniCPM-o 4.5) | Partly for a broader "KV compression in speech-output models" claim; not quantization |
| Long-session degradation in full-duplex speech models (2610.34991) | compresses older history into KV representations, −90% KV growth | Partly, same reason; learned compression |
| R²-Omni (2611.03247, Nov 2026) | value-precision allocation in omni-LLM caches for long-form text generation | No on the abstract; full text unread, check before submission |
| VAR-Q (2611.05380) | tuning-free KV quantization for visual AR generation, generated blocks quantized in the loop | No (vision), but the closest "quantized cache during non-text AR generation" analogue |
| EDICT (2610.11437), SpeechKV, MTLA (NeurIPS 2025), AudioKV, VoxZip, WnW, C3, UNIQUE, AudioMarathon | cache management for TTS, or eviction/pooling for speech-input LLMs | No |

Verdict: the "to our knowledge, first" claim is supported if it stays "KV-cache *quantization* in autoregressive *TTS*". Suggested wording: "To our knowledge, this is the first evaluation of KV-cache quantization in autoregressive TTS; the nearest prior work quantizes the cache of a next-scale general-audio model under signal metrics [OCTOPUS], compresses the cache of full-duplex speech models by eviction [2609.31224, 2610.34991], or quantizes the cache of speech-input LLMs with text output [OmniKVQuant, SpeechKV]."

Also found: `https://github.com/pancarnas/TTS-TurboQuant` is public and its README carries the paper's exact VALL-E-X numbers (195 sentences, fp16 WER 0.104, K2V2 0.209). Not prior art, but it identifies the authors; check the venue's anonymisation policy.

### A.3 Omitting the QJL stage: what can be cited

- TurboQuant itself (2504.19874): TurboQuant_mse is Algorithm 1; TurboQuant_prod adds the 1-bit QJL residual (unbiased inner products, variance ≤ (π/2d)·‖y‖²). The paper never says which variant it uses for keys or values; its 2.5/3.5-bit settings come from an outlier-channel split, not from "MSE + 1 QJL bit"; the word "softmax" does not occur. There is no MSE-only vs prod ablation on KV tasks. Useful side fact: §4.3 states that KIVI and PolarQuant leave generated tokens unquantized while TurboQuant quantizes during streaming generation.
- OCTOPUS (NeurIPS 2026): treats TurboQuant-MSE and TurboQuant-QJL as separate baselines; §4.1 "spends one bit on its stage-1 quantizer, leaving the reconstruction one bit worse"; §4.4 "QJL buys IP accuracy, not reconstruction-path quality"; Table 3 (AAR audio, 2 bits): TurboQuant-QJL is the worst codec. The only peer-reviewed generation-path comparison found.
- D'Alberto, arXiv 2605.08114 (preprint, synthetic data only): QJL on keys inflates inner-product variance by at least π/2 independent of d; Jensen's inequality amplifies key-direction errors superlinearly into KL; "Under fair budget, MSE consistently outperforms MSE+QJL". The only written statement of the softmax-amplification argument; caveats: synthetic, single author, an internal factor inconsistency.
- Ben-Basat et al., arXiv 2604.18555: TurboQuant_prod is dominated by unbiased b-bit EDEN ("2-bit EDEN outperforms 3-bit TurboQuant_prod"); interested party. Reviewers from the quantization community know TurboQuant_mse is EDEN with S=1.
- HyperQuant, 2606.23406: the counter-view (bias correction keeps inner products unbiased and claims to beat TurboQuant and OCTOPUS).
- OmniKVQuant never mentions QJL and uses the MSE stage only.
- Community READMEs (tonbistudio, scos-lab, llama.cpp discussion 20969) assert "QJL hurts in practice" but confound it with asymmetric bits or admit buggy tests; not citable as evidence.

Suggested replacement for the TODO sentence: "We omit TurboQuant's second stage, a 1-bit QJL sketch of the residual that makes inner-product estimates unbiased but costs one bit and adds variance that the softmax can amplify [D'Alberto 2026]; follow-up work reports the MSE-only variant matching or beating the two-stage variant at equal budget on the generation path [OCTOPUS §4.4; Ben-Basat et al. 2026], and OmniKVQuant likewise uses only the MSE stage."

### A.4 OmniKVQuant, checked against its text (2609.11582)

- 30.40% retained variance, W1 0.778, KS 0.449: §2.2, Qwen2.5-Omni-**3B** on **WorldSense**; by modality keys retain 35.84% (text), 28.67% (audio), 28.70% (video); values 73.06%. The paper's Table III row is correct (the W1 0.778 coincides with the prompt-tokens row by chance); add the model size and dataset.
- Group size 32 with **MXFP4 metadata by default** (§3.1); with fp16 min/scale the paper itself says "adds one bit per element". The draft's +1 bit accounting matches the fp16 case; say that OmniKVQuant's default metadata is cheaper (about 0.27 bit per element).
- Values are **not** group-scaled; they get a modality-specific rotation from an attention-weighted covariance calibrated on 309 VGGSound clips (§2.3). The draft's "scales them per group of 32 tokens" is correct for keys; do not imply values. Contrast with the draft's finding that Qwen3-TTS generated values retain 17%.
- Decode protocol (§3.1): multiple-choice benchmarks prefill and decode one token; the three captioning benchmarks decode greedily with keys quantized every 128 tokens in groups of 32 and values after a 128-token fp16 window. So "no generated token is read back from the quantized cache" is **partly contradicted**. Safer: "Its multiple-choice benchmarks decode a single token from a quantized prompt cache; its captioning benchmarks quantize generated tokens only after a 128-token fp16 window, and all outputs are text."

### A.5 Related-work gaps a reviewer will expect (all verified to exist)

- RotateKV (IJCAI 2025, 2501.16383): outlier-aware Hadamard rotations, pre-RoPE grouped-head rotation, **attention-sink-aware quantization that protects sink tokens**. Directly relevant to the prompt-key finding; cited by TurboQuant.
- QuaRot (NeurIPS 2024, 2404.00456) and SpinQuant (ICLR 2025, 2405.16406): the canonical rotation references next to TurboQuant.
- PolarQuant (Han et al., Google, 2502.02617): random preconditioning plus polar transform, no per-block metadata; baseline in TurboQuant and OCTOPUS.
- OSCAR (2605.17757): shows fixed Hadamard rotations fail at 2 bits, fits per-layer rotations offline; same diagnosis as the draft, different fix.
- KVTC (ICLR 2026, 2511.01815), TurboAngle (2603.27467, per-layer K/V precision), HyperQuant, Ben-Basat et al., D'Alberto (above), VAR-Q (2611.05380), R²-Omni (2611.03247).
- Speech-input LLM cache compression: MTLA (NeurIPS 2025, 2505.13544), AudioKV (2604.06694), VoxZip (2608.08569), WnW (2608.22704), AudioMarathon (2510.07293). One sentence covers them.
- Speech-output cache management: 2609.31224 and 2610.34991 (above) belong in the Gap paragraph.

---
## Part B. Number audit: paper.tex against results/box_analysis (orchestrator, independent of the review agents)

Sources: `paper.tex` (markup applied), `results/box_analysis/{keyfix_analysis,mos_keyfix_analysis,qwen_ppl_analysis}.md` and the two CSVs, with `docs/keyfix_experiment.md` and the score CSVs used only to resolve definitions and provenance.

### B.1 Setup statements that are wrong or inconsistent with the data

| # | Paper says | Evidence | Fix |
|---|---|---|---|
| B1 | "We decode greedily with seed 0 in bfloat16" (Second model) | `results/mos/results/qwen_keyfix_pm4_scores.csv` rows carry `temperature=0.9` and wav names `..._sampling_s0_t0.9_...`; run book: "the audio runs SAMPLE at temperature 0.9". Only the fp16 divergence pass and the key statistics (`key_gauss_stats.py`) are greedy. | State: free-running audio sampled at T=0.9 with seeds 0-2; teacher-forced and key-statistics passes greedy/deterministic. This also changes the reading of "seed" and of K4V4 scoring below fp16. |
| B2 | pm4 described as prompt codebook + group scaling; pre-RoPE listed under "we also tried"; `tab:qwen` caption says "+g32+pm4", `tab:accum` caption says "+g32+pre+pm4" | Cell table in run book: pm4 = `--key-group 32 --pre-rope-keys --protect-prefix -1 --prefix-codebook minmax --prefix-bits 4`, i.e. pre-RoPE is part of every pm cell. McNemar in keyfix_analysis §2: g32 vs g32pre at K3V3, 14 vs 3 discordant collapses, p=0.013, so pre-RoPE is not inert when stacked on g32. | Define pm4 once as g32+pre+4-bit min-max prompt and use the same label in both captions; either report a pm4-without-pre cell or say pre-RoPE is included because it lowered K3V3 collapse 28% to 6% on the 50-sentence set. |
| B3 | "Qwen3-TTS synthesises the same 195 sentences with seed 0" | mos_keyfix_analysis: pm4 (7 configs) and g32pp K2V2 now have seeds 0,1,2 (585 clips). | Report 3 seeds; keep seed 0 only for pm4vg, pm4nog, g32pre. |
| B4 | Intro and Conclusion: keys "cover only a sixth of the range the codebook expects" | tab:drift: retained *variance* 16.6%. One sixth of the variance is about 0.41 of the spread. | "a sixth of the variance" (abstract already says "much smaller range", fine). |
| B5 | "The failures are runaways. The talker does not stop, and the output runs five to six times the fp16 length" (plain cell) | keyfix_analysis §9: plain K3V3 50/50 runaway, ratio median 6.14; plain K2V2 only 22/50 runaway, 7 stopped early, median ratio 2.59; plain K2V4 21 runaway, 12 stopped. | True for K3V3 plain only. At K2V2 plain, less than half are runaways. Rephrase. |
| B6 | tab:accum caption: "the last row stores the prompt keys at 2 bits instead of the 4-bit prompt codebook" | The row is the g32pre cell. g32pre differs from pm4 in prompt *keys* only (both quantize prompt values at b bits on the fixed codebook; generated keys g32+pre in both). Statement is correct; the caption should name the cell (g32pre) so it is reproducible. | Name the cell. |

### B.2 Table-by-table agreement

**Table tab:qwen (paper, seed 0, 195 sentences, pm4 cell).** Every seed-0 number matches the run-book table (`keyfix_experiment.md`, "Results, MOS objective run") and the box_analysis seed-0 rows. The 3-seed values now available supersede them:

| setting | paper (seed 0) WER / dWER [CI] / collapsed | box_analysis 3 seeds WER / dWER [CI] / collapsed / runaway |
|---|---|---|
| fp16 | .023 / — / 2/195 | 0.020 ± 0.002 / — / 4/585 / 0 |
| K4V4 | .016 / −.007 [−.017, .000] / 1 | 0.017 ± 0.001 / −0.003 [−0.007, −0.000] / 3 / 0 |
| K3V4 | .022 / −.002 [−.011, .005] / 1 | 0.019 ± 0.002 / −0.002 [−0.005, +0.001] / 3 / 0 |
| K3V3 | .021 / −.002 [−.011, .006] / 1 | 0.022 ± 0.003 / +0.001 [−0.004, +0.008] / 4 / 1 |
| K2V3 | .034 / +.011 [−.010, .042] / 2 | 0.025 ± 0.006 / +0.005 [−0.002, +0.016] / 4 / 1 |
| K3V2 | .101 / +.078 [.026, .144] / 9 | 0.067 ± 0.024 / +0.046 [+0.023, +0.075] / 17 / 14 |
| K2V2 | .069 / +.046 [.014, .083] / 7 | 0.059 ± 0.013 / +0.039 [+0.021, +0.060] / 17 / 13 |
| K2V2 +g32+pp | .029 / +.009 [−.007, .036] / 2 | 0.028 ± 0.005 / +0.009 [+0.000, +0.020] / 6 / 1 |

Consequences for the text:
- "K2V2 and K3V2 still cost 5 to 8 WER points and 7 to 9 runaways": with 3 seeds it is 4 to 5 WER points, 2.9% collapses [1.8, 4.6] and 13-14 runaways in 585 (2.3%). Also, at seed 0 the "7 to 9" are *collapses*; runaways were 5 and 8. Keep the two terms apart.
- The seed-0 ordering K3V2 worse than K2V2 (0.101 vs 0.069) was seed noise: 0.067 ± 0.024 vs 0.059 ± 0.013 across seeds. Do not interpret it.
- g32pp K2V2 with 3 seeds has dWER +0.009 whose CI lower bound is 0.000 and 6/585 collapses against 3/585, so "fp16 level" (Repair paragraph) is no longer safe wording for the 195-sentence set; "within 1 WER point" is.
- K4V4 scores *below* fp16 with a CI excluding zero at 3 seeds (−0.003 [−0.007, −0.000]). Under sampling at T=0.9 this is plausibly noise or a regularising effect; it needs one sentence, otherwise a reviewer will ask.
- The run book notes two fp16 scoring artefacts (sentences 131, 273: Whisper hallucination on a noisy tail and a wrong reference transcript). The paper reports "2/195" fp16 collapses without saying they are scoring artefacts. Say so, or exclude them from the collapse counts for all settings.

**Table tab:accum, Qwen columns (paper, single rotation seed 42).** qwen_ppl_analysis (pm4, rotation seeds 42-44):

| setting | paper PPL / top-1 / KL | 3 rotation seeds |
|---|---|---|
| K4V4 | 10.08 / 0.96 / 0.009 | 10.05 ± 0.02 / 0.961 / 0.0099 (agrees) |
| K3V3 | 10.06 / 0.95 / 0.017 | 9.98 ± 0.06 / 0.950 / 0.0141 (PPL and KL differ; seed 42 was the high end) |
| K4V2 | 9.91 / 0.91 / 0.049 | 9.91 ± 0.05 / 0.914 / 0.0455 (agrees) |
| K2V2 | 9.97 / 0.90 / 0.053 | 9.97 ± 0.04 / 0.906 / 0.0521 (agrees) |
| K2V2, 2-bit prompt (g32pre) | 868 / 0.29 / 3.55 | 946.8 ± 62.3 / 0.253 ± 0.028 / 3.97 ± 0.31 |

Update the table to the 3-rotation-seed means and state in the caption that the rotation is the only randomness in the teacher-forced pass (the run book: "The fp16 rows are bit-identical across the three cells, so the pass is deterministic").

**Repair paragraph (50 sentences, seed 0).** All quoted numbers agree with keyfix_analysis §1, §6, §8: g32 alone 3x less attention divergence at K2V2 (0.2319 to 0.0778) and 100% to 28% collapse at K3V3; pp alone 58% at K3V3; g32pp 0/50, CER 0.003, spk 0.992; pm3 36%; pm4 1/50, CER 0.034, spk 0.954, 3.30 pooled key bits; K3V3+pm4 0/50, CER 0.007, 4.11 bits; g32pp 5.44 pooled, 3.73 at 1000 keys. The claim that k-means prompt levels have lower reconstruction error than 3-bit min-max is not in box_analysis; it is in `docs/keyfix_handoff.md` ("pk3 has the lowest key error of any cell"). Fine, but keep the source.

**Cause paragraph / tab:drift.** Numbers match the key-statistics run recorded in `keyfix_handoff.md` (20 sentences). "Off-centre by about 0.8 standard deviations" corresponds to the recorded offset energy 0.70 (sqrt = 0.84). The attention-mass figure (23% to 73% per layer) is from the same diagnostic.

**Memory accounting.** The +g32+pm4 formula reproduces box_analysis §8 at b=2 (3.09) and b=3 (4.03) for the 1000-key case. At b=4 the formula with P=56 gives 4.98, not 4.9; write 5.0. Pooled figures quoted in the text (3.3, 4.1, 5.4, 3.7) match §8.

### B.3 box_analysis results the paper does not yet contain

| finding | numbers (file) | effect on the paper |
|---|---|---|
| **pm4vg: group scaling on the values too** | 195 sentences, seed 0 (mos_keyfix_analysis): K3V2 WER 0.020, dWER −0.000 [−0.005, +0.005], 1/195 collapsed, spk 0.974; K2V2 WER 0.029, +0.009 [−0.003, +0.024], 2/195, spk 0.973. Same cell at 50 sentences (keyfix_analysis §1): K2V2 CER 0.005, 0% collapse; K3V2 CER 0.004, 0%. | **Contradicts** "Once the keys are repaired, 2-bit values set the limit" (Full-list paragraph), the operating-point sentence ("3 value bits") and the Conclusion. 2-bit value *codes* work once the values are range-scaled like the keys. The cost caveat: value group scaling adds the same +1 bit per element as key group scaling, so pm4vg K3V2 is 3.0 effective value bits, the same as pm4 K3V3 (WER 0.022). The scientific gain is mechanistic (values fail for the same range reason), not a cheaper operating point. Note that box_analysis §8 lists pm4vg value bits as 2.00; by the paper's own accounting it should be 3.00, so the analysis tool does not yet charge value metadata. |
| **pm4nog: prompt codebook without group scaling** | 195 sentences, seed 0: K3V3 124/195 collapsed (63.6% [56.6, 70.0]), WER 0.811, 100 runaways; K2V3 194/195 (99.5%). 50 sentences: K3V3 66%, K2V3 100%. | **Strengthens** "They repair different keys" (Repair paragraph). This is the missing cell of the 2x2 (group scaling x prompt fix); pm4nog K3V3 (64%) is close to pp K3V3 (58%), i.e. a fixed prompt does not remove the need to scale the generated keys. One sentence and a row in the Repair paragraph would close the ablation. |
| **g32pp teacher-forced table** | qwen_ppl_analysis, g32pp (prompt fp16): KL at K4V4 0.0006, K4V2 0.0029, K3V2 0.0034, K2V2 0.0148, against pm4 0.0099 / 0.0455 / 0.0488 / 0.0521. | **Weakens** "once the keys are repaired, the remaining per-step cost follows the value bits. Any setting with 2-bit values has a KL near 0.05". With the prompt exact, 2-bit values cost 0.003 nats; the 0.05 in pm4 is carried by the quantized *prompt* (4-bit min-max keys plus 2-bit prompt values), not by the generated values. In pm4, going from V4 to V2 adds 0.036 nats; in g32pp the same change adds 0.002. The run book already records this ("The 2-bit value error that is harmless on an exact prompt costs twenty times more on a 4-bit prompt. The interaction is not understood yet"). The paper should state the interaction rather than attribute the V2 cost to generated-value drift. |
| **Stop-decision signature** | qwen_ppl_analysis eos_logp column: pm4 V2 rows −1.30 to −1.41 vs fp16 −1.00 and V3/V4 rows −1.03 to −1.07; g32pp V2 rows −0.98. Run book: 13 of 15 runaways speak 67-100% of the words and then loop on the last syllable. | Supports and sharpens "the loss builds up through generation": the measurable per-step effect of 2-bit values is a lower stop probability (0.24 vs 0.37), which under free running becomes an end-of-sentence stutter loop. This is a more specific mechanism than "error accumulation", and it implies a repetition/duration stop rule would catch most runaways. Worth one sentence; also relevant to the "runaway" definition. |
| **Divergence does not predict which sentence collapses** | keyfix_analysis §5 (Mann-Whitney p 0.31-0.91 within cell), §10 (AUC 0.40-0.63, all p > 0.13); run book: teacher-forced KL of collapsed sentences is high for 3 of 21 pairs and unremarkable for the rest. | Limits the mechanistic reading of attention divergence: the cell-level reductions quoted in the Repair paragraph are real (Wilcoxon, 50/50 sentences improved) but do not identify failing sentences. The paper should not imply per-sentence prediction; the authors already parked the VALL-E-X version of this (parked finding 3). |
| **Positional growth of divergence** | keyfix_analysis §7 (K3V3, talker): plain layer 0 attn_js 0.255 at <64 steps to 0.471 at 512-1023; g32 0.020 to 0.007 (falls); pm4 0.006 to 0.0016. | Direct in-situ evidence for the drift story (divergence grows along the sequence only without group scaling). Not in the paper; could replace a sentence of argument with a number. |
| **Per-layer profile** | keyfix_analysis §4: plain peaks at layer 0 (0.66 at K2V2); g32 cuts layer 0 by 11x but layer 5 only 2.4x; with pm4 all layers are below 0.03. | Not needed in the paper (CLAUDE.md warns the earlier layer-5 hotspot was an artefact; this table is talker-only and safe), but if a per-layer figure returns, derive it from here. |
| **Speaker-similarity gap to g32pp** | pm4 spk 0.968-0.977 against g32pp 0.991 at every config, including K4V4. | The remaining 0.014 gap is the quantized prompt itself (run book). Explains why pm4 spk sits below the g32pp row in tab:qwen; one clause. |

### B.4 VALL-E-X side, cross-checked against the results tables outside box_analysis

- Residual window: "K4V2, about 4 WER points, Holm-corrected p=0.014": matches `results/final_39speaker/tables/clone_rw_significance_mos.md` (WER, K4V2 rw0 to rw128: −0.042 [−0.066, −0.019], Holm p=0.0137). The 3-seed grid in `docs/paper_parked_findings.md` gives 0.147 to 0.122 (2.5 points) for the same comparison; the paper should say which estimate (paired, one seed) it quotes.
- tab:ladder and the teacher-forced VALL-E-X column agree with `clone_seed_errorbars_pl0.md` and the parked findings (K2V2 PPL 21.96, top-1 0.83, KL 0.047).
- The 20-sentence listening-set WER figures (0.127 to 0.268, paired +0.14 [0.06, 0.22]) are not in any file I could find under `results/`; `mos_results.md` records only the MOS tests (Mann-Whitney, Wilcoxon, Kruskal-Wallis p values, which match the paper). Keep the script or table that produced them.

---

## Part C. Editor-in-chief review (condensed; verdict MAJOR REVISION)


Scores: originality 4/5; rigor 3/5; evidence 3/5; coherence 3/5; writing 3/5. Markup check by script: no dangling \ref, all 24 \cite keys resolve, 7 open \todo{}s. Strengths: teacher-forced probe replicated on both models; real mechanism chain for Qwen; honest metadata/no-kernel accounting; listening test above Interspeech median.

Critical:
1. Replace every Qwen number with 3-seed / 3-rotation-seed values (tab:qwen all rows incl. +pp; tab:accum K4V4, K3V3, last row; prose "5 to 8 WER points, 7 to 9 runaways" → "+4 to +5 points, 2.9% collapses, 13-14 runaways per 585"); add ± and n_seeds to captions.
2. Correct decoding statement (sampling T=0.9, seeds 0-2; teacher-forced deterministic, rotation seeds 42-44).
3. Memory-accounting contradiction: B(3)=B(4) under the paper's packing means every K3 setting (tab:ladder, tab:mos, tab:qwen) saves nothing over K4, while the Qwen headline uses bits-per-element that assumes tight packing. Implement tight packing (B(3)=26, K3V3 4.9x) or label bits-per-element as idealised. Fix 4.9 → 5.0 at b=4; state whether the 16/d norm (0.125 at d=128) is in or out (formula drops it; §8 excludes it); add the value cost of +pp (4.63 pooled / 2.78 at 1000 keys).
4. Define +pm4 correctly (includes pre-RoPE generated keys; tab:qwen "+g32+pm4" vs tab:accum "+g32+pre+pm4"); justify pre-RoPE from keyfix_analysis §2 (g32 vs g32pre K3V3 14 vs 3 collapses, p=0.013, disjoint sets) or remove it; note g32pp has no pre, so pm4 vs g32pp differs in two factors.
5. Length: ~3,970 words of prose + 5 tables + 2 equations ≈ 5.3-5.7 IEEEtran pages before references vs Interspeech 4+1; cut ~1,200-1,500 words; convert the Repair paragraph (~230 words, ~25 numbers) into a table that also shows the plain-Qwen baseline (currently in no table). Abstract 255 words (check venue limit). Five [t] floats will land far from their text.

Major:
6. Qualify "2-bit values set the limit" / "KL near 0.05" via pm4vg and g32pp; state the prompt×value interaction as open; count pm4vg metadata (3.0 value bits with fp16 scalars, same budget as K2V3+pm4 at 0.025±0.006 — buys little unless scalars stored compactly, e.g. OmniKVQuant MXFP4 ≈0.27 bit/elem); seed 0 only.
7. Add pm4nog (K3V3 63.6%, K2V3 99.5% on 195; per-layer peaks at layer 0 like plain; divergence grows with position like plain) as the direct test of "they repair different keys"; note at K3 group scaling alone (28%) beats prompt fix alone (58-66%), so the prompt is the carrier of the K2 failure that group scaling cannot reach, not "the main carrier".
8. Fix "The failures are runaways… five to six times" (plain K2V2: 22 runaway, 7 early stops, median 2.59x).
9. Qwen listening test missing: add MOS/SMOS or scope Qwen claims to intelligibility + speaker cosine in abstract and conclusion.
10. Close QJL-omission and "first evaluation" TODOs (TurboQuant itself reports the MSE-only variant separately; present as untested design choice at minimum, better one teacher-forced row with QJL).
11. "without the repair no setting below fp16 was usable": plain K4V4 on Qwen was never run; qualify to "at 2 and 3 bits" or run it (50 sentences suffice).
12. "listeners cannot tell it from full precision" (x3): ACR test, CI half-width ±0.16 excludes only >0.3 MOS; the deleted power caveat should return in CI-bounded form.
13. Stored-vector cosines (0.995/0.983/0.940) and k-means relmse (pk3 0.005 vs pm3 0.006; pk2 0.011) appear in no table; tabulate or mark as not tabulated; say "3-bit k-means".

Minor: "a sixth of the range" → variance; "most of the attention" → "up to 73%" (23-73% per layer); "halves K3V3" → "cuts to 58%"; "3.5 to 4 key bits" → "3.1 to 4.0 at 1000 keys"; write the spk-cosine reference and CER>0.5 justification into text, delete answered/empty todos; explain the 27 paired window comparisons (9 settings × 3 contrasts rw0→64, rw0→128, rw64→128) or show the grid (kv_grid_wer.png exists unused); acknowledge the ≤31-token fp16 tail of +g32 (de facto residual window); verify tab:drift Qwen2.5-Omni W1 0.778 (duplicates the prompt-tokens row; looks like a copy slip) and the OmniKVQuant "no generated token read back" sentence (a caption is generated autoregressively); clause on fp16 2/195 collapses being scoring artefacts (131, 273) and on K4V4 scoring below fp16; H = number of KV heads for GQA in 2LHdtb; delete dead commented sections (lines ~507-566); add a limitations sentence (two checkpoints, English, no kernel, fp16 metadata, 50-sentence single-seed repair set); "3-bit setting sounds" → "the 3-bit setting"; missing full stop after "respectively"; "In order to"; the comment "verified against arXiv on 2026-11-05" predates several 2026 entries, re-verify; confirm Interspeech template, abstract length, anonymisation policy (draft carries names/emails); "Qwen3-TTS synthesises … seed 0" superseded; clarify the 50 divergence sentences are the first 50 of the 1,127 list, not a subset of the 195; Intro ¶2 duplicates the Related-work Gap paragraph (~70 words); "apply only to keys; values stored as before" false for +pp (prefill values fp16) which likely explains g32pp's spk 0.991 vs pm4 0.969-0.977; Background "speaker prompt quantized like any other token" true only on VALL-E-X; "At serving batch sizes this cache dominates" uncited.

Suggestions: use eos_logp as the runaway signature (pm4 V2 rows -1.26 to -1.41 vs fp16 -1.00; V3/V4 within 0.07; g32pp V2 -0.98); replace 4 rows of tab:drift with one row of keyfix_analysis §7 (divergence vs decode position: plain grows 0.26→0.47, g32 falls 0.020→0.007, pm4nog grows 0.16→0.37); matched-budget line: pm4 K2V2 at 3.1-3.3 key bits vs plain K3 keys (100% collapse) answers "you just added bits"; dose-response from teacher-forced g32pre: 2-bit prompt KL 3.97, 3-bit 0.111, 4-bit 0.007 (vs pm4 K4V4 0.0099).

---

## Part D. Devil's advocate, checkpoint 3 (condensed; verdict REVISE)


Critical:
1. C7 "Once the keys are repaired, 2-bit values set the limit / usable settings K2V3, K3V3 with 3 value bits / fits value drift on generated tokens": contradicted by pm4vg (K3V2 0.020, dWER -0.000 [-0.005,+0.005], 1/195; K2V2 0.029, +0.009 [-0.003,+0.024], 2/195) and by the g32pp teacher-forced control (K4V2 KL 0.0029, K2V2 0.0148 vs pm4 0.0455/0.0521): the 0.035-nat gap sits on the 2-bit PROMPT values (which tab:drift calls near-Gaussian, 84.9%), not on generated-value drift. "KL near 0.05 matches free-running cost of K2V2/K3V2" is a one-cell coincidence (K4V2 also 0.049 with no free-running row). Fix: add pm4vg rows; rewrite abstract, Full-list, Per-step damage, Conclusion; report eos_logp drop (fp16 -1.00; pm4 V2 rows -1.26 to -1.41; g32pp K2V2 -0.995) as the stop-failure mechanism.
2. "We decode greedily with seed 0 in bfloat16" is false: audio sampled at T=0.9 (seeds give 7/3/7 collapses, impossible under greedy). Fix: state sampling, T=0.9, seeds 0-2.

High:
- Table 4 seed 0 while 3 sampling seeds exist; Table 2 Qwen one rotation seed while 3 exist. K3V2 > K2V2 and "7 to 9 runaways" are seed artefacts (3-seed 17/585 each; 0.067±0.024 vs 0.059±0.013).
- Causal claim not isolated: no VALL-E-X row in tab:drift (if VALL-E-X keys also retain ~17% and tolerate 2 bits, the statistic is not the cause); pre-RoPE LOWERS retained variance (9.1%) yet g32pre beats g32 at K3V3 (McNemar p=0.013, 3 vs 14 discordant); attn_js does not predict collapse (KA §5 p 0.31-0.91, §10 AUC 0.40-0.63). Falsification test: run g32 on VALL-E-X (`--key-group 32`); add synthetic matched-cosine/unmatched-range noise injection; report logit scale per model. "Pooled over a whole utterance the keys do match the Gaussian" has no number in the paper. Soften "we measure why" to "we identify a sufficient repair".
- Prompt codebook never compared with plain 4-bit g32 prompt keys: QP g32pre K4V4 KL 0.0071/top-1 0.966 vs pm4 K4V4 0.0099/0.961. At matched 4 bits the single-window codebook is not better than per-32 group scaling; pm4's real content is "prompt keys need ≥4 bits" (mixed precision). "Range not shape" is confounded: pk2/pk3 vs pm4 differ in bits; fair same-bit comparison is pk3 100% vs pm3 36% (both mostly fail); no pk4 cell. The authors' own KE reading (k-means shrinks coordinate extremes that logits depend on) is an outlier story, more defensible.
- Method labels: "+g32+pm4" (tab:qwen) vs "+g32+pre+pm4" (tab:accum); all pm cells are pre-RoPE; pre-RoPE storage requires re-applying RoPE on read (deployment cost unmentioned); g32pre audio results never reported while text says "RoPE is not the cause".
- Listening test: ACR MOS cannot support "listeners cannot tell it from full precision" (discrimination claim; equivalence from non-significance). Power ~80% for 0.3 MOS at 186 ratings; two V2 systems are the two lowest (2.53, 2.56 vs 2.69). Floor effect: fp16 MOS 2.69, WER 0.104 vs F5-TTS 0.024. Use paired-CI bound wording; TOST or state detectable effect; Qwen MOS still todo.
- C10 "first evaluation" unverified; OmniKVQuant "no generated token read back" internally inconsistent for captions (generated autoregressively) — verify.

Medium:
- "The failures are runaways ... five to six times" false for K2V2 plain (22 runaway, 7 stopped, median ratio 2.59; K2V4 21/12, 2.44). True for K3V3 plain (50, 6.14).
- Accumulation (C3) = affirming the consequent: mean KL 0.047 compatible with rare catastrophic steps; teacher forcing on ground-truth tokens is off-distribution (clean test: self-teacher-force on fp16's own sampled tokens, quantized reads without write-back); sampling at T=1.0 with 83% top-1 agreement; for Qwen the anatomy (13/15 runaways speak 67-100% correctly then loop; eos_logp drop ~0.3-0.4 nats under teacher forcing) is a single-step stop failure, not gradual build-up. PF Finding 1 (attn_js grows 1.3x first-to-last decile, monotone at 2-bit keys) is the direct evidence and is not in the paper; report per-step KL tail.
- "a sixth of the range" conflates variance with range (sqrt(0.166)=0.41).
- Memory: "3.8x" unqualified in abstract (stored format only); B(3)=B(4) makes K3V3 a non-operating point on VALL-E-X yet it is in Table 1 and the MOS test; "3 to 4 key bits" vs 3.30/4.11 pooled, 3.09/4.03 at 1000 keys, +0.125 norm at d=128 → "3.1 to 4.1"; K3V3+g32+pm4 at ~4.1 key bits costs the same as plain 4-bit TurboQuant; pp value cost (4.63 pooled/2.78) omitted; g32 keeps the unfilled group in fp16 so "@0" carries an implicit 0-31-token window on Qwen (untested there).
- K4V4 significantly below fp16 at 3 seeds (-0.003 [-0.007,-0.000]); fp16 "collapses" 131, 273 are scoring artefacts (report as floor).
- Speaker cosine is output-vs-fp16 consistency, presented as identity; cite SMOS for identity.
- No non-rotation baseline (per-group int4 / KIVI) — since the working fix IS per-group min-max, a reviewer will ask whether rotation contributes anything on Qwen3-TTS; no Qwen residual-window result; g32 alone is a partial re-implementation of OmniKVQuant (MXFP4 scalars etc.), phrase as "group scaling alone".

Low: 50- and 20-sentence subsets' speaker coverage unstated; g32 vs g32pre collapse sets disjoint, 28%→6% single-seed; Table 2 Qwen single-seed values (K3V3 KL 0.017 vs 0.0141±0.0017; 868 vs 946.8±62); open \todo{}s.

Fallacies named: affirming the consequent (C3); argument from ignorance / equivalence from non-significance (C1); confounded comparison (C6); misattribution (C7); stale conclusion (C7); equivocation variance/range; hasty generalisation (n=2 models, ~8 design differences); internal inconsistencies; unreported awkward results (none hidden maliciously, all in the authors' own files); cosine-as-identity.

Strongest objection: the Qwen diagnosis and operating point are contradicted by the authors' own follow-ups; the cause section reduces to "fixed-codebook TurboQuant fails on Qwen3-TTS; KIVI-style per-group min-max on keys AND values fixes it with the prompt at 4 bits", which needs neither rotation nor a new codebook, and neither alternative is tested.
So-what: practitioner learns (i) 4-bit safe / 2-bit ~2x WER on MHA 75 Hz; (ii) on GQA 12.5 Hz, fixed codebook collapses, need per-group range scaling on keys and values + ≥4-bit prompt keys; (iii) limiting failure is a missed stop, so a repetition/duration guard recovers most of it. (ii)-(iii) are the publishable content and are currently stated incorrectly or not at all. Stress test: g32 improves per-vector storage fidelity (relmse 0.116→0.030 at 2 bits), so "not how well it is stored" is overstated; it is "not per-vector cosine".

---

## Part E. Ethics and integrity review (condensed; verdict CONDITIONAL)


| Area | Verdict | Reason |
|---|---|---|
| AI disclosure | CONDITIONAL (BLOCKED if extensive AI drafting is confirmed and left undisclosed) | No disclosure section; comments ("Initial draft of Related Work + Method for Vildan's INTERSPEECH paper", "verified against arXiv on 2026-11-05") show AI-assisted drafting. Interspeech 2026 template (secondhand; confirm at interspeech2026.org): AI may edit/polish, not produce a significant part; disclosure subsection "Generative AI Use Disclosure" between Acknowledgments and References. Draft uses IEEEtran, not the Interspeech kit. |
| Attribution: OmniKVQuant group scaling | CLEARED | Credited in intro, Method 3.3, Qwen section, Table 5. Minor: OmniKVQuant stores group scalars in MXFP4 per the lab notes, this paper in fp16; say so when quoting +1 bit/elem. |
| Attribution: TurboQuant code | CONDITIONAL | Paper cites tonbistudio/turboquant-pytorch; README says "Based on 0xSero/turboquant"; compressors_v3.py credits 0xSero. Cite all actual sources, check licences, check bib author field. "its open-source version" may overstate officialness. |
| Attribution: F5-TTS list, LibriSpeech-PC | CLEARED, minor | Add original LibriSpeech (Panayotov 2015) citation and licence (CC BY 4.0); check 1,127 pairs / 39 speakers and the F5-TTS WER 0.024 scoring setup. |
| Borrowed text | CLEARED (not checked by similarity tool) | |
| Source representation | CONDITIONAL | Verify: (1) OmniKVQuant benchmarks "decode one token or a short caption; no generated token read back" — not confirmable from abstract; (2) 30.4% / W1 0.778 Qwen2.5-Omni row; (3) OCTOPUS wording implies audio-specific model, abstract says general method across text/video/audio; (4) "first evaluation" claim; (5) VALL-E R description not checked. QJL-omission justification uncited. |
| Human subjects / listening test | CONDITIONAL (reporting gap, not a determination) | Paper omits platform (survey.qsf shows Prolific completion text; Qualtrics), consent (planned in mos_test_plan.md), compensation, ethics approval/exemption (Univ. of Edinburgh), data handling, the attention-check rule (mos_study_plan.md: "natural high, K2V2 low; drop listeners failing both" — post-hoc and tied to a system under test), demographics/headphone screening, clips per listener. Institutional determination required. |
| Voice-cloning dual-use | Advisory, Low–Moderate | No operational recipe; recommend a short Responsible-Use note. |
| Data / licensing | CONDITIONAL minor | State VALL-E-X community checkpoint licence/training data, Qwen3-TTS Apache 2.0 + model ID, Whisper/WavLM checkpoints. |
| Reproducibility | CONDITIONAL minor | Qwen seed 0 only in paper while 3-seed data exist; fp16 baseline varies 0.019–0.023 across runs (pair within run); rotation seed for Table II unstated; 50-sentence provenance of repair claims should be visible per claim; README still carries the old "layer-5 hotspot" and "54–100% collapse" language. Code release not stated. |
| Negative results | CONDITIONAL | pm4vg contradicts "2-bit values set the limit"; pm4nog ablation omitted; "K2V3 matches" rests on CI upper bound +0.042; "speaker cosine 0.992, the fp16 level" loose (fp16 vs itself = 1.0); spk cosine is consistency with fp16 output, not identity (use SMOS for identity); "smaller than 0.3 points" is at the CI edge; open \todo{} inside the 2-bit conclusion; Qwen listening test not run. |

Draft text supplied by the agent: Generative AI Use Disclosure; Listening test paragraph (platform, N, pass/exclude rule, consent, pay, ethics body, anonymisation, release); Responsible use note; Data and licences line.

Priority fixes: (1) AI disclosure + strip author-facing comments; (2) reconcile TurboQuant repo credit, verify VALL-E-X repo author field ("Songting" vs owner Plachtaa); (3) listening-test reporting; (4) report pm4vg, revise value-limit claim; (5) verify OmniKVQuant/OCTOPUS/F5-TTS/"first" claims; (6) 3-seed Qwen results, soften "matches fp16"; (7) LibriSpeech citation, licences, code-release statement.

---

## Part F. Consolidated revision list (merged across reviewers, deduplicated)

Where reviewers disagreed, the resolution is stated. Critical items block submission in the sense that a referee with the box_analysis files would reject on them.

### Critical

| # | Item | Fix |
|---|---|---|
| F1 | "Once the keys are repaired, 2-bit values set the limit … which fits the value drift on generated tokens"; "usable settings … 3 value bits"; "Any setting with 2-bit values has a KL near 0.05"; Conclusion "3 value bits" | Report pm4vg (K3V2 0.020, −0.000 [−0.005, +0.005], 1/195; K2V2 0.029, +0.009 [−0.003, +0.024], 2/195; seed 0). Rewrite: values fail for the same within-window range reason and the same fix repairs them. Attribute the per-step 0.05 nats to the 2-bit prompt values via the g32pp control (K4V2 0.003, K2V2 0.015) and state the prompt × value interaction as open. Count the value metadata (+1 bit with fp16 scalars; pm4vg K3V2 = 3.0 effective value bits = pm4 K3V3's budget) and fix `analyze_keyfix.py` §8, which lists pm4vg value bits as 2.00. Use eos_logp (pm4 V2 rows −1.26 to −1.41 vs fp16 −1.00; g32pp V2 −0.98) as the stop-failure signature. |
| F2 | "We decode greedily with seed 0 in bfloat16" | Audio: sampling, temperature 0.9, seeds 0-2 (`_sampling_s<seed>_t0.9`). Teacher-forced pass and key statistics: deterministic; rotation seeds 42-44. The seed variance (7/3/7 collapses) is then explained. |
| F3 | All Qwen numbers are seed 0 (Table IV) or rotation seed 42 (Table II) where three seeds exist | Replace with 3-seed means ± seed std and paired CIs over (sentence, seed) (Part B.2 tables). Drop the K3V2 > K2V2 reading; "5 to 8 WER points and 7 to 9 runaways" becomes "+4 to +5 points, 2.9% [1.8, 4.6] collapses, 13-14 runaways in 585". Hedge "fp16 level" for g32pp K2V2 (CI lower bound 0.000). |
| F4 | Memory accounting contradicts itself: B(3)=B(4) (Section 3.4) vs bits-per-element that assumes tight packing (Qwen headline, Table IV caption) | Either implement tight 3-bit packing (B(3)=26, K3V3 4.9×) or label all bits-per-element figures as idealised storage cost and say the implementation rounds 3 to 4 bits. Also: 4.9 → 5.0 at b=4; state whether the 16/d norm (0.125 at d=128) is in or out (formula omits it, §8 excludes it); add the +pp value cost (4.63 pooled / 2.78 at 1000 keys); write "3.1 to 4.0 key bits at 1000 keys" instead of "3 to 4" / "3.5 to 4". |
| F5 | +pm4 silently includes pre-RoPE generated keys; "+g32+pm4" vs "+g32+pre+pm4"; "values are stored as before" is false for +pp (prefill values fp16) | Define pm4 once as g32 + pre-RoPE + 4-bit min-max prompt keys; justify pre-RoPE from keyfix_analysis §2 (g32 vs g32pre at K3V3: 14 vs 3 discordant collapses, McNemar p=0.013, single seed, disjoint sets) or re-run pm4 without it; note that pre-RoPE storage re-applies RoPE on read; say +pp keeps prompt values exact too, which plausibly explains its spk 0.991 vs 0.969-0.977. |
| F6 | Length: about 3,970 words of prose plus five tables ≈ 5.3-5.7 IEEEtran pages before references, against 4 + 1; abstract 255 words | Cut 1,200-1,500 words. Candidates: Background subsection to two sentences, the duplicated "three ways" paragraph (Intro ¶2 = Related-work Gap), the window paragraph, dead commented sections, four rows of Table III, and the Repair paragraph (≈230 words, ≈25 numbers) turned into a six-row table that also shows the plain-Qwen baseline, which currently appears in no table. Re-estimate in the Interspeech template. |
| F7 | Venue/integrity: no Generative-AI-use disclosure although comments show AI-assisted drafting ("Initial draft of Related Work + Method"); author names and e-mails in the draft; public `pancarnas/TTS-TurboQuant` repository with the paper's numbers | Add the disclosure subsection the Interspeech 2026 template asks for (confirm wording on the venue site); strip author-facing comments; check the anonymisation policy and, if double-blind, make the repository private or remove the numbers until decision. |

### Major

| # | Item | Fix |
|---|---|---|
| F8 | pm4nog ablation absent | One row or clause: prompt codebook without group scaling collapses 63.6% [56.6, 70.0] at K3V3 and 99.5% at K2V3 (195 sentences), with plain-like layer-0 peak and position growth. It closes the 2×2 and proves "they repair different keys". Note that at K3 group scaling alone (28%) beats the prompt fix alone (58-66%). |
| F9 | "The failures are runaways … five to six times the fp16 length" | True for plain K3V3 (50/50, median 6.14×). Plain K2V2: 22 runaway, 7 stopped early, median 2.59×; K2V4: 21/12, 2.44×. Qualify. |
| F10 | Cause not isolated: no VALL-E-X row in Table III; pre-RoPE *lowers* retained variance (9.1%) yet improves audio; attention divergence does not predict which sentence collapses (keyfix_analysis §5, §10); "pooled over a whole utterance the keys do match the Gaussian" has no number | Add the VALL-E-X window statistic (if its keys retain ~97% the argument is strong; if ~17% it is not the cause). Run g32 on VALL-E-X as a falsification test. Soften "We measure why" to "we identify a sufficient repair" unless the VALL-E-X row supports it. Say divergence reductions are cell-level, not per-sentence predictors. |
| F11 | Prompt codebook never compared with plain 4-bit group-scaled prompt keys; "range coverage, not level shape" confounded by bit width (no pk4) | Teacher-forced g32pre K4V4 KL 0.0071 vs pm4 K4V4 0.0099: at matched 4 bits the single-window codebook is not better than per-32 group scaling. Reframe pm4 as "the prompt keys need 4 bits" (mixed precision); state "at 3 bits min-max (36%) beats k-means (100%); k-means at 4 bits untested"; quote the relmse numbers (pk3 0.005 vs pm3 0.006, handoff) and say "3-bit k-means". Give the teacher-forced dose-response: 2-bit group-scaled prompt KL 3.97, 3-bit 0.111, 4-bit 0.007. |
| F12 | Listening test: "listeners cannot tell it from full precision" (×3) from an ACR test; CI half-width ±0.16 excludes only differences above ~0.3 MOS; fp16 scores 2.69 (floor effect); the deleted power caveat is gone; Qwen MOS/SMOS still a TODO | Use CI-bounded wording everywhere ("rated no differently; any loss is below 0.3 MOS"); state the detectable effect; note the weak baseline; cite SMOS, not the fp16-cosine, for speaker identity; either add Qwen MOS/SMOS or scope every Qwen claim to intelligibility and consistency with fp16. |
| F13 | "Error accumulation" rests on "small per step, large per utterance" (affirming the consequent); for Qwen the authors' own anatomy is a stop-decision failure after a correct sentence (13 of 15 runaways) | Add parked Finding 1 (attention divergence grows 1.3× from first to last decile, monotone at 2-bit keys) and the keyfix_analysis §7 position row (plain grows 0.26 → 0.47, g32 falls 0.020 → 0.007, pm4nog grows again). For Qwen replace "so here too the loss builds up" with the stop-decision mechanism and eos_logp. Report the per-step KL tail if available. |
| F14 | QJL-omission TODO | Replace with the cited sentence in Part A.3 (OCTOPUS §4.4 / Table 3; D'Alberto 2605.08114; Ben-Basat 2604.18555; OmniKVQuant MSE-only) and add the two bib entries; or run one teacher-forced row with QJL. |
| F15 | OmniKVQuant sentence "no generated token is read back from the quantized cache" | Partly wrong (captioning quantizes generated keys after 128 tokens). Use the wording in Part A.4. Also say its default metadata is MXFP4 (≈0.27 bit) and that it does not group-scale values; add "3B, WorldSense" to the Table III row. |
| F16 | "First evaluation" TODO | Supported narrowly; use the wording in Part A.2; add 2609.31224 and 2610.34991 to the Gap paragraph as speech-output cache *compression*. |
| F17 | "without the repair no setting below fp16 was usable"; "breaks every sentence" | Plain K4V4 on Qwen was never run. Qualify to "at 2 and 3 bits" or run plain K4V4 on 50 sentences. |
| F18 | No non-rotation baseline; g32 "the OmniKVQuant fix" is a partial re-implementation | Since the working fix is per-group min-max, a reviewer will ask what the rotation adds on Qwen3-TTS. Add per-group int4/int3 without rotation (KIVI-style) at K4V4/K3V3, or at least phrase "group scaling alone" and state what was and was not reproduced (fp16 vs MXFP4 metadata, no value rotation). |
| F19 | Listening-test reporting and licences | Platform (survey shows Prolific/Qualtrics), consent, pay, ethics approval or exemption, exclusion rule (the planned rule "natural high, K2V2 low" is tied to a system under test), clips per listener; LibriSpeech (Panayotov 2015, CC BY 4.0), community VALL-E-X checkpoint licence and training data, Qwen3-TTS Apache 2.0 and model ID; a short responsible-use note; a code-release statement. |
| F20 | Related work | Add RotateKV (sink-aware quantization, pre-RoPE rotation), QuaRot/SpinQuant, PolarQuant, OSCAR; one sentence on speech-input cache compression (MTLA, AudioKV, VoxZip, WnW, SpeechKV); VAR-Q and R²-Omni as concurrent non-text AR cache quantization. |

### Minor

- "a sixth of the range" → "a sixth of the variance" (√0.166 ≈ 0.41 of the spread), Intro and Conclusion; "most of the attention" → "23% to 73% per layer"; "halves K3V3" → "cuts it to 58%".
- Table II caption: name the last row's cell (g32pre: 2-bit group-scaled prompt keys, prompt values 2-bit) and add ± over rotation seeds; Qwen PPL differences at this scale are within the rotation-seed spread (K3V3 9.98 ± 0.06), so lean on KL/top-1/dNLL.
- fp16's 2/195 "collapses" are scoring artefacts (sentences 131, 273, run book); say so or exclude them for all settings. K4V4 scoring below fp16 at 3 seeds (−0.003 [−0.007, −0.000]) needs half a sentence.
- Write the answered TODOs into the text (speaker cosine is to the fp16 rendering; CER > 0.5 justification); delete the empty `\todo{}`; close the 3-bit packing TODO (F4).
- +g32 keeps the unfilled group (up to 31 tokens) in fp16, so "@0" is not strictly r = 0 for any repaired Qwen cell; one clause.
- "27 paired comparisons" = 9 settings × 3 window contrasts (rw0→64, rw0→128, rw64→128); say so, or show the K×V grid (`kv_grid_wer.png` exists unused). The window gain quoted ("about 4 WER points, Holm p = 0.014") is the single-seed paired estimate in `clone_rw_significance_mos.md` (−0.042 [−0.066, −0.019]); the 3-seed mean difference in the parked findings is 2.5 points; say which.
- Stored-vector cosines (0.995 / 0.983 / 0.940) and the 20-sentence listening-set WER (0.127 → 0.268) appear in no table; mark "not tabulated" or keep the producing script.
- GQA: H in 2LHdtb is the number of KV heads. Qwen3-TTS has 28 layers; state KV-head count and the resulting cache size per second of audio.
- Clarify that the 50 divergence sentences are the first 50 of the 1,127-item list, not a subset of the 195, and give speaker counts for the 50 and 20.
- Grammar and hygiene: "the 3-bit setting sounds"; missing full stop after "respectively"; "In order to"; "Something to note here is"; dead commented sections; labels never referenced; tonbistudio year 2026 and "third-party reimplementation"; WAND now Interspeech 2026; KIVI pages; LibriSpeech citation.
- Add a limitations sentence: two checkpoints, English only, no fused kernel so peak memory unchanged, fp16 metadata, 50-sentence single-seed repair cells, Qwen listening test pending.

### Reviewer disagreements, resolved

- Table III Qwen2.5-Omni W1 0.778: the editor suspected a copy slip because it equals the prompt-tokens row; the literature agent confirmed OmniKVQuant §2.2 reports exactly 0.778. Correct as written; add "3B, WorldSense".
- "Speaker's voice remains high": the devil's advocate and ethics reviewer both note the cosine is consistency with the fp16 output, not identity; the editor accepts the claim via SMOS. Resolution: cite SMOS for identity, call the cosine "deviation from fp16".
- Residual-window gain "about 4 WER points": matches the paired significance table (single seed); the parked 3-seed grid gives 2.5 points. Not an error, but state the estimator.

## Part G. Suggested replacement text (drafts, for the authors to edit)

Abstract, last sentences: "… Scaling the keys and values per group of 32 tokens and storing the prompt keys at 4 bits brings Qwen3-TTS back to full-precision intelligibility at about 3 to 4 key bits and 2 to 3 value bits including metadata. The safe compression level therefore depends on the model reading the cache, not only on the per-vector fidelity with which it is stored."

Full list paragraph, replacement for the value-limit sentences: "With 2-bit values and the prompt at 4 bits, K2V2 and K3V2 still cost 4 to 5 WER points (paired, 3 seeds) and run away in 2.3% of clips. The teacher-forced probe locates this cost: with the prompt exact (+pp) 2-bit values cost 0.003 nats per step, with the 4-bit prompt 0.046, so the damage is an interaction between the quantized prompt values and the 2-bit generated values rather than value drift alone. Scaling the values per group of 32 tokens like the keys (+vg) removes it: K3V2 matches fp16 (WER 0.020, paired difference −0.000 [−0.005, +0.005]) and K2V2 is within one point (0.029, +0.009 [−0.003, +0.024]), at one more bit of metadata per value element."

Setup: "Qwen3-TTS synthesises the same 195 sentences by sampling at temperature 0.9 with seeds 0 to 2 in bfloat16; the teacher-forced pass is deterministic and is repeated over three rotation seeds."

## Part H. Limitations of this review

The reviewers read the paper and the result files; no audio was listened to and no code was executed. The key-statistics numbers (Table III) were checked only against the lab notebook, not recomputed. The novelty search covered arXiv, the open web and two related-work sections; Semantic Scholar keyword search was rate-limited and Google Scholar was unavailable. R²-Omni and HyperQuant were read at abstract level. Interspeech 2026 policy text was taken from the template, not the official page.
