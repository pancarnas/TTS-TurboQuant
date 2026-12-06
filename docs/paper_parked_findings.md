# Parked findings & draft text for the Interspeech paper

Material verified but NOT yet in `paper/TTS_Turboquant_Paper/paper.tex`.
Grab from here if/when we revive the accumulation subsection or need extra
signals for reviewers. Source analysis: `analyze_divergence.ipynb` (repo
root), run on the full six pl0 shards
(`results/eddie_raw/grid_clone_mos_div_shard{0..5}.csv`, 1,824,144 rows,
195 sentences, seed 0 only — the divergence recorder has no seed column).

## Finding 1 (strong): divergence grows inside the utterance

Mean attention JS divergence rises from the first tenth of a sentence to
the last at EVERY bit-width, by a consistent ~1.3x:

| config | decile 0 | decile 9 | growth | monotone steps |
|---|---|---|---|---|
| K4V4@0 | 0.0019 | 0.0025 | 1.33x | 89% |
| K4V2@0 | 0.0018 | 0.0024 | 1.34x | 89% |
| K2V4@0 | 0.0191 | 0.0245 | 1.28x | 100% |
| K2V2@0 | 0.0186 | 0.0242 | 1.30x | 100% |

- At 2-bit keys the rise is monotone at every decile step (a staircase,
  not a trend through noise).
- Growth factor ~1.3x is the same at every bit-width: compression sets the
  starting error LEVEL, the loop's amplification RATE is a property of the
  model. (Nice complementary point to the teacher-forced vs free-running
  gap, which is indirect evidence; this is direct, in-situ.)
- Figure exists: `results/figures/div_growth_vs_position.png` (notebook
  analysis 1).

## Finding 2 (supporting): growth concentrates in deep layers

Per-layer growth factors at K2V2@0 (decile 9 / decile 0):
layers 0-6 ≈ 1.2-1.36x, layer 7 = 1.50x, layer 9 = 1.51x, layer 11 =
1.46x. The compounding is strongest at the top of the stack, where the
next-token distribution is formed. Error LEVEL peaks mid-stack (layers 2,
4) but GROWTH peaks deep — the two are decoupled.
Figures: `results/figures/layer_position_surface.png`,
`layer_growth_by_config.png`, `layer_position_allcfg_{level,growth}.png`,
`layer_position_allcfg_3d.png`.

## Finding 3 (rejected — do NOT put in the paper): early-warning detector

Early-window (first 25% of positions) mean attn_js vs final CER:
Spearman 0.120 (p=2.9e-18), and collapsed-vs-intact AUC = 0.570
(53 collapsed clips, Mann-Whitney p=0.039). Statistically nonzero,
practically useless as a detector. A reviewer would shred it.

## Unverified (check before using): entropy drift

Mean attn_dentropy at 2-bit keys = +0.097 (positive → attention flattens
under key noise), BUT the recorder's sign convention
(H(quant) − H(fp16) vs absolute) was never confirmed against the recorder
code in `models/VALL-E-X/benchmarks/`. Verify before citing.

## Draft LaTeX (B2 register, matches paper style)

Revived accumulation subsection — first paragraph is the currently
commented-out text (trimmed), second paragraph is the new material:

```latex
\subsection{Small errors per step, large errors per utterance}
\label{ssec:accumulation}

Teacher forcing lets us switch the feedback loop off. We feed the model
the correct token at every step, so its own errors cannot reach the next
prediction. Measured this way, 2-bit compression looks almost free
(Table~\ref{tab:accum}): the perplexity moves from 21.45 to only 21.96,
the model picks the same top token as the fp16 run in 83\% of steps, and
the KL divergence stays below 0.05. But when the model runs freely and
consumes its own output, the WER of the same setting doubles, from 0.104
to 0.209. A change of about two percent per step becomes a change of one
hundred percent per utterance, and the same gap appears at every setting.

The internal measurements show this accumulation directly. The mean JS
divergence of the attention maps grows as the utterance unfolds: from the
first tenth of a sentence to the last, it rises by about 1.3$\times$, and
at 2-bit keys the rise is monotone at every step of the way. The growth
factor is nearly the same at every bit-width, so compression sets the
starting error level, but the speed at which the loop amplifies it is a
property of the model. The growth is also strongest in the deepest layers
(about 1.5$\times$ in layers 7--11, against 1.2$\times$ in the early
ones), so the error compounds exactly where the next token is chosen.
```

One-sentence addition to Experimental setup (end of Metrics paragraph),
required if the above goes in:

```latex
The internal divergence is recorded every 16 generation steps at seed 0,
and positions are normalised to each sentence's length before averaging.
```

Cost if added: ~quarter page (text only; table already exists as
`tab:accum`, currently floating unreferenced). First cut if space bites:
the deep-layer sentence.

## Finding 4 (verified 2026-11-09): the residual window rescues the VALUE axis, not the key axis

Source: `results/final_39speaker/tables/grid_pl0_mos_scores.csv` (195
sentences x 3 seeds, pl0; 3-panel figure already exists as
`results/final_39speaker/figures/clone_kv_pl_wer.png`). Mean WER of the
mirror configs across window sizes:

| config | r=0 | r=64 | r=128 |
|---|---|---|---|
| K4V2 (value axis) | 0.147 | 0.131 | 0.122 |
| K2V4 (key axis)   | 0.143 | 0.150 | 0.157 |
| K2V2 (corner)     | 0.209 | 0.201 | 0.192 |

- At r=0 key/value output damage is SYMMETRIC (this is now in the paper,
  Sec. "Keys and values fail in different ways" + `kv_grid_wer.png`).
- As the window grows, the value axis heals (K4V2 0.147 -> 0.122, the one
  Holm-significant window effect) while the key axis drifts slightly WORSE
  (K2V4 0.143 -> 0.157). Under a windowed deployment, keys re-emerge as
  the dominant axis.
- Mechanism reading: attention concentrates on recent tokens, so keeping
  recent VALUES exact removes most of the corrupted-read error; key errors
  redirect attention toward the whole past, which a recent-token window
  cannot protect.

Optional one-sentence add to the paper (append to the window sentence at
the end of the ladder subsection):

```latex
The window's one reliable gain sits on the value axis (K4V2), consistent
with attention concentrating on recent tokens: recent values can be
protected, but key errors redirect attention toward the whole past.
```

Related correction made in the paper (2026-11-09): the abstract claim "Key
bits dominate value bits throughout" was NOT supported at the output level
at r=0 and was rewritten to the two-channels wording. The commented-out
"Keys matter more than values" subsection in paper.tex contains the same
contradicted claim ("WER follows the key bits much more") — do not revive
it as-is. The thesis also carries the overstated claim (frontier: "damage
tracks the key axis far more than the value axis"; conclusion: "low bits
of the keys defined the practical limit") — revisit if the thesis is still
editable.

## Finding 5 (REMOVED from paper 2026-11-09, parked for future review): K/V symmetry at the output, asymmetry inside

Was briefly in the paper as Results subsection "Keys and values fail in
different ways" + figure `kv_grid_wer.png` (file still sits in
`paper/TTS_Turboquant_Paper/`), then pulled. The abstract's two-channels
sentence was removed along with it, so the paper currently makes NO
key-vs-value claim anywhere — consistent, nothing dangling.

Verified numbers (39-spk campaign, r=0, 195 sentences x 3 seeds):
- Output WER is roughly SYMMETRIC in keys vs values: K2V4 0.143 vs K4V2
  0.147 (CER and collapse grids symmetric too); corner K2V2 0.209.
- Inside the decoder it is NOT: attention-map JS is ~10.6x key-driven
  (K2V4 0.0215 vs K4V2 0.0020), while the attention OUTPUT cosine is more
  value-driven (K4V2 0.9701 vs K2V4 0.9825). Two different damage
  channels, similar WER price on this MHA model.
- Full WER grid at r=0 (rows K4/3/2, cols V4/3/2):
  [[0.114 0.119 0.147] [0.107 0.118 0.157] [0.143 0.148 0.209]]

Removed subsection LaTeX (ready to re-paste):

```latex
\subsection{Keys and values fail in different ways}
\label{ssec:kv}

Figure~\ref{fig:kvgrid} shows the WER over the full grid of key and value
precision. Two patterns stand out. First, at the output the damage is
roughly symmetric: lowering only the keys to 2 bits (K2V4, WER 0.143)
costs about the same as lowering only the values (K4V2, 0.147), and the
real price appears when both drop together (K2V2, 0.209). Second, inside
the decoder the two are not symmetric at all. Lowering the key bits moves
the attention map about 10 times more than lowering the value bits by the
same amount (mean JS divergence 0.0215 for K2V4 against 0.0020 for K4V2),
while lowering the value bits hurts the attention output more (output
cosine 0.970 against 0.983). Keys change \emph{where} the model looks;
values change \emph{what} it reads there. These are two different ways to
damage the computation, and on this architecture both end up with a
similar price in WER.

\begin{figure}[t]
  \centering
  \includegraphics[width=0.75\linewidth]{figures/kv_grid_wer.png}
  \caption{Mean WER over the key/value bit grid at $r=0$, 195 sentences
  $\times$ 3 seeds (fp16 baseline 0.104). The damage is roughly symmetric
  in keys and values at the output, and largest when both drop to 2 bits.}
  \label{fig:kvgrid}
\end{figure}
```

Removed abstract clause (if the subsection comes back, restore this too):
"Key and value errors damage the model through different channels, keys by
moving where attention looks and values by corrupting what it reads, and"
(prepended to the teacher-forced sentence).

Reminder: see Finding 4 — the symmetry holds only at r=0; with a residual
window the value axis heals and keys re-emerge as dominant.
