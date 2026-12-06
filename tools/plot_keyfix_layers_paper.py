"""Paper figure: talker-only per-layer attention JS divergence on Qwen3-TTS,
plain quantizer against the prompt-codebook settings, from the section-4
tables of results/box_analysis/keyfix_analysis.md (50 sentences, seed 0).

    .venv/bin/python tools/plot_keyfix_layers_paper.py \
        --analysis results/box_analysis/keyfix_analysis.md \
        --out paper/TTS_Turboquant_Paper/figures/keyfix_layers
"""
import argparse
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# baselines in black and grey, the prompt-codebook settings as one red ramp
STYLE = {
    "plain":  ("plain",        "#111111", "-"),
    "g32":    ("+g32",         "#888888", "-"),
    "pm3":    ("+pm3",         "#f4a582", "-"),
    "pm4nog": ("+pm4$-$g32",   "#d6604d", "-"),
    "pm4":    ("+pm4",         "#b2182b", "-"),
}
PANELS = [("K2V2", ["plain", "g32", "pm3", "pm4"]),
          ("K3V3", ["plain", "g32", "pm4nog", "pm4"])]


def read_tables(path):
    """Return {config: {cell: [28 values]}} from the '## 4. ... attn_js, <config>' tables."""
    text = open(path).read()
    out = {}
    for m in re.finditer(r"## 4\. Talker-only per-layer attn_js, (\S+)\n\n(.*?)\n\n", text, re.S):
        cfg, body = m.group(1), m.group(2)
        lines = [l for l in body.strip().split("\n") if l.startswith("|")]
        header = [h.strip() for h in lines[0].strip("|").split("|")]
        cols = {h: [] for h in header}
        for l in lines[2:]:
            for h, v in zip(header, [c.strip() for c in l.strip("|").split("|")]):
                cols[h].append(float(v) if h != "layer" else int(v))
        out[cfg] = cols
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default="results/box_analysis/keyfix_analysis.md")
    ap.add_argument("--out", default="paper/TTS_Turboquant_Paper/figures/keyfix_layers")
    ap.add_argument("--vallex", default="results/final_39speaker/tables/vallex_layer_summary_mos.csv",
                    help="VALL-E-X per-layer summary (config, layer, attn_js); '' to omit")
    a = ap.parse_args()
    data = read_tables(a.analysis)
    vallex = {}
    if a.vallex:
        import csv
        for r in csv.DictReader(open(a.vallex)):
            if not r["config"].endswith("@0"):   # no residual window, as in the paper
                continue
            vallex.setdefault(r["config"][:-2], {})[int(r["layer"])] = float(r["attn_js"])

    plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 6.5, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.6), sharex=True, sharey=True)
    for ax, (cfg, cells) in zip(axes, PANELS):
        t = data[cfg]
        for cell in cells:
            label, color, ls = STYLE[cell]
            ax.plot(t["layer"], t[cell], color=color, lw=1.2, ls=ls, marker="o", ms=2.2,
                    label=label)
        if cfg in vallex:
            layers = sorted(vallex[cfg])
            ax.plot(layers, [vallex[cfg][l] for l in layers], color="#111111", lw=1.2, ls=":",
                    marker="s", ms=2.0, label="VALL-E-X plain")
        ax.set_yscale("log")
        ax.text(0.99, 0.95, cfg, transform=ax.transAxes, ha="right", va="top", fontsize=8)
        ax.set_xticks([0, 5, 10, 15, 20, 25])
        ax.set_xlim(-1, 28)
        ax.grid(True, color="#eeeeee", lw=0.5)
        ax.tick_params(length=2)
    axes[-1].set_xlabel("decoder layer")
    for ax in axes:
        ax.set_ylabel("attention JS vs fp16")
    # one legend row above both panels, fixed order of all settings
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h); labels.append(l)
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               handlelength=1.6, columnspacing=0.9, handletextpad=0.4,
               bbox_to_anchor=(0.54, 1.02))
    fig.tight_layout(pad=0.3, h_pad=0.4, rect=(0, 0, 1, 0.92))
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}.{ext}", dpi=300)
    print("wrote", a.out + ".pdf/.png")


if __name__ == "__main__":
    main()
