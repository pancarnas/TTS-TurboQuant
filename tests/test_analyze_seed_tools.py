"""tools/analyze_mos_keyfix.py and tools/analyze_qwen_ppl.py on synthetic multi-seed data (model-free)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tools import analyze_mos_keyfix as mos
from tools import analyze_qwen_ppl as ppl


def _scores(seeds=(0, 1, 2), n_idx=6):
    rows = []
    for seed in seeds:
        for i in range(n_idx):
            rows.append(dict(idx=i, seed=seed, config="fp16", cer=0.01, wer=0.02, spk_sim=np.nan, dur_s=5.0))
            # K2V2: sentence 0 collapses as a runaway in every seed, the rest are mildly worse
            col = i == 0
            rows.append(
                dict(
                    idx=i,
                    seed=seed,
                    config="K2V2@0+g32+pre+pm4",
                    cer=0.9 if col else 0.02,
                    wer=1.2 if col else 0.05 + 0.01 * seed,
                    spk_sim=0.7 if col else 0.97,
                    dur_s=25.0 if col else 5.2,
                )
            )
            rows.append(
                dict(idx=i, seed=seed, config="K3V3@0+g32+pre+pm4", cer=0.01, wer=0.02, spk_sim=0.975, dur_s=5.0)
            )
    return pd.DataFrame(rows)


def test_mos_wilson_and_bootstrap_basics():
    lo, hi = mos.wilson(0, 10)
    assert lo == 0.0 and 0.2 < hi < 0.35
    lo, hi = mos.wilson(5, 10)
    assert lo < 0.5 < hi
    rng = np.random.default_rng(0)
    lo, hi = mos.paired_boot(np.full(50, 0.1), 200, rng)
    assert lo == pytest.approx(0.1) and hi == pytest.approx(0.1)
    assert all(np.isnan(x) for x in mos.paired_boot(np.array([]), 10, rng))


def test_mos_per_config_counts_seeds_collapses_and_runaways(tmp_path):
    p = tmp_path / "qwen_keyfix_pm4_scores.csv"
    _scores().to_csv(p, index=False)
    s = mos.load_scores(str(p), idxs={0, 1, 2, 3, 4, 5})
    summ = mos.per_config(s, n_boot=200, rng=np.random.default_rng(0)).set_index("config")
    assert list(summ.index) == ["fp16", "K3V3@0", "K2V2@0"]
    k2 = summ.loc["K2V2@0"]
    assert k2["n_seeds"] == 3 and k2["n"] == 18
    assert k2["collapse"] == 3 and k2["collapse_per_seed"] == "1/1/1" and k2["runaway"] == 3
    assert k2["dwer"] > 0 and k2["dwer_lo"] > 0  # the CI excludes zero
    assert k2["wer_seed_std"] > 0
    k3 = summ.loc["K3V3@0"]
    assert k3["collapse"] == 0 and abs(k3["dwer"]) < 1e-9 and np.isnan(summ.loc["fp16", "dwer"])
    assert np.isnan(summ.loc["fp16", "spk"]) and 0.9 < k3["spk"] < 1


def test_mos_report_filters_idx_and_writes_paper_rows(tmp_path):
    p = tmp_path / "qwen_keyfix_pm4_scores.csv"
    _scores(seeds=(0,)).to_csv(p, index=False)
    s = mos.load_scores(str(p), idxs={0, 1})
    md, table = mos.report({"pm4": s}, n_boot=100, seed=0)
    assert "## pm4: 2 sentences, seeds [0]" in md
    assert "| K2V2@0 |" in md and "1/2" in md
    row = table[table["config"] == "K2V2@0"].iloc[0]
    assert np.isnan(row["wer_seed_std"])  # one seed: no std
    assert "±" not in mos.paper_rows(table)["WER"].iloc[0]


def _ppl(rotation_seed, n_idx=5, with_column=True):
    rows = []
    for i in range(n_idx):
        rows.append(dict(idx=i, config="fp16", nll=2.0, ppl=np.exp(2.0), kl_mean=0.0, top1_agree=1.0, eos_logp=-1.0))
        rows.append(
            dict(
                idx=i,
                config="K2V2@0",
                nll=2.0 + 0.05 + 0.01 * (rotation_seed - 42),
                ppl=np.exp(2.05 + 0.01 * (rotation_seed - 42)),
                kl_mean=0.05 + 0.005 * (rotation_seed - 42),
                top1_agree=0.9,
                eos_logp=-1.4,
            )
        )
    d = pd.DataFrame(rows)
    if with_column:
        d["rotation_seed"] = rotation_seed
    return d


def test_ppl_find_files_and_seed_tagging(tmp_path):
    _ppl(42, with_column=False).to_csv(tmp_path / "qwen_ppl_pm4.csv", index=False)
    _ppl(43).to_csv(tmp_path / "qwen_ppl_pm4_rs43.csv", index=False)
    _ppl(44).to_csv(tmp_path / "qwen_ppl_pm4_rs44.csv", index=False)
    _ppl(42).to_csv(tmp_path / "qwen_ppl_g32pp.csv", index=False)
    files = ppl.find_files(str(tmp_path), ["pm4"])
    assert sorted(rs for _, rs in files["pm4"]) == [42, 43, 44] and "g32pp" not in files
    d = ppl.load_ppl(files["pm4"], idxs=None)
    assert sorted(d["rotation_seed"].unique()) == [42, 43, 44]
    assert len(d) == 3 * 5 * 2


def test_ppl_summary_pools_seeds_and_pairs_against_fp16(tmp_path):
    d = pd.concat([_ppl(42), _ppl(43), _ppl(44)], ignore_index=True)
    summ = ppl.summarize_ppl(d, n_boot=200, rng=np.random.default_rng(0)).set_index("config")
    assert list(summ.index) == ["fp16", "K2V2@0"]
    k2 = summ.loc["K2V2@0"]
    assert k2["n_seeds"] == 3 and k2["n"] == 5
    assert k2["kl"] == pytest.approx(0.055) and k2["kl_std"] > 0
    assert k2["dnll"] == pytest.approx(0.06) and k2["dnll_lo"] > 0
    assert np.isnan(summ.loc["fp16", "ppl_std"]) or summ.loc["fp16", "ppl_std"] < 1e-9
    md, table = ppl.report({"pm4": d}, n_boot=100, seed=0)
    assert "rotation seeds [42, 43, 44]" in md and "±" in md
