"""tools/qwen_ppl_vs_collapse.py: join teacher-forced rows with audio scores."""

from __future__ import annotations

import pandas as pd

from tools.qwen_ppl_vs_collapse import join_cell, report


def _frames():
    scores = pd.DataFrame(
        {
            "idx": [1, 2, 1, 9],
            "config": [
                "K2V2@0+g32+pre+pm4",
                "K2V2@0+g32+pre+pm4",
                "fp16",
                "K2V2@0+g32+pre+pm4",
            ],
            "cer": [0.1, 0.9, 0.05, 0.0],
            "dur_s": [5.0, 30.0, 5.0, 4.0],
        }
    )
    ppl = pd.DataFrame(
        {
            "idx": [1, 2, 1],
            "config": ["K2V2@0", "K2V2@0", "fp16"],
            "delta_nll": [0.01, 0.2, 0.0],
            "kl_mean": [0.01, 0.3, 0.0],
            "kl_p95": [0.05, 0.9, 0.0],
            "top1_agree": [0.95, 0.5, 1.0],
            "eos_logp": [-1.0, -5.0, -1.0],
        }
    )
    return scores, ppl


def test_join_cell_strips_cell_suffix_flags_collapse_and_restricts_idxs():
    scores, ppl = _frames()
    j = join_cell(scores, ppl, idxs={1, 2})
    assert len(j) == 3 and set(j.cfg) == {"K2V2@0", "fp16"}
    assert j.set_index(["idx", "cfg"]).collapsed.to_dict() == {
        (1, "K2V2@0"): False,
        (2, "K2V2@0"): True,
        (1, "fp16"): False,
    }


def test_report_ranks_collapsed_rows_within_their_config():
    scores, ppl = _frames()
    text = report(join_cell(scores, ppl, None))
    assert "collapsed: 1" in text
    assert (
        "K2V2@0 idx 2" in text
        and "frac lower 0.00" in text
        and "frac higher 0.00" in text
    )
