"""Qwen3-TTS teacher-forced PPL (docs/superpowers/specs/2026-11-28-qwen-teacher-forced-ppl-design.md).
Model-free, CPU only: the torch helpers, the config parser and the shape of the
model refactor the script relies on.
"""

from __future__ import annotations

import importlib.util
import math
import os

import pytest

torch = pytest.importorskip("torch")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BENCH = os.path.join(_ROOT, "models", "Qwen3-TTS", "benchmarks")
_MODEL_PATH = os.path.join(
    _ROOT, "models", "Qwen3-TTS", "qwen_tts", "core", "models", "modeling_qwen3_tts.py"
)


def _load(name: str):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(_BENCH, f"{name}.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_generate_delegates_prompt_building():
    src = open(_MODEL_PATH, encoding="utf-8").read()
    assert "def build_talker_inputs(" in src
    assert "def build_talker_cache(" in src
    gen = src[src.index("    def generate(") :]
    assert "self.build_talker_inputs(" in gen
    assert "self.build_talker_cache(" in gen


def test_frame_embeds_sums_all_codebooks():
    m = _load("ppl_metrics")
    torch.manual_seed(0)
    cb0 = torch.nn.Embedding(8, 4)
    rest = [torch.nn.Embedding(8, 4), torch.nn.Embedding(8, 4)]
    codes = torch.tensor([[1, 2, 3], [4, 5, 6]])
    out = m.frame_embeds(cb0, rest, codes)
    assert out.shape == (1, 2, 4)
    want = cb0.weight[1] + rest[0].weight[2] + rest[1].weight[3]
    assert torch.allclose(out[0, 0], want)


def test_step_input_uses_trailing_text_then_pad():
    m = _load("ppl_metrics")
    frames = torch.arange(3.0).view(1, 3, 1)
    trailing = torch.tensor([[[10.0], [20.0]]])
    pad = torch.tensor([[[100.0]]])
    assert m.step_input(frames, trailing, pad, 1).item() == 21.0
    assert m.step_input(frames, trailing, pad, 2).item() == 102.0
    assert m.step_input(frames, trailing, pad, 2).shape == (1, 1, 1)


def test_nll_of_confident_logits_is_near_zero():
    m = _load("ppl_metrics")
    logits = torch.tensor([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0]])
    assert m.nll_of(logits, torch.tensor([0, 1])) < 1e-3
    assert m.nll_of(logits, torch.tensor([1, 0])) > 19.0


def test_kl_and_flips_identical_and_flipped():
    m = _load("ppl_metrics")
    ref = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    kl, agree, flip = m.kl_and_flips(ref, ref.clone())
    assert float(kl.abs().max()) < 1e-6 and agree == 1.0 and flip == ""
    q = torch.tensor([[0.0, 2.0], [0.0, 2.0]])
    kl, agree, flip = m.kl_and_flips(ref, q)
    assert float(kl[0]) > 0 and agree == 0.5 and flip == 0


def test_kl_and_flips_finite_under_control_id_mask():
    m = _load("ppl_metrics")
    ref = m.mask_control_ids(
        torch.tensor([[2.0, 0.0, 0.0, 0.0]]), 4, eos_id=3, n_control=2
    )
    q = m.mask_control_ids(
        torch.tensor([[0.0, 2.0, 0.0, 0.0]]), 4, eos_id=3, n_control=2
    )
    kl, _, _ = m.kl_and_flips(ref, q)
    assert torch.isfinite(kl).all() and float(kl[0]) > 0


def test_margin_stats():
    m = _load("ppl_metrics")
    mean, p10 = m.margin_stats(torch.tensor([[3.0, 1.0, 0.0], [2.0, 2.0, 0.0]]))
    assert mean == 1.0 and p10 < 1.0


def _single(name: str, extra: dict):
    src = open(os.path.join(_BENCH, "qwen_ppl.py"), encoding="utf-8").read()
    start = src.index(f"def {name}(")
    end = src.index("\ndef ", start + 1)
    ns = dict(extra)
    exec(compile(src[start:end], "qwen_ppl.py", "exec"), ns)
    return ns[name]


def test_quant_specs_drops_fp16_and_rejects_empty():
    fp16 = (None, None, None)
    quant_specs = _single("quant_specs", {"FP16_SPEC": fp16})
    assert quant_specs([fp16, (3, 3, 0), (2, 2, 0)]) == [(3, 3, 0), (2, 2, 0)]
    with pytest.raises(SystemExit):
        quant_specs([fp16])


def test_score_rows_reference_and_identical_config():
    m = _load("ppl_metrics")
    ref = torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]])
    targets = torch.tensor([0, 1])
    fp16 = m.score_rows(ref, None, targets, eos_id=2)
    assert len(fp16) == len(m.METRIC_COLUMNS)
    assert fp16[0] == 2 and fp16[3:7] == [0.0, 0.0, 0.0, 1.0] and fp16[7] == ""
    assert fp16[8] == round(float(torch.log_softmax(ref[-1], -1)[2]), 4)
    same = m.score_rows(ref, ref.clone(), targets, eos_id=2)
    assert same[1] == fp16[1] and same[3:8] == [0.0, 0.0, 0.0, 1.0, ""]
    assert same[9:] == fp16[9:]


def test_mask_control_ids_keeps_only_eos_among_control_tokens():
    m = _load("ppl_metrics")
    logits = torch.zeros(2, 6)
    out = m.mask_control_ids(logits, vocab_size=6, eos_id=4, n_control=3)
    logp = torch.log_softmax(out, -1)
    assert torch.isinf(logp[:, 3]).all() and torch.isinf(logp[:, 5]).all()
    assert torch.isfinite(logp[:, :3]).all() and torch.isfinite(logp[:, 4]).all()
    assert torch.allclose(logp[0, :3], torch.full((3,), -math.log(4)))


def test_done_keys_reads_group_idx_config(tmp_path):
    m = _load("ppl_metrics")
    p = tmp_path / "ppl.csv"
    p.write_text("group,idx,config,ppl\ng,0,fp16,1\ng,0,K3V3@0,2\n")
    assert m.done_keys(str(p)) == {("g", 0, "fp16"), ("g", 0, "K3V3@0")}
    assert m.done_keys(str(tmp_path / "missing.csv")) == set()


def test_rotation_seed_is_the_last_cell_column_and_cell_config_matches():
    import types

    m = _load("ppl_metrics")
    assert m.CELL_COLUMNS[-1] == "rotation_seed"
    assert m.PPL_COLUMNS == m.ID_COLUMNS + m.CELL_COLUMNS + m.METRIC_COLUMNS
    cell_config = _single("cell_config", {})
    args = types.SimpleNamespace(
        protected_layers=0,
        key_group=32,
        value_group=32,
        pre_rope_keys=True,
        protect_prefix=-1,
        prefix_codebook="minmax",
        prefix_bits=4,
        rotation_seed=43,
    )
    cfg = cell_config(args)
    # values are written positionally in CELL_COLUMNS order (the keys are make_config kwargs)
    assert len(cfg) == len(m.CELL_COLUMNS) and list(cfg)[-1] == "rotation_seed"
    assert list(cfg.values()) == [0, 32, 32, True, -1, "minmax", 4, 43]


def test_check_header_rejects_files_without_rotation_seed(tmp_path):
    m = _load("ppl_metrics")
    old = tmp_path / "old.csv"
    old.write_text(",".join(m.PPL_COLUMNS[:-1]) + "\n")  # pre-rotation_seed layout
    with pytest.raises(SystemExit):
        m.check_header(str(old))
    new = tmp_path / "new.csv"
    new.write_text(",".join(m.PPL_COLUMNS) + "\n")
    m.check_header(str(new))  # same header: fine
    m.check_header(str(tmp_path / "absent.csv"))  # nothing to check


def test_make_config_passes_the_rotation_seed():
    # exec-extract make_config from the divergence runner (importing the module needs the model package)
    from turboquant.config import TurboQuantConfig

    src = open(os.path.join(_BENCH, "kv_attn_divergence_experiment.py"), encoding="utf-8").read()
    start = src.index("def make_config(")
    end = src.index("\ndef ", start + 1)
    ns = {"TurboQuantConfig": TurboQuantConfig}
    exec(compile(src[start:end], "kv_attn_divergence_experiment.py", "exec"), ns)
    make_config = ns["make_config"]
    assert make_config(2, 2, 0).seed == 42
    assert make_config(2, 2, 0, rotation_seed=43).seed == 43
    cfg = make_config(2, 2, 0, protected_layers=0, key_group=32, value_group=32)
    assert cfg.key_group == 32 and cfg.value_group == 32 and cfg.track_only is False
