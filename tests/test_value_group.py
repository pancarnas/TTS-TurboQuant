"""Value-side group scaling (TurboQuantConfig.value_group): the value counterpart of
key_group. Model-free CPU tests mirroring tests/test_keyfix.py's E1 tests."""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")

from turboquant.compressors_v3 import TurboQuantV3  # noqa: E402
from turboquant.config import TurboQuantConfig  # noqa: E402

from tests.test_keyfix import (  # noqa: E402
    _cfg,
    _feed_qwen,
    _narrow_band_keys,
    _qwen_cache_mod,
    _recorder_ns,
    _talker_module,
    _cols,
)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_config_validates_groups():
    assert TurboQuantConfig(value_group=32).value_group == 32
    assert TurboQuantConfig(key_group=32, value_group=32).key_group == 32
    with pytest.raises(ValueError):
        TurboQuantConfig(key_group=32, value_group=16)
    with pytest.raises(ValueError):
        TurboQuantConfig(value_group=-1)


def test_turboquantv3_threads_value_group_to_values_only():
    tq = TurboQuantV3(
        head_dim=64,
        key_bits=2,
        value_bits=2,
        layer_idx=0,
        n_layers=12,
        protected_layers=0,
        value_group=32,
        residual_window=0,
    )
    assert tq.key_compressor.group == 0 and tq.val_compressor.group == 32
    k = torch.randn(1, 2, 64, 64)
    v = _narrow_band_keys(S=64)  # narrow-band "values": the case group scaling is for
    ck, cv = tq.compress_kv(k, v)
    assert "gmin" not in ck["compressed"] and "gmin" in cv["compressed"]
    rk, rv = tq.decompress_kv(ck, cv)
    assert rk.shape == k.shape and rv.shape == v.shape
    m = tq.memory_bytes(1, 2, 64)
    assert m["key_group"] == 0 and m["value_group"] == 32


def test_value_group_lowers_value_error_on_narrow_band_values():
    v = _narrow_band_keys(S=64)
    k = torch.randn(1, 2, 64, 64)
    errs = {}
    for vg in (0, 32):
        tq = TurboQuantV3(64, 2, 2, layer_idx=0, n_layers=12, protected_layers=0, value_group=vg, residual_window=0)
        ck, cv = tq.compress_kv(k, v)
        _, rv = tq.decompress_kv(ck, cv)
        errs[vg] = float(((rv - v) ** 2).sum() / (v**2).sum())
    assert errs[32] < errs[0] / 2


def test_turboquantv3_both_groups_and_prefix_values():
    tq = TurboQuantV3(
        64, 2, 2, layer_idx=0, n_layers=12, protected_layers=0,
        key_group=32, value_group=32, prefix_codebook="minmax", prefix_bits=4, residual_window=0,
    )
    k, v = _narrow_band_keys(S=96), _narrow_band_keys(S=96, seed=1)
    ck, cv = tq.compress_kv(k, v, prefix=40)  # prompt of 40, then 56 generated (one full group + tail)
    assert "gmin" in cv["prefix"]["compressed"]  # prompt values go through the grouped value codebook
    rk, rv = tq.decompress_kv(ck, cv)
    assert rk.shape == k.shape and rv.shape == v.shape


def test_qwen_cache_rounds_spans_with_value_group_only():
    mod = _qwen_cache_mod()
    cache = mod.TurboQuantKVCache(_cfg(value_group=32), n_layers=1)
    k_in, k_out = _feed_qwen(cache, steps=5, step_len=8)  # 40 tokens
    assert not torch.allclose(k_out[:, :, :32], k_in[:, :, :32], atol=1e-3)  # first group compressed
    assert torch.equal(k_out[:, :, 32:], k_in[:, :, 32:])  # partial second group still exact
    _feed_qwen(cache, steps=3, step_len=8, seed=1)  # 64 tokens: second group fills
    assert cache._compressed_upto[0] == 64
    rep = cache.memory_report()
    assert rep["compressed_bytes"] > 0


def test_qwen_cache_value_group_metadata_is_charged():
    mod = _qwen_cache_mod()
    plain = mod.TurboQuantKVCache(_cfg(), n_layers=1)
    grouped = mod.TurboQuantKVCache(_cfg(key_group=32, value_group=32), n_layers=1)
    for c in (plain, grouped):
        _feed_qwen(c, steps=8, step_len=8)  # 64 tokens, two whole groups
    # both groups add two fp16 scalars per coordinate per 32 tokens: 1 bit/elem on keys AND values
    assert grouped.memory_report()["compressed_bytes"] > plain.memory_report()["compressed_bytes"]


def test_recorder_value_group_threads_into_compressors_and_rows():
    ns = _recorder_ns()
    D, groups = 64, 2
    rec = ns["DivergenceRecorder"](
        specs=[(2, 2, 0)],
        n_layers=4,
        prot_layers=0,
        prot_bits=8,
        stride=1,
        key_group=32,
        value_group=32,
    )
    rec.group, rec.idx = "g", 0
    q = torch.randn(1, 4, 1, D)
    key = _narrow_band_keys(S=64)
    rec.record(_talker_module(groups, 64, 0, D), q, key, key, None, D**-0.5)
    assert rec.errors == 0 and len(rec.rows) == 1
    d = dict(zip(_cols(), rec.rows[0]))
    assert d["key_group"] == 32 and d["value_group"] == 32
    comp = next(iter(rec._cache.values()))
    assert comp.key_compressor.group == 32 and comp.val_compressor.group == 32


def test_wav_name_and_make_config_carry_value_group():
    from tests.test_keyfix import _single

    wav_path = _single("_wav_path", {"os": os})
    name = os.path.basename(
        wav_path("o", "librispeech_pc", 3, 0, 0.9, 2, 2, 0, 0, 32, True, -1, "minmax", 4, 32)
    )
    assert name.endswith("_K2_V2_rw=0_pl=0_g=32_vg=32_pre_pq=m4.wav")
    assert "_vg=" not in os.path.basename(wav_path("o", "g", 3, 0, 0.9, 2, 2, 0, 0, 32))
