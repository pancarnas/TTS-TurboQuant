"""Qwen3-TTS teacher-forced PPL (docs/superpowers/specs/2026-11-28-qwen-teacher-forced-ppl-design.md).
Model-free, CPU only: the torch helpers, the config parser and the shape of the
model refactor the script relies on.
"""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BENCH = os.path.join(_ROOT, "models", "Qwen3-TTS", "benchmarks")
_MODEL_PATH = os.path.join(
    _ROOT, "models", "Qwen3-TTS", "qwen_tts", "core", "models", "modeling_qwen3_tts.py"
)


def test_generate_delegates_prompt_building():
    src = open(_MODEL_PATH, encoding="utf-8").read()
    assert "def build_talker_inputs(" in src
    assert "def build_talker_cache(" in src
    gen = src[src.index("    def generate(") :]
    assert "self.build_talker_inputs(" in gen
    assert "self.build_talker_cache(" in gen
