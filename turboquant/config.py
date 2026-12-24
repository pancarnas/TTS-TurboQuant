"""Shared TurboQuant configuration for KV cache compression."""

from dataclasses import dataclass


@dataclass
class TurboQuantConfig:
    """Configuration for TurboQuant KV cache compression.

    Controls how key/value states are quantized during autoregressive generation.
    Used by both Qwen3-TTS and VALL-E-X cache integrations.

    Attributes:
        key_bits: Bits per coordinate for key quantization.
        value_bits: Bits per coordinate for value quantization.
        residual_window: Number of most recent tokens kept in fp16 (uncompressed).
        protected_layers: First and last N layers use protected_bits instead.
        protected_bits: Bit-width for protected layers (effectively lossless).
        seed: Random seed for rotation matrices (reproducibility).
        enabled: Global on/off switch.
    """

    key_bits: int = 4
    value_bits: int = 2
    residual_window: int = 128
    protected_layers: int = 2
    protected_bits: int = 8
    seed: int = 42
    enabled: bool = True
    # Phase-1 change (VALL-E-X): by default the cache stores K/V as fp16 in a
    # preallocated buffer and reports compression metrics analytically. This
    # eliminates the per-step cat/compress/decompress overhead that made
    # TurboQuant 7x slower than baseline on L4. Set to False to run the old
    # path (useful only for reconstruction-quality A/B tests).
    track_only: bool = True
    # --- Key-fix experiments (OmniKVQuant follow-up, see docs/keyfix_experiment.md) ---
    # key_group > 0: per-group min-max scaling of the ROTATED keys over
    # `key_group` consecutive tokens before the (uniform) codebook, i.e. the
    # "temporal range adaptation" of OmniKVQuant. Costs two fp16 scalars per
    # coordinate per group (= 32/key_group bits per key element). 0 = off
    # (fixed Lloyd-Max codebook, the current behaviour). Keys only.
    key_group: int = 0
    # value_group > 0: the same per-group min-max scaling for the ROTATED values
    # (OmniKVQuant did not do this; it is the control for "2-bit values set the
    # limit once the keys are repaired"). Same metadata cost per value element.
    # When both groups are set they must be equal (one span rounding per cache).
    value_group: int = 0
    # pre_rope_keys: quantize keys BEFORE rotary position embedding and re-apply
    # RoPE to the reconstruction. Only meaningful for RoPE models (Qwen3-TTS);
    # VALL-E-X has additive sinusoidal positions and ignores it.
    pre_rope_keys: bool = False
    # protect_prefix: never compress the first N cache positions (keys AND
    # values stay fp16). -1 = the whole prefill (the prompt: text + reference
    # audio, which the Qwen3-TTS talker attends to with 23-73% of its mass per
    # layer), N > 0 = a fixed count, 0 = off. Honest accounting: those tokens
    # are counted at 16 bits in memory_report().
    protect_prefix: int = 0
    # prefix_codebook: "" = the protected prefix stays fp16 (today's pp cells);
    # "kmeans" = per-coordinate 1-D k-means levels fitted on the prefix at
    # prefill; "minmax" = one min-max window over the prefix. Requires
    # protect_prefix == -1 (the whole prefill). Keys only: prefix values use the
    # ordinary value compressor.
    prefix_codebook: str = ""
    # prefix_bits: bits for the prefix keys. 0 = follow each config's key_bits,
    # N > 0 = literally N for every config.
    prefix_bits: int = 0

    def __post_init__(self) -> None:
        if self.prefix_codebook not in ("", "kmeans", "minmax"):
            raise ValueError(f"unknown prefix_codebook: {self.prefix_codebook!r}")
        if self.prefix_codebook and self.protect_prefix != -1:
            raise ValueError("prefix_codebook requires protect_prefix == -1")
        if self.prefix_bits < 0:
            raise ValueError(f"prefix_bits must be >= 0, got {self.prefix_bits}")
        if self.key_group < 0 or self.value_group < 0:
            raise ValueError("key_group and value_group must be >= 0")
        if self.key_group and self.value_group and self.key_group != self.value_group:
            raise ValueError(
                f"key_group ({self.key_group}) and value_group ({self.value_group}) "
                "must be equal when both are set"
            )
