"""
TurboQuant V3: Community-informed KV cache compression.

Changes from V2 based on findings from 6+ independent implementations:
  1. MSE-only (no QJL) — QJL variance is amplified by softmax, hurting attention
  2. Asymmetric K/V bits — keys need more precision than values
  3. Residual windowing — keep recent tokens in fp16 for generation quality
  4. Layer-adaptive precision — protect early/late layers, compress middle
  5. Bit-packed storage — actual compression, not theoretical

References:
  - scos-lab: MSE > QJL for attention, K/V norm asymmetry
  - back2matching: residual windowing enables working generation
  - TheTom/turboquant_plus: layer-adaptive, attention-gated decoding
  - 0xSero: asymmetric K=3/V=2 on production vLLM
  - llama.cpp community: multiple teams independently dropped QJL
"""

import torch
import torch.nn.functional as F
import math

from . import fitted_levels
from .lloyd_max import LloydMaxCodebook
from .turboquant import generate_rotation_matrix


def compressed_bytes_per_token(
    head_dim: int, bits: int, group: int = 0, meta_scalars: int = 0, block: int = 0
) -> float:
    """Stored bytes for ONE compressed vector of ``head_dim`` coordinates.

    Packed indices (``8 // bits`` codes per byte, so 3-bit codes occupy a
    nibble — nibble-granularity accounting, stated explicitly in the thesis)
    plus an fp16 norm, plus — when ``group`` > 0 — the per-group min/scale
    metadata amortised over the group: two fp16 scalars per coordinate per
    ``group`` tokens (= 32/group bits per element, 1.0 bit at group=32).
    ``meta_scalars`` > 0 adds a fitted codebook: that many fp16 scalars per
    coordinate shared by ``block`` tokens (``block`` must then be > 0).
    Shared by MSECompressor.memory_bytes and both caches' memory_report so the
    analytic and realised accounting can never drift apart.
    """
    indices_per_byte = 8 // bits
    idx_bytes = math.ceil(head_dim / indices_per_byte)
    norm_bytes = 2
    meta_bytes = (2 * head_dim * 2) / group if group > 0 else 0.0
    if meta_scalars > 0:
        if block <= 0:
            raise ValueError(f"meta_scalars > 0 needs block > 0, got {block}")
        meta_bytes += (meta_scalars * head_dim * 2) / block
    return idx_bytes + norm_bytes + meta_bytes


class MSECompressor:
    """
    Single-stage MSE-optimal compressor. Used for both keys and values.
    No QJL — all bits go to reconstruction quality.

    This is the core building block. Compress normalizes to unit sphere,
    quantizes with Lloyd-Max, and stores packed indices + norms.

    ``group`` > 0 switches the codebook stage to OmniKVQuant-style temporal
    range adaptation: the rotated coordinates are min-max scaled per group of
    ``group`` consecutive tokens (per coordinate) onto [0, 1] and quantized on
    a uniform 2^bits grid; the fp16 min/scale are stored per group. Groups are
    aligned to the start of the span passed to ``compress`` (position 0 of the
    cache when the caller rounds spans to multiples of ``group``); a partial
    trailing group is quantized with its own (narrower) statistics.
    """

    def __init__(
        self,
        head_dim: int,
        bits: int,
        seed: int,
        device: str = "cpu",
        group: int = 0,
        levels_mode: str = "",
    ):
        self.head_dim = head_dim
        self.bits = bits
        self.device = device
        self.group = int(group)
        if self.group < 0:
            raise ValueError(f"group must be >= 0, got {group}")
        self.levels_mode = levels_mode
        if self.levels_mode and self.group > 0:
            raise ValueError("levels_mode and group > 0 are exclusive codebook stages")

        self.Pi = generate_rotation_matrix(head_dim, seed=seed, device=device)
        self.centroids = LloydMaxCodebook(head_dim, bits).centroids.to(device)

    @property
    def meta_scalars(self) -> int:
        """fp16 codebook scalars per coordinate per block (0 without levels_mode)."""
        if not self.levels_mode:
            return 0
        return fitted_levels.meta_scalars(self.bits, self.levels_mode)

    # --- fitted-levels codebook stage -----------------------------------

    def _fit_quantize(self, rotated: torch.Tensor, B: int, H: int, S: int, D: int):
        """(N, D) rotated unit vectors -> (indices (N, D) int32, stored fp16 tensors).

        Levels are fitted on the whole block per (batch, head, coordinate) and
        rounded to fp16 before assignment so compress and decompress share the
        exact grid.
        """
        z = rotated.reshape(B * H, S, D)
        levels = fitted_levels.fit_levels(z, self.bits, self.levels_mode).to(
            torch.float16
        )
        if self.levels_mode == "kmeans":
            stored = {"levels": levels.reshape(B, H, -1, D)}
        else:
            stored = {
                "lo": levels[:, :1, :].reshape(B, H, 1, D),
                "hi": levels[:, -1:, :].reshape(B, H, 1, D),
            }
            levels = self._levels_from_stored(stored, B, H, D)
        indices = fitted_levels.assign(z, levels.float()).reshape(B * H * S, D)
        return indices, stored

    def _levels_from_stored(self, stored: dict, B: int, H: int, D: int) -> torch.Tensor:
        """Stored fp16 tensors -> (B*H, L, D) fp32 levels."""
        if self.levels_mode == "kmeans":
            return stored["levels"].float().reshape(B * H, -1, D)
        lo = stored["lo"].float().reshape(B * H, 1, D)
        hi = stored["hi"].float().reshape(B * H, 1, D)
        return fitted_levels.minmax_levels(lo, hi, self.bits)

    # --- grouped (min-max) codebook stage -------------------------------

    def _group_quantize(self, rotated: torch.Tensor, B: int, H: int, S: int, D: int):
        """(N, D) rotated unit vectors -> (indices (N, D) int32, gmin, gscale).

        gmin / gscale: (B, H, G, D) fp16 with G = ceil(S / group). The
        quantizer uses the fp16-ROUNDED min/scale so that compress and
        decompress agree exactly on the grid.
        """
        g = self.group
        G = -(-S // g)
        pad = G * g - S
        z = rotated.reshape(B, H, S, D)
        if pad:
            z = torch.cat([z, z[:, :, -1:, :].expand(B, H, pad, D)], dim=2)
        zg = z.reshape(B, H, G, g, D)
        gmin = zg.amin(dim=3).to(torch.float16)  # (B, H, G, D)
        gmax = zg.amax(dim=3)
        gscale = (gmax - gmin.float()).clamp_min(1e-6).to(torch.float16)
        levels = (1 << self.bits) - 1
        zbar = (zg - gmin.float().unsqueeze(3)) / gscale.float().unsqueeze(3)
        idx = (zbar * levels).round().clamp_(0, levels).to(torch.int32)
        idx = idx.reshape(B, H, G * g, D)[:, :, :S, :].reshape(B * H * S, D)
        return idx, gmin, gscale

    def _group_dequantize(
        self,
        indices: torch.Tensor,
        gmin: torch.Tensor,
        gscale: torch.Tensor,
        B: int,
        H: int,
        S: int,
        D: int,
    ) -> torch.Tensor:
        """Inverse of _group_quantize -> (N, D) rotated unit vectors (fp32)."""
        g = self.group
        levels = (1 << self.bits) - 1
        gmin_tok = gmin.float().repeat_interleave(g, dim=2)[:, :, :S, :]
        gscale_tok = gscale.float().repeat_interleave(g, dim=2)[:, :, :S, :]
        z = indices.reshape(B, H, S, D).float() / levels * gscale_tok + gmin_tok
        return z.reshape(B * H * S, D)

    @torch.no_grad()
    def compress(self, states: torch.Tensor) -> dict:
        """
        Compress (B, H, S, D) -> dict with bit-packed indices + norms.

        Phase-2 cleanup: removed a redundant int64↔uint8 round-trip in the
        bit-pack path. Indices stay in int32 through the pack step; only the
        final stored buffer is uint8.
        """
        B, H, S, D = states.shape
        N = B * H * S
        flat = states.reshape(N, D).float()  # fp32 for norm + rotation precision

        # Normalize to unit sphere, store norms
        vec_norms = torch.norm(flat, dim=-1)  # (N,)
        flat_norm = flat / (vec_norms.unsqueeze(-1) + 1e-8)

        # Rotate + quantize. argmin returns int64 by default; cast once to int32
        # (2^bits <= 256 fits comfortably) and stay int32 through bit-packing.
        rotated = flat_norm @ self.Pi.T
        gmin = gscale = fit = None
        if self.levels_mode:
            indices, fit = self._fit_quantize(rotated, B, H, S, D)
        elif self.group > 0:
            indices, gmin, gscale = self._group_quantize(rotated, B, H, S, D)
        else:
            diffs = rotated.unsqueeze(-1) - self.centroids  # (N, D, levels)
            indices = diffs.abs().argmin(dim=-1).to(torch.int32)  # (N, D) int32

        # Bit-pack indices: pack multiple indices per byte
        indices_per_byte = 8 // self.bits
        idx_pad = (indices_per_byte - D % indices_per_byte) % indices_per_byte
        if idx_pad:
            indices = F.pad(indices, (0, idx_pad))
        n_groups = indices.shape[-1] // indices_per_byte
        idx_powers = torch.tensor(
            [2 ** (self.bits * i) for i in range(indices_per_byte - 1, -1, -1)],
            dtype=torch.int32,
            device=indices.device,
        )
        # int32 * int32 → int32; final cast to uint8 for storage only.
        idx_bytes = (
            (indices.reshape(N, n_groups, indices_per_byte) * idx_powers)
            .sum(-1)
            .to(torch.uint8)
        )

        out = {
            "idx_bytes": idx_bytes.reshape(B, H, S, n_groups),
            "vec_norms": vec_norms.to(torch.float16).reshape(B, H, S),
            "shape": (B, H, S, D),
            "idx_pad": idx_pad,
        }
        if self.group > 0:
            out["gmin"] = gmin
            out["gscale"] = gscale
        if fit:
            out.update(fit)
        return out

    @torch.no_grad()
    def decompress(self, compressed: dict) -> torch.Tensor:
        """Decompress back to (B, H, S, D) tensor.

        Phase-2 cleanup: int32 shifts + unpack (was int64). Same correctness,
        fewer dtype casts on the decompression hot path.
        """
        B, H, S, D = compressed["shape"]
        N = B * H * S
        idx_bytes = compressed["idx_bytes"].reshape(N, -1)
        vec_norms = compressed["vec_norms"].reshape(N, 1).float()
        idx_pad = compressed["idx_pad"]

        # Unpack indices in int32 (values are 0..15 — fits in 4 bits).
        indices_per_byte = 8 // self.bits
        mask = (1 << self.bits) - 1
        idx_shifts = torch.tensor(
            [self.bits * i for i in range(indices_per_byte - 1, -1, -1)],
            dtype=torch.int32,
            device=idx_bytes.device,
        )
        indices = (
            (idx_bytes.to(torch.int32).unsqueeze(-1) >> idx_shifts) & mask
        ).reshape(N, -1)
        if idx_pad:
            indices = indices[:, :D]

        # Reconstruct (fp32 for rotation-undo precision; caller re-casts to fp16).
        if self.levels_mode:
            levels = self._levels_from_stored(compressed, B, H, D)
            z = fitted_levels.reconstruct(indices.reshape(B * H, S, D), levels).reshape(
                N, D
            )
        elif self.group > 0:
            z = self._group_dequantize(
                indices, compressed["gmin"], compressed["gscale"], B, H, S, D
            )
        else:
            z = self.centroids[indices]
        reconstructed = (z @ self.Pi) * vec_norms
        return reconstructed.reshape(B, H, S, D)

    def memory_bytes(self, B: int, H: int, S: int) -> dict:
        """Actual memory usage in bytes (group metadata included when group > 0)."""
        D = self.head_dim
        N = B * H * S
        per_token = compressed_bytes_per_token(
            D, self.bits, self.group, meta_scalars=self.meta_scalars, block=S
        )
        compressed = int(round(N * per_token))
        fp16 = N * D * 2
        return {
            "compressed_bytes": compressed,
            "fp16_bytes": fp16,
            "compression_ratio": fp16 / compressed if compressed > 0 else 0,
        }


class TurboQuantV3:
    """
    Community-informed KV cache compressor.

    Key improvements over V2:
      - MSE-only: no QJL, all bits go to reconstruction quality
      - Asymmetric: separate bit-widths for keys vs values
      - Residual window: recent tokens kept in fp16
      - Layer-adaptive: configurable per-layer bit overrides

    Usage:
        config = TurboQuantV3Config(key_bits=4, value_bits=2, residual_window=128)
        compressor = TurboQuantV3(head_dim=128, config=config, layer_idx=0, device="cuda")
        compressed_k, compressed_v = compressor.compress_kv(keys, values)
        keys_out, values_out = compressor.decompress_kv(compressed_k, compressed_v)
    """

    def __init__(
        self,
        head_dim: int,
        key_bits: int = 4,
        value_bits: int = 2,
        residual_window: int = 128,
        layer_idx: int = 0,
        n_layers: int = 36,
        protected_layers: int = 4,
        protected_bits: int = 8,
        seed: int = 42,
        device: str = "cpu",
        key_group: int = 0,
        prefix_codebook: str = "",
        prefix_bits: int = 0,
        value_group: int = 0,
    ):
        if prefix_codebook not in ("", "kmeans", "minmax"):
            raise ValueError(f"unknown prefix_codebook {prefix_codebook!r}")
        if prefix_bits < 0:
            raise ValueError("prefix_bits must be >= 0")
        self.head_dim = head_dim
        self.residual_window = residual_window
        self.device = device
        self.key_group = int(key_group)
        self.value_group = int(value_group)

        # Layer-adaptive: first/last N layers get more bits
        is_protected = layer_idx < protected_layers or layer_idx >= (
            n_layers - protected_layers
        )
        effective_key_bits = protected_bits if is_protected else key_bits
        effective_value_bits = protected_bits if is_protected else value_bits

        # Cap at 8 bits (uint8 max)
        self.key_bits = min(effective_key_bits, 8)
        self.value_bits = min(effective_value_bits, 8)

        seed_base = seed + layer_idx * 1000
        # Group scaling: key_group is the paper's temporal range adaptation
        # (keys); value_group applies the same min-max stage to the values
        # (0 = the fixed Lloyd-Max codebook, the default for both).
        self.key_compressor = MSECompressor(
            head_dim, self.key_bits, seed=seed_base, device=device, group=self.key_group
        )
        self.val_compressor = MSECompressor(
            head_dim,
            self.value_bits,
            seed=seed_base + 500,
            device=device,
            group=self.value_group,
        )
        # Prompt-span keys use a codebook fitted on the prompt itself; same
        # seed as key_compressor so the rotation matches.
        self.prefix_bits_effective = min(prefix_bits or self.key_bits, 8)
        self.prefix_key_compressor = (
            MSECompressor(
                head_dim,
                self.prefix_bits_effective,
                seed=seed_base,
                device=device,
                levels_mode=prefix_codebook,
            )
            if prefix_codebook
            else None
        )

    @torch.no_grad()
    def compress_kv(
        self, keys: torch.Tensor, values: torch.Tensor, prefix: int = 0
    ) -> tuple[dict, dict]:
        """
        Compress key and value tensors.
        Input: keys, values — both (B, H, S, D)

        With prefix > 0 the first `prefix` tokens are compressed with the
        fitted-levels prefix compressor (stored under "prefix"); the dicts'
        other fields describe the remainder keys[:, :, prefix:] exactly as
        for prefix == 0 (the remainder may be empty).

        If S > residual_window, the last `residual_window` tokens are kept
        in fp16 (uncompressed) for generation quality. Only older tokens
        are quantized.
        """
        if prefix == 0:
            return self._compress_rest(keys, values)
        if self.prefix_key_compressor is None:
            raise ValueError("prefix > 0 requires a prefix_codebook")
        ck, cv = self._compress_rest(keys[:, :, prefix:], values[:, :, prefix:])
        ck["prefix"] = {
            "compressed": self.prefix_key_compressor.compress(keys[:, :, :prefix]),
            "n": prefix,
        }
        cv["prefix"] = {
            "compressed": self.val_compressor.compress(values[:, :, :prefix]),
            "n": prefix,
        }
        return ck, cv

    def _compress_rest(
        self, keys: torch.Tensor, values: torch.Tensor
    ) -> tuple[dict, dict]:
        B, H, S, D = keys.shape
        rw = self.residual_window

        if S <= rw:
            # Short sequence — keep everything in fp16
            return (
                {
                    "fp16": keys,
                    "compressed": None,
                    "shape": (B, H, S, D),
                    "split_at": S,
                },
                {
                    "fp16": values,
                    "compressed": None,
                    "shape": (B, H, S, D),
                    "split_at": S,
                },
            )

        # Split: compress old tokens, keep recent in fp16
        split_at = S - rw

        old_keys = keys[:, :, :split_at, :]
        recent_keys = keys[:, :, split_at:, :]
        old_values = values[:, :, :split_at, :]
        recent_values = values[:, :, split_at:, :]

        compressed_k = {
            "compressed": self.key_compressor.compress(old_keys),
            "fp16": recent_keys,
            "shape": (B, H, S, D),
            "split_at": split_at,
        }
        compressed_v = {
            "compressed": self.val_compressor.compress(old_values),
            "fp16": recent_values,
            "shape": (B, H, S, D),
            "split_at": split_at,
        }
        return compressed_k, compressed_v

    @torch.no_grad()
    def decompress_kv(
        self, compressed_k: dict, compressed_v: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Decompress back to full tensors.
        Returns: keys (B, H, S, D), values (B, H, S, D)
        """
        keys, values = self._decompress_rest(compressed_k, compressed_v)
        if "prefix" not in compressed_k:
            return keys, values
        pk = self.prefix_key_compressor.decompress(compressed_k["prefix"]["compressed"])
        pv = self.val_compressor.decompress(compressed_v["prefix"]["compressed"])
        return (
            torch.cat([pk.to(keys.dtype), keys], dim=2),
            torch.cat([pv.to(values.dtype), values], dim=2),
        )

    def _decompress_rest(
        self, compressed_k: dict, compressed_v: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if compressed_k["compressed"] is None:
            return compressed_k["fp16"], compressed_v["fp16"]

        # Decompress old tokens
        old_keys = self.key_compressor.decompress(compressed_k["compressed"])
        old_values = self.val_compressor.decompress(compressed_v["compressed"])

        # Concatenate with fp16 recent tokens
        dtype = compressed_k["fp16"].dtype
        keys = torch.cat([old_keys.to(dtype), compressed_k["fp16"]], dim=2)
        values = torch.cat([old_values.to(dtype), compressed_v["fp16"]], dim=2)
        return keys, values

    def memory_bytes(self, B: int, H: int, S: int) -> dict:
        """
        Report actual memory usage including residual window.
        """
        rw = min(self.residual_window, S)
        compressed_S = max(S - rw, 0)
        fp16_S = rw

        # Compressed portion
        if compressed_S > 0:
            k_mem = self.key_compressor.memory_bytes(B, H, compressed_S)
            v_mem = self.val_compressor.memory_bytes(B, H, compressed_S)
            compressed_bytes = k_mem["compressed_bytes"] + v_mem["compressed_bytes"]
        else:
            compressed_bytes = 0

        # fp16 residual window
        fp16_window_bytes = (
            B * H * fp16_S * self.head_dim * 2 * 2
        )  # keys + values, fp16

        total_compressed = compressed_bytes + fp16_window_bytes
        total_fp16 = B * H * S * self.head_dim * 2 * 2  # full fp16 baseline

        return {
            "compressed_bytes": total_compressed,
            "fp16_bytes": total_fp16,
            "compression_ratio": total_fp16 / total_compressed
            if total_compressed > 0
            else 0,
            "compressed_tokens": compressed_S,
            "fp16_tokens": fp16_S,
            "key_bits": self.key_bits,
            "value_bits": self.value_bits,
            "key_group": self.key_group,
            "value_group": self.value_group,
        }
