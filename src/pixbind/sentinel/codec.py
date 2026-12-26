"""Bipolar {-1.0, +1.0} framing-magic + CRC-8 visual patch sentinel codec.

Why bipolar bit-planes instead of scalar floats?
- bfloat16 has only 7 mantissa bits: naive integer-to-float IDs lose uniqueness above 256
  (only 769 of 4,096 distinct IDs survive BF16).
- {-1.0, +1.0} is 100% bit-exact in FP32, FP16, AND BF16.
- Scaling by any positive constant (e.g., sqrt(hidden_size) in Gemma3 / LLaVA) preserves both
  the exact sign bit AND uniform magnitude across all D channels.
- Embedding mixing (linear projector, residual addition, LayerNorm with non-constant bias,
  or unmodeled cross-patch blending) breaks the 16-bit framing magic, CRC-8 checksum, or
  uniform-magnitude invariant, allowing pixbind to fail CLOSED to EpistemicVerdict.UNKNOWN
  instead of emitting a false-positive corruption verdict.

Note on tolerance semantics:
- `magnitude_rtol=0.0` (strict) enforces exact uniform channel magnitude (zero tolerance for
  additive crosstalk). Default `magnitude_rtol=1e-3` absorbs tiny floating-point rescaling
  noise while rejecting >0.1% cross-patch blending (`2*eps <= magnitude_rtol`).

Channel layout (minimum D = 64):
  [ 0..15]  16-bit framing magic 0xA55A (MSB first)
  [16..23]  8-bit sample_id  (0..255)
  [24..31]  8-bit image_id   (0..255)
  [32..39]  8-bit t_coord    (0..255)
  [40..47]  8-bit h_coord    (0..255)
  [48..55]  8-bit w_coord    (0..255)
  [56..63]  8-bit CRC-8 (poly=0x07, init=0x00) over bytes [0xA5, 0x5A, sample, image, t, h, w]
  [64..D-1] deterministic alternating parity pad (+1, -1, +1, -1, ...) for uniform magnitude
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pixbind.models import PatchOrigin

MIN_SENTINEL_DIM: int = 64
MAGIC_WORD: int = 0xA55A
CRC8_POLY: int = 0x07
DEFAULT_MAGNITUDE_RTOL: float = 1e-3
DEFAULT_MIN_AMPLITUDE: float = 1e-4


@dataclass(frozen=True)
class SentinelDecodeOutcome:
    """Result of decoding a single candidate embedding vector."""

    is_valid: bool
    origin: PatchOrigin | None
    reason: str
    scale_estimate: float = 0.0


def crc8_smbus(data: bytes) -> int:
    """Compute standard 8-bit CRC-8 (polynomial 0x07, init 0x00, no reflection)."""
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ CRC8_POLY) & 0xFF if (crc & 0x80) else (crc << 1) & 0xFF
    return crc


def _pack_origin_bytes(origin: PatchOrigin) -> bytes:
    payload = bytes(
        [
            (MAGIC_WORD >> 8) & 0xFF,
            MAGIC_WORD & 0xFF,
            origin.sample_id,
            origin.image_id,
            origin.t,
            origin.h,
            origin.w,
        ]
    )
    return payload + bytes([crc8_smbus(payload)])


def encode_patch_origin(
    origin: PatchOrigin,
    hidden_dim: int,
    *,
    amplitude: float = 1.0,
    dtype: np.dtype[np.floating] | type[np.floating] = np.float32,
) -> NDArray[np.floating]:
    """Encode a single PatchOrigin into a bipolar {-amplitude, +amplitude}^D sentinel vector."""
    if hidden_dim < MIN_SENTINEL_DIM:
        raise ValueError(
            f"hidden_dim={hidden_dim} is below MIN_SENTINEL_DIM={MIN_SENTINEL_DIM}"
        )
    if not np.isfinite(amplitude) or amplitude <= 0.0:
        raise ValueError(f"amplitude must be finite and positive, got {amplitude}")

    raw_bytes = _pack_origin_bytes(origin)
    vec = np.empty(hidden_dim, dtype=np.float32)

    bit_idx = 0
    for byte in raw_bytes:
        for shift in range(7, -1, -1):
            bit = (byte >> shift) & 1
            vec[bit_idx] = amplitude if bit else -amplitude
            bit_idx += 1

    if hidden_dim > MIN_SENTINEL_DIM:
        tail_idx = np.arange(hidden_dim - MIN_SENTINEL_DIM, dtype=np.int64)
        vec[MIN_SENTINEL_DIM:] = np.where((tail_idx & 1) == 0, amplitude, -amplitude)

    return vec.astype(dtype, copy=False)


def encode_patch_origins(
    origins: list[PatchOrigin],
    hidden_dim: int,
    *,
    amplitude: float = 1.0,
    dtype: np.dtype[np.floating] | type[np.floating] = np.float32,
) -> NDArray[np.floating]:
    """Encode a sequence of PatchOrigin coordinates into a (N, hidden_dim) array."""
    if hidden_dim < MIN_SENTINEL_DIM:
        raise ValueError(
            f"hidden_dim={hidden_dim} is below MIN_SENTINEL_DIM={MIN_SENTINEL_DIM}"
        )
    if not origins:
        return np.empty((0, hidden_dim), dtype=dtype)
    rows = [
        encode_patch_origin(o, hidden_dim, amplitude=amplitude, dtype=dtype)
        for o in origins
    ]
    return np.stack(rows, axis=0)


def cast_bfloat16_sim(arr: NDArray[np.floating]) -> NDArray[np.float32]:
    """Simulate IEEE bfloat16 round-to-nearest-even quantization in pure NumPy.

    Preserves NaN payloads as quiet NaN (never turning signaling NaN into Inf).
    """
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    exp_mask = np.uint32(0x7F800000)
    frac_mask = np.uint32(0x007FFFFF)
    is_exp_all_ones = (u32 & exp_mask) == exp_mask
    is_nan = is_exp_all_ones & ((u32 & frac_mask) != np.uint32(0))
    is_inf = is_exp_all_ones & ((u32 & frac_mask) == np.uint32(0))

    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = (u32 + rounding_bias) & np.uint32(0xFFFF0000)

    quiet_nan = (u32 | np.uint32(0x00400000)) & np.uint32(0xFFFF0000)
    inf_val = u32 & np.uint32(0xFFFF0000)
    out_u32 = np.where(is_nan, quiet_nan, np.where(is_inf, inf_val, rounded))
    return out_u32.view(np.float32)


def decode_patch_origin(
    vector: NDArray[np.floating],
    *,
    magnitude_rtol: float = DEFAULT_MAGNITUDE_RTOL,
    min_amplitude: float = DEFAULT_MIN_AMPLITUDE,
    check_tail_parity: bool = True,
) -> SentinelDecodeOutcome:
    """Decode and integrity-verify a single candidate visual sentinel embedding.

    Verifies:
      1. Vector is 1D real floating-point, finite, non-zero in every channel, len >= 64.
      2. Overflow-safe uniform non-zero magnitude |v_i| ~= c > min_amplitude
         (invariant to positive embed_scale like sqrt(D), detects linear mixing/LayerNorm).
      3. Tail channels [64..D-1] match alternating (+, -, +, -, ...) parity sign pattern.
      4. Leading 16 bits match MAGIC_WORD (0xA55A).
      5. Trailing 8 bits [56..63] match CRC-8 (poly=0x07) of bytes [0..6].
    """
    if not math.isfinite(magnitude_rtol) or not (0.0 <= magnitude_rtol < 1.0):
        raise ValueError(
            f"magnitude_rtol must be finite and in [0.0, 1.0), got {magnitude_rtol}"
        )
    if not math.isfinite(min_amplitude) or min_amplitude <= 0.0:
        raise ValueError(
            f"min_amplitude must be finite and positive, got {min_amplitude}"
        )

    raw = np.asarray(vector)
    if not np.issubdtype(raw.dtype, np.floating):
        return SentinelDecodeOutcome(
            False, None, f"expected real floating-point vector, got dtype {raw.dtype}"
        )
    vec = raw.astype(np.float64, copy=False)
    if vec.ndim != 1:
        return SentinelDecodeOutcome(False, None, f"expected 1D vector, got shape {vec.shape}")
    hidden_dim = vec.shape[0]
    if hidden_dim < MIN_SENTINEL_DIM:
        return SentinelDecodeOutcome(
            False,
            None,
            f"hidden_dim={hidden_dim} < MIN_SENTINEL_DIM={MIN_SENTINEL_DIM}",
        )
    if not np.all(np.isfinite(vec)):
        return SentinelDecodeOutcome(False, None, "non-finite values in embedding vector")

    abs_vec = np.abs(vec)
    # Reject any exact zero channel immediately (bipolar channels must be strictly nonzero)
    min_abs = float(np.min(abs_vec))
    max_abs = float(np.max(abs_vec))
    if min_abs == 0.0 or max_abs == 0.0:
        return SentinelDecodeOutcome(False, None, "zero-valued channel in sentinel vector", 0.0)

    # Overflow-safe scale estimation: normalize by max_abs before computing median!
    normed = abs_vec / max_abs
    med_normed = float(np.median(normed))
    scale = med_normed * max_abs
    if not math.isfinite(scale) or scale < min_amplitude:
        return SentinelDecodeOutcome(
            False,
            None,
            f"invalid or near-zero magnitude ({scale:.3e} < {min_amplitude:.3e})",
            0.0 if not math.isfinite(scale) else scale,
        )

    rel_dev = float(np.max(np.abs(normed - med_normed)) / med_normed)
    if not math.isfinite(rel_dev) or rel_dev > magnitude_rtol:
        return SentinelDecodeOutcome(
            False,
            None,
            f"non-uniform channel magnitude (max rel dev {rel_dev:.6f} > {magnitude_rtol:.6f})",
            scale,
        )

    if check_tail_parity and hidden_dim > MIN_SENTINEL_DIM:
        tail = vec[MIN_SENTINEL_DIM:]
        expected_signs = np.where(
            (np.arange(hidden_dim - MIN_SENTINEL_DIM, dtype=np.int64) & 1) == 0,
            1.0,
            -1.0,
        )
        observed_signs = np.where(tail > 0.0, 1.0, -1.0)
        if not np.array_equal(observed_signs, expected_signs):
            return SentinelDecodeOutcome(
                False, None, "tail parity pad sign mismatch (embedding mixed or non-sentinel)", scale
            )

    bits = (vec[:MIN_SENTINEL_DIM] > 0.0).astype(np.uint8)
    decoded_bytes = bytearray(8)
    for byte_idx in range(8):
        val = 0
        base = byte_idx * 8
        for bit_offset in range(8):
            val = (val << 1) | int(bits[base + bit_offset])
        decoded_bytes[byte_idx] = val

    magic = (decoded_bytes[0] << 8) | decoded_bytes[1]
    if magic != MAGIC_WORD:
        return SentinelDecodeOutcome(
            False, None, f"framing magic mismatch (got 0x{magic:04X}, expected 0x{MAGIC_WORD:04X})", scale
        )

    expected_crc = crc8_smbus(bytes(decoded_bytes[:7]))
    observed_crc = decoded_bytes[7]
    if observed_crc != expected_crc:
        return SentinelDecodeOutcome(
            False,
            None,
            f"CRC-8 mismatch (got 0x{observed_crc:02X}, expected 0x{expected_crc:02X})",
            scale,
        )

    origin = PatchOrigin(
        sample_id=decoded_bytes[2],
        image_id=decoded_bytes[3],
        t=decoded_bytes[4],
        h=decoded_bytes[5],
        w=decoded_bytes[6],
    )
    return SentinelDecodeOutcome(True, origin, "ok", scale)


def is_valid_sentinel(
    vector: NDArray[np.floating],
    *,
    magnitude_rtol: float = DEFAULT_MAGNITUDE_RTOL,
    min_amplitude: float = DEFAULT_MIN_AMPLITUDE,
) -> bool:
    """Fast boolean predicate checking if a vector is an intact pixbind sentinel."""
    return decode_patch_origin(
        vector,
        magnitude_rtol=magnitude_rtol,
        min_amplitude=min_amplitude,
    ).is_valid
