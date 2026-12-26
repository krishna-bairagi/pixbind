"""Bipolar {-1.0, +1.0} framing-magic + CRC-8 visual patch sentinel codec (scalar & vectorized).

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


def _build_crc8_table() -> NDArray[np.uint8]:
    tbl = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        crc = i
        for _ in range(8):
            crc = ((crc << 1) ^ CRC8_POLY) & 0xFF if (crc & 0x80) else (crc << 1) & 0xFF
        tbl[i] = crc
    return tbl


_CRC8_LUT: NDArray[np.uint8] = _build_crc8_table()
_BIT_WEIGHTS: NDArray[np.uint8] = np.array([128, 64, 32, 16, 8, 4, 2, 1], dtype=np.uint8)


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
        crc = int(_CRC8_LUT[crc ^ byte])
    return crc


def crc8_smbus_batch(payloads: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Vectorized CRC-8 (poly=0x07) over an (N, K) uint8 array -> (N,) uint8."""
    n = payloads.shape[0]
    crc = np.zeros(n, dtype=np.uint8)
    for col in range(payloads.shape[1]):
        crc = _CRC8_LUT[np.bitwise_xor(crc, payloads[:, col])]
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

    raw_bytes = np.frombuffer(_pack_origin_bytes(origin), dtype=np.uint8)
    bits = np.unpackbits(raw_bytes)  # length 64, MSB first
    vec = np.empty(hidden_dim, dtype=np.float32)
    vec[:MIN_SENTINEL_DIM] = np.where(bits == 1, amplitude, -amplitude)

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
    """Vectorized batch encoding of PatchOrigin coordinates into an (N, hidden_dim) array."""
    if hidden_dim < MIN_SENTINEL_DIM:
        raise ValueError(
            f"hidden_dim={hidden_dim} is below MIN_SENTINEL_DIM={MIN_SENTINEL_DIM}"
        )
    if not np.isfinite(amplitude) or amplitude <= 0.0:
        raise ValueError(f"amplitude must be finite and positive, got {amplitude}")
    n = len(origins)
    if n == 0:
        return np.empty((0, hidden_dim), dtype=dtype)

    payloads = np.empty((n, 7), dtype=np.uint8)
    payloads[:, 0] = (MAGIC_WORD >> 8) & 0xFF
    payloads[:, 1] = MAGIC_WORD & 0xFF
    for i, o in enumerate(origins):
        payloads[i, 2] = o.sample_id
        payloads[i, 3] = o.image_id
        payloads[i, 4] = o.t
        payloads[i, 5] = o.h
        payloads[i, 6] = o.w
    crcs = crc8_smbus_batch(payloads)
    full_bytes = np.concatenate([payloads, crcs[:, None]], axis=1)  # (N, 8)
    bits = np.unpackbits(full_bytes, axis=1)  # (N, 64)

    out = np.empty((n, hidden_dim), dtype=np.float32)
    amp32 = np.float32(amplitude)
    out[:, :MIN_SENTINEL_DIM] = np.where(bits == 1, amp32, -amp32)
    if hidden_dim > MIN_SENTINEL_DIM:
        tail_idx = np.arange(hidden_dim - MIN_SENTINEL_DIM, dtype=np.int64)
        out[:, MIN_SENTINEL_DIM:] = np.where((tail_idx & 1) == 0, amp32, -amp32)[None, :]
    return out.astype(dtype, copy=False)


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
    """Decode and integrity-verify a single candidate visual sentinel embedding."""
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
    decoded_bytes = np.packbits(bits)
    magic = (int(decoded_bytes[0]) << 8) | int(decoded_bytes[1])
    if magic != MAGIC_WORD:
        return SentinelDecodeOutcome(
            False, None, f"framing magic mismatch (got 0x{magic:04X}, expected 0x{MAGIC_WORD:04X})", scale
        )

    expected_crc = crc8_smbus(decoded_bytes[:7].tobytes())
    observed_crc = int(decoded_bytes[7])
    if observed_crc != expected_crc:
        return SentinelDecodeOutcome(
            False,
            None,
            f"CRC-8 mismatch (got 0x{observed_crc:02X}, expected 0x{expected_crc:02X})",
            scale,
        )

    origin = PatchOrigin(
        sample_id=int(decoded_bytes[2]),
        image_id=int(decoded_bytes[3]),
        t=int(decoded_bytes[4]),
        h=int(decoded_bytes[5]),
        w=int(decoded_bytes[6]),
    )
    return SentinelDecodeOutcome(True, origin, "ok", scale)


def decode_patch_origins_batch(
    vectors: NDArray[np.floating],
    *,
    magnitude_rtol: float = DEFAULT_MAGNITUDE_RTOL,
    min_amplitude: float = DEFAULT_MIN_AMPLITUDE,
    check_tail_parity: bool = True,
) -> tuple[NDArray[np.bool_], NDArray[np.uint8]]:
    """Vectorized high-throughput batch sentinel decoder for `(N, D)` embedding matrices.

    Returns:
        `(valid_mask, coords_u8)` where:
          - `valid_mask` has shape `(N,)`, dtype `bool` — bit-for-bit identical to
            `decode_patch_origin(vectors[i]).is_valid`.
          - `coords_u8` has shape `(N, 5)`, dtype `uint8` holding `(sample_id, image_id, t, h, w)`
            for every row where `valid_mask[i]` is True (0 otherwise).

    Capable of scanning 65,536+ tokens in milliseconds on CPU!
    """
    if not math.isfinite(magnitude_rtol) or not (0.0 <= magnitude_rtol < 1.0):
        raise ValueError(
            f"magnitude_rtol must be finite and in [0.0, 1.0), got {magnitude_rtol}"
        )
    if not math.isfinite(min_amplitude) or min_amplitude <= 0.0:
        raise ValueError(
            f"min_amplitude must be finite and positive, got {min_amplitude}"
        )

    raw = np.asarray(vectors)
    if raw.ndim != 2:
        raise ValueError(f"vectors must be 2D (N, D), got shape {raw.shape}")
    if not np.issubdtype(raw.dtype, np.floating):
        raise ValueError(f"vectors must have real floating-point dtype, got {raw.dtype}")

    n, hidden_dim = raw.shape
    valid = np.zeros(n, dtype=np.bool_)
    coords = np.zeros((n, 5), dtype=np.uint8)
    if n == 0 or hidden_dim < MIN_SENTINEL_DIM:
        return valid, coords

    # Fast Stage 1: check leading 16-bit framing magic sign pattern FIRST!
    # Eliminates >99.998% of non-sentinel text embeddings in O(N * 16) before float64 casting!
    magic_bytes = np.array([(MAGIC_WORD >> 8) & 0xFF, MAGIC_WORD & 0xFF], dtype=np.uint8)
    magic_bits = np.unpackbits(magic_bytes) == 1  # (16,) bool
    prefix = raw[:, :16]
    magic_match = np.all((prefix > 0.0) == magic_bits[None, :], axis=1) & np.all(
        prefix != 0.0, axis=1
    )
    cand_indices = np.flatnonzero(magic_match)
    if cand_indices.size == 0:
        return valid, coords

    # Stage 2: chunked overflow-safe magnitude, tail parity, and CRC-8 check so peak RAM stays
    # strictly bounded even for 65,536+ all-sentinel tokens at D=4096.
    tail_expected = (
        (np.arange(hidden_dim - MIN_SENTINEL_DIM, dtype=np.int64) & 1) == 0
        if (check_tail_parity and hidden_dim > MIN_SENTINEL_DIM)
        else None
    )
    chunk_rows = max(1, (1 << 22) // hidden_dim)
    for start_idx in range(0, int(cand_indices.size), chunk_rows):
        ci = cand_indices[start_idx : start_idx + chunk_rows]
        sub = raw[ci].astype(np.float64, copy=False)
        finite_ok = np.all(np.isfinite(sub), axis=1)
        abs_sub = np.abs(sub)
        min_abs = np.min(abs_sub, axis=1)
        max_abs = np.max(abs_sub, axis=1)
        nonzero_ok = finite_ok & (min_abs > 0.0) & (max_abs > 0.0)

        safe_max = np.where(nonzero_ok, max_abs, 1.0)
        normed = abs_sub / safe_max[:, None]
        med_normed = np.median(normed, axis=1)
        scales = med_normed * safe_max
        scale_ok = nonzero_ok & np.isfinite(scales) & (scales >= min_amplitude) & (med_normed > 0.0)

        safe_med = np.where(scale_ok, med_normed, 1.0)
        rel_dev = np.max(np.abs(normed - safe_med[:, None]), axis=1) / safe_med
        mag_ok = scale_ok & np.isfinite(rel_dev) & (rel_dev <= magnitude_rtol)

        if tail_expected is not None:
            tail_ok = np.all((sub[:, MIN_SENTINEL_DIM:] > 0.0) == tail_expected[None, :], axis=1)
            mag_ok = mag_ok & tail_ok

        surv_local = np.flatnonzero(mag_ok)
        if surv_local.size == 0:
            continue

        surv_bits = (sub[surv_local, :MIN_SENTINEL_DIM] > 0.0).astype(np.uint8)
        packed = np.packbits(surv_bits, axis=1)  # (M, 8)
        exp_crc = crc8_smbus_batch(packed[:, :7])
        crc_ok = packed[:, 7] == exp_crc

        final_global = ci[surv_local[crc_ok]]
        valid[final_global] = True
        coords[final_global] = packed[crc_ok, 2:7]
    return valid, coords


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
