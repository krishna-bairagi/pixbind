"""Tests for bipolar {-1, +1} CRC-8 visual sentinel codec (FP32, FP16, BF16, embed_scale)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pixbind.models import PatchOrigin
from pixbind.sentinel.codec import (
    MIN_SENTINEL_DIM,
    cast_bfloat16_sim,
    decode_patch_origin,
    encode_patch_origin,
)


@given(
    sample_id=st.integers(min_value=0, max_value=255),
    image_id=st.integers(min_value=0, max_value=255),
    t=st.integers(min_value=0, max_value=255),
    h=st.integers(min_value=0, max_value=255),
    w=st.integers(min_value=0, max_value=255),
    hidden_dim=st.sampled_from([64, 96, 128, 256]),
    scale=st.floats(min_value=0.05, max_value=128.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=80, deadline=None)
def test_bipolar_roundtrip_fp32_fp16_bf16_scaled(
    sample_id: int,
    image_id: int,
    t: int,
    h: int,
    w: int,
    hidden_dim: int,
    scale: float,
) -> None:
    origin = PatchOrigin(sample_id=sample_id, image_id=image_id, t=t, h=h, w=w)
    vec = encode_patch_origin(origin, hidden_dim, amplitude=1.0, dtype=np.float32)

    for variant in (
        vec,
        (vec * scale).astype(np.float32),
        (vec * scale).astype(np.float16),
        cast_bfloat16_sim(vec * scale),
    ):
        outcome = decode_patch_origin(variant)
        assert outcome.is_valid, f"Failed decode: {outcome.reason}"
        assert outcome.origin == origin


def test_real_torch_bfloat16_and_sqrt_d_invariance() -> None:
    torch = pytest.importorskip("torch")
    origin = PatchOrigin(sample_id=42, image_id=17, t=3, h=19, w=23)
    vec = encode_patch_origin(origin, 128, dtype=np.float32)
    t_bf16 = (torch.from_numpy(vec) * float(np.sqrt(128.0))).to(dtype=torch.bfloat16)
    outcome = decode_patch_origin(t_bf16.to(dtype=torch.float32).numpy())
    assert outcome.is_valid
    assert outcome.origin == origin


def test_single_bit_flip_detected_by_magic_or_crc8() -> None:
    origin = PatchOrigin(sample_id=5, image_id=9, t=1, h=2, w=3)
    vec = encode_patch_origin(origin, 96, dtype=np.float32)
    for bit_idx in range(96):
        corrupted = vec.copy()
        corrupted[bit_idx] *= -1.0
        outcome = decode_patch_origin(corrupted)
        assert not outcome.is_valid, f"Bit flip at channel {bit_idx} was not caught!"


def test_linear_mixing_and_short_dim_rejected() -> None:
    origin = PatchOrigin(sample_id=1, image_id=2, t=0, h=4, w=5)
    vec = encode_patch_origin(origin, 128, dtype=np.float32)
    rng = np.random.default_rng(7)
    mixed = vec @ rng.normal(0.0, 0.3, size=(128, 128)).astype(np.float32)
    assert not decode_patch_origin(mixed).is_valid

    short = np.ones(MIN_SENTINEL_DIM - 1, dtype=np.float32)
    assert not decode_patch_origin(short).is_valid
    with pytest.raises(ValueError, match="MIN_SENTINEL_DIM"):
        encode_patch_origin(origin, MIN_SENTINEL_DIM - 1)
