"""Bipolar {-1, +1} CRC-8 visual sentinel codec."""

from pixbind.sentinel.codec import (
    CRC8_POLY,
    DEFAULT_MAGNITUDE_RTOL,
    DEFAULT_MIN_AMPLITUDE,
    MAGIC_WORD,
    MIN_SENTINEL_DIM,
    SentinelDecodeOutcome,
    cast_bfloat16_sim,
    crc8_smbus,
    decode_patch_origin,
    encode_patch_origin,
    encode_patch_origins,
    is_valid_sentinel,
)

__all__ = [
    "CRC8_POLY",
    "DEFAULT_MAGNITUDE_RTOL",
    "DEFAULT_MIN_AMPLITUDE",
    "MAGIC_WORD",
    "MIN_SENTINEL_DIM",
    "SentinelDecodeOutcome",
    "cast_bfloat16_sim",
    "crc8_smbus",
    "decode_patch_origin",
    "encode_patch_origin",
    "encode_patch_origins",
    "is_valid_sentinel",
]
