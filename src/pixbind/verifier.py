"""Unified verification entry point composing Engine 1 (Provenance) and Engine 2 (3D M-RoPE)."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from pixbind.models import (
    EpistemicVerdict,
    MRoPEResult,
    MultimodalManifest,
    PixBindCause,
    ProvenanceResult,
    VerificationReport,
)
from pixbind.mrope.lattice import verify_mrope_positions
from pixbind.provenance.verifier import verify_visual_provenance
from pixbind.sentinel.codec import DEFAULT_MAGNITUDE_RTOL


def compose_verdicts(verdicts: list[EpistemicVerdict]) -> EpistemicVerdict:
    """Strict epistemic precedence: UNSAFE > UNKNOWN > SAFE."""
    if EpistemicVerdict.UNSAFE in verdicts:
        return EpistemicVerdict.UNSAFE
    if EpistemicVerdict.UNKNOWN in verdicts:
        return EpistemicVerdict.UNKNOWN
    return EpistemicVerdict.SAFE


def verify_multimodal_binding(
    manifest: MultimodalManifest,
    input_ids: NDArray[Any],
    *,
    inputs_embeds: NDArray[Any] | None = None,
    position_ids: NDArray[Any] | None = None,
    attention_mask: NDArray[Any] | None = None,
    text_embeds: NDArray[Any] | None = None,
    continuation_offset: int | None = None,
    full_input_ids: NDArray[Any] | None = None,
    full_attention_mask: NDArray[Any] | None = None,
    full_manifest: MultimodalManifest | None = None,
    magnitude_rtol: float = DEFAULT_MAGNITUDE_RTOL,
    check_text_bleed: bool = True,
    require_contiguous_blocks: bool = True,
    metadata: dict[str, str | int | float | bool] | None = None,
) -> VerificationReport:
    """Run Engine 1 (Visual Provenance), Engine 2 (3D M-RoPE Lattice), or both.

    At least one of `inputs_embeds` or `position_ids` must be provided.
    """
    if inputs_embeds is None and position_ids is None:
        raise ValueError("At least one of inputs_embeds or position_ids must be provided.")

    prov_res: ProvenanceResult | None = None
    mrope_res: MRoPEResult | None = None
    verdicts: list[EpistemicVerdict] = []
    causes: set[PixBindCause] = set()
    summaries: list[str] = []

    if inputs_embeds is not None:
        prov_res = verify_visual_provenance(
            manifest,
            input_ids,
            inputs_embeds,
            attention_mask=attention_mask,
            text_embeds=text_embeds,
            magnitude_rtol=magnitude_rtol,
            check_text_bleed=check_text_bleed,
            require_contiguous_blocks=require_contiguous_blocks,
        )
        verdicts.append(prov_res.verdict)
        causes.update(prov_res.causes)
        summaries.append(f"[Provenance] {prov_res.summary}")

    if position_ids is not None:
        mrope_res = verify_mrope_positions(
            manifest,
            input_ids,
            position_ids,
            attention_mask=attention_mask,
            continuation_offset=continuation_offset,
            full_input_ids=full_input_ids,
            full_attention_mask=full_attention_mask,
            full_manifest=full_manifest,
        )
        verdicts.append(mrope_res.verdict)
        causes.update(mrope_res.causes)
        summaries.append(f"[M-RoPE] {mrope_res.summary}")

    overall = compose_verdicts(verdicts)
    return VerificationReport(
        verdict=overall,
        causes=sorted(causes, key=lambda c: c.value),
        provenance=prov_res,
        mrope=mrope_res,
        metadata=dict(metadata) if metadata else {},
        summary=" | ".join(summaries),
    )


def _safe_text_token(candidate: int, reserved: set[int]) -> int:
    tok = candidate
    while tok in reserved:
        tok += 1
    return tok


def build_multimodal_sequence(
    manifest: MultimodalManifest,
    *,
    prefix_text_tokens: int = 2,
    inter_image_text_tokens: int = 2,
    suffix_text_tokens: int = 2,
    left_pad_lengths: list[int] | None = None,
    text_token_base: int = 10,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Deterministically build (input_ids, attention_mask) for a MultimodalManifest.

    Guarantees generated text token IDs never collide with reserved image/video/pad IDs.
    """
    if prefix_text_tokens < 0 or inter_image_text_tokens < 0 or suffix_text_tokens < 0:
        raise ValueError("Text token counts must be non-negative.")

    reserved = {manifest.image_token_id, manifest.video_token_id, manifest.pad_token_id}
    rows: list[list[int]] = []
    for s_idx, sample in enumerate(manifest.samples):
        seq: list[int] = [
            _safe_text_token(text_token_base + ((s_idx * 7 + i) % 100), reserved)
            for i in range(prefix_text_tokens)
        ]
        for i_idx, img in enumerate(sample.images):
            tok_id = (
                manifest.video_token_id
                if img.modality.value == "video"
                else manifest.image_token_id
            )
            seq.extend([tok_id] * img.merged_token_count)
            if i_idx + 1 < len(sample.images):
                seq.extend(
                    [
                        _safe_text_token(text_token_base + 50 + (k % 40), reserved)
                        for k in range(inter_image_text_tokens)
                    ]
                )
        seq.extend(
            [
                _safe_text_token(text_token_base + 100 + (k % 40), reserved)
                for k in range(suffix_text_tokens)
            ]
        )
        rows.append(seq)

    max_len = max((len(r) for r in rows), default=0)
    if left_pad_lengths is not None:
        if len(left_pad_lengths) != len(rows):
            raise ValueError("left_pad_lengths must match manifest.batch_size")
        if any(p < 0 for p in left_pad_lengths):
            raise ValueError("left_pad_lengths must be non-negative")
        total_len = max((len(r) + p for r, p in zip(rows, left_pad_lengths, strict=True)), default=0)
    else:
        total_len = max_len

    bsz = len(rows)
    input_ids = np.full((bsz, total_len), manifest.pad_token_id, dtype=np.int64)
    attention_mask = np.zeros((bsz, total_len), dtype=np.int64)

    for b, row in enumerate(rows):
        if left_pad_lengths is not None:
            pad_left = left_pad_lengths[b]
            end = pad_left + len(row)
            input_ids[b, pad_left:end] = row
            attention_mask[b, pad_left:end] = 1
        else:
            pad_left = total_len - len(row)
            input_ids[b, pad_left:] = row
            attention_mask[b, pad_left:] = 1

    return input_ids, attention_mask
