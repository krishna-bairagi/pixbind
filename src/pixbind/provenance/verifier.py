"""Engine 1: Universal visual-feature slot provenance verifier.

Works for ANY Vision-Language Model (1D-RoPE LLaVA/Gemma3/SmolVLM as well as
3D M-RoPE Qwen2/2.5/3-VL). Independent of positional encoding!

Core guarantees:
  1. Strict modality separation: IMAGE (`image_token_id`) and VIDEO (`video_token_id`)
     tokens are never conflated; stray video tokens in image/text-only prompts fail.
  2. Structural checks (placeholder counts, modality matching, padded-visual tokens,
     contiguous-block policy) run independently of sentinel decoding so provable UNSAFE
     bugs are NEVER masked by UNKNOWN (`D < 64` or coordinate range overflow).
  3. Row-level provenance classification distinguishes:
     - `BEAM_IMAGE_GROUP_CORRUPTED` (per-image beam repeat scrambling `[A, B]` -> `[A, A]/[B, B]`)
     - `SLOT_ROW_CLONED` (single patch origin cloned across slots, even under beams!)
     - `CROSS_SAMPLE_BLEED` (wrong `sample_id`)
     - `MULTI_IMAGE_SWAP` (wrong `image_id` within same sample)
     - `SPATIAL_GRID_TRANSPOSED` (actual `(h, w) == (w, h)` transpose inside image)
     - `PATCH_ORDER_MISMATCH` (other same-image coordinate permutation)
     - `VISUAL_SLOT_UNSCATTERED` (slot equals untouched pre-scatter `text_embeds`, when supplied)
     - `VISUAL_TEXT_BLEED` (valid visual sentinel leaked into a non-visual text slot)
     - `UNMODELED_EMBEDDING_MIXING` (`UNKNOWN` when sentinel fails CRC-8/uniform-magnitude)
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pixbind.models import (
    EpistemicVerdict,
    ImageGridSpec,
    Modality,
    MultimodalManifest,
    PatchOrigin,
    PixBindCause,
    ProvenanceResult,
    ProvenanceSlotFinding,
    SampleManifest,
)
from pixbind.sentinel.codec import (
    DEFAULT_MAGNITUDE_RTOL,
    MIN_SENTINEL_DIM,
    decode_patch_origin,
    decode_patch_origins_batch,
    encode_patch_origins,
)

MAX_REPORTED_FINDINGS: int = 64

UNKNOWN_PROVENANCE_CAUSES: frozenset[PixBindCause] = frozenset(
    {
        PixBindCause.INSUFFICIENT_SENTINEL_DIM,
        PixBindCause.UNMODELED_EMBEDDING_MIXING,
        PixBindCause.MANIFEST_RANGE_EXCEEDED,
        PixBindCause.MANIFEST_INVALID,
        PixBindCause.EMPTY_ACTIVE_SEQUENCE,
    }
)


class ManifestGeometryError(ValueError):
    """Raised when ImageGridSpec geometry is invalid (e.g. grid_h not divisible by merge size)."""


class SentinelRangeError(ValueError):
    """Raised when a patch coordinate exceeds the 8-bit [0..255] sentinel capacity."""


def validate_integer_array(arr: NDArray[Any], name: str, ndim: int) -> NDArray[np.int64]:
    """Validate that an array has integer dtype (not bool/float/str) and exact rank."""
    a = np.asarray(arr)
    if a.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {a.shape}")
    if not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f"{name} must have integer dtype, got {a.dtype}")
    if np.issubdtype(a.dtype, np.unsignedinteger) and a.size > 0 and int(np.max(a)) > np.iinfo(np.int64).max:
        raise ValueError(f"{name} contains unsigned integer exceeding INT64_MAX")
    return a.astype(np.int64, copy=False)


def validate_binary_mask(
    mask: NDArray[Any],
    expected_shape: tuple[int, int],
    name: str = "attention_mask",
) -> NDArray[np.bool_]:
    """Validate an attention mask has exact shape and strictly binary {0, 1} / bool values."""
    m = np.asarray(mask)
    if m.shape != expected_shape:
        raise ValueError(f"{name} shape {m.shape} != expected {expected_shape}")
    if m.dtype == np.bool_:
        return m
    if not np.issubdtype(m.dtype, np.integer):
        raise ValueError(
            f"{name} must have bool or integer dtype with values in {{0, 1}}, got {m.dtype}"
        )
    if m.size > 0:
        uniq = np.unique(m)
        if not np.all((uniq == 0) | (uniq == 1)):
            raise ValueError(f"{name} must contain only 0 and 1, got {uniq.tolist()}")
    return np.asarray(m != 0, dtype=np.bool_)


def validate_floating_embeds(arr: NDArray[Any], name: str = "inputs_embeds") -> NDArray[np.floating]:
    """Validate embeddings are 3D real floating-point (rejecting int, complex, object, str)."""
    e = np.asarray(arr)
    if e.ndim != 3:
        raise ValueError(f"{name} must be 3D (B, S, D), got shape {e.shape}")
    if not np.issubdtype(e.dtype, np.floating):
        raise ValueError(f"{name} must have real floating-point dtype, got {e.dtype}")
    return e


def expected_origins_for_image(sample_id: int, spec: ImageGridSpec) -> list[PatchOrigin]:
    """Generate the exact row-major (t, h, w) merged patch origins for one image/video."""
    try:
        t_len = spec.merged_t
        h_len = spec.merged_h
        w_len = spec.merged_w
    except ValueError as exc:
        raise ManifestGeometryError(str(exc)) from exc

    if max(sample_id, spec.image_id, t_len - 1, h_len - 1, w_len - 1) > 255:
        raise SentinelRangeError(
            "Coordinate exceeds 8-bit sentinel capacity (max 255): "
            f"sample={sample_id}, image={spec.image_id}, grid=({t_len},{h_len},{w_len})"
        )
    return [
        PatchOrigin(sample_id=sample_id, image_id=spec.image_id, t=t, h=h, w=w)
        for t in range(t_len)
        for h in range(h_len)
        for w in range(w_len)
    ]


def expected_origins_for_sample(sample: SampleManifest) -> list[PatchOrigin]:
    """Generate expected visual patch origins in sequence order for one sample."""
    out: list[PatchOrigin] = []
    for img in sample.images:
        out.extend(expected_origins_for_image(sample.sample_id, img))
    return out


def expected_modalities_for_sample(sample: SampleManifest) -> list[Modality]:
    """Generate expected per-slot modality (IMAGE vs VIDEO) for one sample."""
    out: list[Modality] = []
    for img in sample.images:
        try:
            count = img.merged_token_count
        except ValueError as exc:
            raise ManifestGeometryError(str(exc)) from exc
        out.extend([img.modality] * count)
    return out


def build_sentinel_stream(
    manifest: MultimodalManifest,
    hidden_dim: int,
    *,
    amplitude: float = 1.0,
    dtype: np.dtype[np.floating] | type[np.floating] = np.float32,
) -> NDArray[np.floating]:
    """Build the flat (total_visual_tokens, hidden_dim) sentinel tensor for a manifest."""
    origins: list[PatchOrigin] = []
    for sample in manifest.samples:
        origins.extend(expected_origins_for_sample(sample))
    return encode_patch_origins(origins, hidden_dim, amplitude=amplitude, dtype=dtype)


def expand_manifest_for_beams(
    manifest: MultimodalManifest,
    num_beams: int,
) -> MultimodalManifest:
    """Reference beam expansion of a MultimodalManifest (preserves each sample's image group)."""
    if num_beams < 1:
        raise ValueError(f"num_beams must be >= 1, got {num_beams}")
    if num_beams == 1:
        return manifest
    expanded_samples: list[SampleManifest] = []
    for orig_idx, sample in enumerate(manifest.samples):
        for beam_idx in range(num_beams):
            expanded_samples.append(
                SampleManifest(
                    sample_id=sample.sample_id,
                    images=list(sample.images),
                    beam_group_id=orig_idx,
                    beam_index=beam_idx,
                )
            )
    return MultimodalManifest(
        samples=expanded_samples,
        image_token_id=manifest.image_token_id,
        video_token_id=manifest.video_token_id,
        pad_token_id=manifest.pad_token_id,
        num_beams=num_beams,
        spatial_merge_size=manifest.spatial_merge_size,
    )


def expand_visual_features_for_beams(
    manifest: MultimodalManifest,
    visual_embeds: NDArray[np.floating],
    num_beams: int,
    *,
    buggy_per_image_repeat: bool = False,
) -> NDArray[np.floating]:
    """Expand packed visual features for beam search.

    - Correct (`buggy_per_image_repeat=False`): repeats each sample's full multi-image slice
      `[A, B]` -> `[A, B, A, B]`.
    - Buggy (`buggy_per_image_repeat=True`): reproduces `transformers#49274` by calling
      per-image `repeat_interleave`, turning `[A, B]` -> `[A, A, B, B]` so beam 0 receives
      `[A, A]` and beam 1 receives `[B, B]`.
    """
    if num_beams < 1:
        raise ValueError(f"num_beams must be >= 1, got {num_beams}")
    if num_beams == 1:
        return np.array(visual_embeds, copy=True)

    chunks: list[NDArray[np.floating]] = []
    offset = 0
    if not buggy_per_image_repeat:
        for sample in manifest.samples:
            n_tok = sample.total_visual_tokens
            sample_slice = visual_embeds[offset : offset + n_tok]
            offset += n_tok
            for _ in range(num_beams):
                chunks.append(sample_slice)
    else:
        for sample in manifest.samples:
            for img in sample.images:
                n_tok = img.merged_token_count
                img_slice = visual_embeds[offset : offset + n_tok]
                offset += n_tok
                for _ in range(num_beams):
                    chunks.append(img_slice)

    if offset != visual_embeds.shape[0]:
        raise ValueError(
            f"visual_embeds rows ({visual_embeds.shape[0]}) != manifest total tokens ({offset})"
        )
    if not chunks:
        return np.empty((0, visual_embeds.shape[1]), dtype=visual_embeds.dtype)
    return np.concatenate(chunks, axis=0)


def scatter_visual_embeds(
    input_ids: NDArray[np.integer],
    text_embeds: NDArray[np.floating],
    visual_embeds: NDArray[np.floating],
    *,
    image_token_id: int = 151,
    video_token_id: int = 152,
    buggy_non_bool_row0_clone: bool = False,
) -> NDArray[np.floating]:
    """Scatter flat visual embeddings into placeholder slots of text_embeds.

    When `buggy_non_bool_row0_clone=True`, simulates row-0 cloning where every placeholder
    slot receives row 0 of `visual_embeds` instead of sequential patches.
    """
    out = np.array(text_embeds, copy=True)
    mask = (input_ids == image_token_id) | (input_ids == video_token_id)
    n_slots = int(np.sum(mask))
    if n_slots != visual_embeds.shape[0]:
        raise ValueError(
            f"placeholder slot count ({n_slots}) != visual_embeds rows ({visual_embeds.shape[0]})"
        )
    if n_slots == 0:
        return out
    if buggy_non_bool_row0_clone:
        out[mask] = visual_embeds[0]
    else:
        out[mask] = visual_embeds
    return out


def _token_modality_map(
    input_ids: NDArray[np.int64],
    manifest: MultimodalManifest,
) -> NDArray[np.int8]:
    """Map every token ID to 0=TEXT, 1=IMAGE, 2=VIDEO (always recognizes both reserved IDs)."""
    mod = np.zeros(input_ids.shape, dtype=np.int8)
    mod[input_ids == manifest.image_token_id] = 1
    mod[input_ids == manifest.video_token_id] = 2
    return mod


def _classify_row_mismatches(
    expected_origins: list[PatchOrigin],
    observed_list: list[PatchOrigin | None],
    is_beam_expanded: bool,
) -> dict[int, PixBindCause]:
    """Classify decoded provenance mismatches with row-level context.

    Priority order:
      1. Cross-sample bleed whenever `observed.sample_id != expected.sample_id`.
      2. Row cloning when a single exact `(s, i, t, h, w)` tuple dominates repeated slots
         (>= 2 identical coordinates within a single expected image, or one tuple covering
         >= 50% of decoded visual slots when > 1 visual slot exists).
      3. Beam image-group corruption when `is_beam_expanded`, the sample has >= 2 distinct
         expected images, observed image diversity collapsed (< expected distinct images),
         AND observed slots preserve valid per-image patch progression (not row-cloned).
      4. Multi-image swap when `observed.image_id != expected.image_id`.
      5. Spatial grid transpose ONLY when `(obs.t, obs.h, obs.w) == (exp.t, exp.w, exp.h)`
         for non-diagonal patches (`exp.h != exp.w`) across the mismatched image.
      6. Otherwise `PATCH_ORDER_MISMATCH`.
    """
    n = min(len(expected_origins), len(observed_list))
    valid_pairs: list[tuple[int, PatchOrigin, PatchOrigin]] = []
    for idx in range(n):
        obs = observed_list[idx]
        if obs is not None:
            valid_pairs.append((idx, expected_origins[idx], obs))

    if not valid_pairs:
        return {}

    obs_tuple_counts = Counter(obs.as_tuple() for _, _, obs in valid_pairs)

    # Check intra-image coordinate cloning: within any single expected image block,
    # does the exact same observed patch tuple repeat >= 2 times?
    # True for row-0 cloning even under beams ([A0,A0,A0,A0]), FALSE for beam image-group
    # duplication ([A0,A1,A0,A1] or 1-patch [A0,A0]/[B0,B0]).
    by_expected_img: dict[int, list[tuple[int, int, int, int, int]]] = {}
    for _, exp, obs in valid_pairs:
        by_expected_img.setdefault(exp.image_id, []).append(obs.as_tuple())
    is_intra_image_clone = any(
        len(coords) > len(set(coords)) for coords in by_expected_img.values()
    )

    expected_img_ids = {exp.image_id for _, exp, _ in valid_pairs}
    observed_img_ids = {obs.image_id for _, _, obs in valid_pairs}
    is_beam_group_collapsed = (
        is_beam_expanded
        and len(expected_img_ids) > 1
        and len(observed_img_ids) < len(expected_img_ids)
        and not is_intra_image_clone
    )

    # Check per-image H/W transpose signature: every mismatched slot in an image satisfies
    # (obs.t == exp.t and obs.h == exp.w and obs.w == exp.h)
    same_img_mismatches: dict[int, list[tuple[PatchOrigin, PatchOrigin]]] = {}
    for _, exp, obs in valid_pairs:
        if obs != exp and obs.sample_id == exp.sample_id and obs.image_id == exp.image_id:
            same_img_mismatches.setdefault(exp.image_id, []).append((exp, obs))

    transposed_images: set[int] = set()
    for img_id, pairs in same_img_mismatches.items():
        if pairs and all(
            obs.t == exp.t and obs.h == exp.w and obs.w == exp.h for exp, obs in pairs
        ):
            transposed_images.add(img_id)

    causes_by_idx: dict[int, PixBindCause] = {}
    for idx, exp, obs in valid_pairs:
        if obs == exp:
            continue
        if obs.sample_id != exp.sample_id:
            causes_by_idx[idx] = PixBindCause.CROSS_SAMPLE_BLEED
        elif is_intra_image_clone and obs_tuple_counts[obs.as_tuple()] > 1:
            causes_by_idx[idx] = PixBindCause.SLOT_ROW_CLONED
        elif is_beam_group_collapsed and obs.image_id != exp.image_id:
            causes_by_idx[idx] = PixBindCause.BEAM_IMAGE_GROUP_CORRUPTED
        elif obs_tuple_counts[obs.as_tuple()] > 1 and not is_beam_group_collapsed:
            causes_by_idx[idx] = PixBindCause.SLOT_ROW_CLONED
        elif obs.image_id != exp.image_id:
            causes_by_idx[idx] = PixBindCause.MULTI_IMAGE_SWAP
        elif exp.image_id in transposed_images:
            causes_by_idx[idx] = PixBindCause.SPATIAL_GRID_TRANSPOSED
        else:
            causes_by_idx[idx] = PixBindCause.PATCH_ORDER_MISMATCH

    return causes_by_idx


def verify_visual_provenance(
    manifest: MultimodalManifest,
    input_ids: NDArray[Any],
    inputs_embeds: NDArray[Any],
    *,
    attention_mask: NDArray[Any] | None = None,
    text_embeds: NDArray[Any] | None = None,
    magnitude_rtol: float = DEFAULT_MAGNITUDE_RTOL,
    check_text_bleed: bool = True,
    require_contiguous_blocks: bool = True,
) -> ProvenanceResult:
    """Engine 1: Verify exact visual-feature slot provenance on post-scatter inputs_embeds.

    Args:
        manifest: Batch manifest (already matching batch size B of `input_ids`).
        input_ids: Integer token IDs of shape (B, S).
        inputs_embeds: Post-scatter real floating-point embeddings of shape (B, S, D).
        attention_mask: Optional (B, S) binary mask (1=active, 0=padding).
        text_embeds: Optional pre-scatter (B, S, D) text embeddings; when supplied, allows
            distinguishing `VISUAL_SLOT_UNSCATTERED` (UNSAFE) from `UNMODELED_EMBEDDING_MIXING`
            (UNKNOWN).
        magnitude_rtol: Relative tolerance for uniform sentinel channel magnitude (in [0, 1)).
        check_text_bleed: If True, verify non-visual text slots do NOT contain valid sentinels.
        require_contiguous_blocks: If True, verify each visual block appears as a contiguous
            run of active tokens (Qwen/LLaVA standard). Set False for interleaved architectures.
    """
    ids = validate_integer_array(input_ids, "input_ids", ndim=2)
    embeds = validate_floating_embeds(inputs_embeds, "inputs_embeds")
    bsz, seq_len = ids.shape
    if embeds.shape[0] != bsz or embeds.shape[1] != seq_len:
        raise ValueError(
            f"inputs_embeds shape {embeds.shape[:2]} != input_ids shape {(bsz, seq_len)}"
        )
    if bsz != manifest.batch_size:
        raise ValueError(
            f"manifest.batch_size={manifest.batch_size} != input_ids batch size {bsz}"
        )

    pre_text: NDArray[np.floating] | None = None
    if text_embeds is not None:
        pre_text = validate_floating_embeds(text_embeds, "text_embeds")
        if pre_text.shape != embeds.shape:
            raise ValueError(
                f"text_embeds shape {pre_text.shape} != inputs_embeds shape {embeds.shape}"
            )

    if attention_mask is not None:
        active_mask = validate_binary_mask(attention_mask, (bsz, seq_len), "attention_mask")
    else:
        active_mask = np.ones((bsz, seq_len), dtype=np.bool_)

    hidden_dim = int(embeds.shape[2])
    mod_map = _token_modality_map(ids, manifest)
    visual_mask = mod_map != 0

    unsafe_findings: list[ProvenanceSlotFinding] = []
    unknown_findings: list[ProvenanceSlotFinding] = []
    causes_seen: set[PixBindCause] = set()
    total_visual_checked = 0
    total_text_checked = 0
    total_active_tokens = 0
    mismatched_slots = 0
    corrupted_sentinel_slots = 0

    def _add_finding(finding: ProvenanceSlotFinding) -> None:
        if finding.cause in UNKNOWN_PROVENANCE_CAUSES:
            if len(unknown_findings) < MAX_REPORTED_FINDINGS:
                unknown_findings.append(finding)
        elif len(unsafe_findings) < MAX_REPORTED_FINDINGS:
            unsafe_findings.append(finding)

    can_decode_sentinels = hidden_dim >= MIN_SENTINEL_DIM
    if not can_decode_sentinels:
        causes_seen.add(PixBindCause.INSUFFICIENT_SENTINEL_DIM)

    is_beam_expanded = manifest.num_beams > 1 or any(
        s.beam_group_id is not None for s in manifest.samples
    )

    for b in range(bsz):
        sample = manifest.samples[b]
        active_indices = np.flatnonzero(active_mask[b])
        total_active_tokens += int(active_indices.size)

        # Structural check 0: visual placeholder inside masked-out padding
        padded_vis_positions = np.flatnonzero(visual_mask[b] & (~active_mask[b])).tolist()
        if padded_vis_positions:
            causes_seen.add(PixBindCause.VISUAL_COUNT_MISMATCH)
            mismatched_slots += len(padded_vis_positions)
            _add_finding(
                ProvenanceSlotFinding(
                    batch_row=b,
                    seq_pos=int(padded_vis_positions[0]),
                    cause=PixBindCause.VISUAL_COUNT_MISMATCH,
                    detail=(
                        f"Found {len(padded_vis_positions)} visual placeholder token(s) "
                        "inside masked-out padding positions."
                    ),
                )
            )

        # Validate per-row manifest geometry vs sentinel coordinate capacity separately
        try:
            expected_modalities = expected_modalities_for_sample(sample)
        except ManifestGeometryError as exc:
            causes_seen.add(PixBindCause.MANIFEST_INVALID)
            _add_finding(
                ProvenanceSlotFinding(
                    batch_row=b,
                    seq_pos=0,
                    cause=PixBindCause.MANIFEST_INVALID,
                    detail=str(exc),
                )
            )
            continue

        vis_positions = np.flatnonzero(visual_mask[b] & active_mask[b]).tolist()
        total_visual_checked += len(vis_positions)

        # Structural check 1: exact active visual token count
        if len(vis_positions) != len(expected_modalities):
            causes_seen.add(PixBindCause.VISUAL_COUNT_MISMATCH)
            mismatched_slots += abs(len(vis_positions) - len(expected_modalities))
            _add_finding(
                ProvenanceSlotFinding(
                    batch_row=b,
                    seq_pos=int(vis_positions[0]) if vis_positions else 0,
                    cause=PixBindCause.VISUAL_COUNT_MISMATCH,
                    detail=(
                        f"Sample row {b} (sample_id={sample.sample_id}) has "
                        f"{len(vis_positions)} active visual placeholder slots, "
                        f"expected {len(expected_modalities)} from manifest."
                    ),
                )
            )

        # Structural check 2: per-slot modality (IMAGE vs VIDEO) must match manifest
        n_mod_cmp = min(len(vis_positions), len(expected_modalities))
        for idx in range(n_mod_cmp):
            pos = int(vis_positions[idx])
            obs_mod = Modality.IMAGE if mod_map[b, pos] == 1 else Modality.VIDEO
            exp_mod = expected_modalities[idx]
            if obs_mod != exp_mod:
                causes_seen.add(PixBindCause.VISUAL_MODALITY_MISMATCH)
                mismatched_slots += 1
                _add_finding(
                    ProvenanceSlotFinding(
                        batch_row=b,
                        seq_pos=pos,
                        cause=PixBindCause.VISUAL_MODALITY_MISMATCH,
                        detail=(
                            f"Visual slot (row={b}, pos={pos}) has {obs_mod.value} placeholder "
                            f"token, expected {exp_mod.value}."
                        ),
                    )
                )

        # Structural check 3: contiguous visual blocks (catches split/interrupted blocks)
        if require_contiguous_blocks and len(vis_positions) == len(expected_modalities) and sample.images:
            active_pos_to_rank = {int(p): r for r, p in enumerate(active_indices.tolist())}
            cursor = 0
            for img in sample.images:
                n_tok = img.merged_token_count
                block_ranks = [active_pos_to_rank[int(p)] for p in vis_positions[cursor : cursor + n_tok]]
                if block_ranks and (block_ranks[-1] - block_ranks[0] + 1 != n_tok):
                    causes_seen.add(PixBindCause.VISUAL_BLOCK_SPLIT)
                    mismatched_slots += 1
                    _add_finding(
                        ProvenanceSlotFinding(
                            batch_row=b,
                            seq_pos=int(vis_positions[cursor]),
                            cause=PixBindCause.VISUAL_BLOCK_SPLIT,
                            detail=(
                                f"Visual block image_id={img.image_id} ({n_tok} tokens) in row {b} "
                                "is split across non-contiguous active positions."
                            ),
                        )
                    )
                cursor += n_tok

        # Now attempt sentinel coordinate decoding (if D >= 64 and coords <= 255)
        if not can_decode_sentinels:
            continue

        try:
            expected_origins = expected_origins_for_sample(sample)
        except SentinelRangeError as exc:
            causes_seen.add(PixBindCause.MANIFEST_RANGE_EXCEEDED)
            _add_finding(
                ProvenanceSlotFinding(
                    batch_row=b,
                    seq_pos=0,
                    cause=PixBindCause.MANIFEST_RANGE_EXCEEDED,
                    detail=str(exc),
                )
            )
            continue

        # Vectorized decode of all visual slots in this row (fast for 64k+ contexts!)
        decoded_row: list[tuple[int, PatchOrigin | None, str]] = []
        if vis_positions:
            vis_vecs = embeds[b, vis_positions]
            valid_mask, coords_u8 = decode_patch_origins_batch(
                vis_vecs,
                magnitude_rtol=magnitude_rtol,
            )
            for idx_v, pos in enumerate(vis_positions):
                if bool(valid_mask[idx_v]):
                    c = coords_u8[idx_v]
                    origin = PatchOrigin(
                        sample_id=int(c[0]),
                        image_id=int(c[1]),
                        t=int(c[2]),
                        h=int(c[3]),
                        w=int(c[4]),
                    )
                    decoded_row.append((int(pos), origin, "ok"))
                else:
                    corrupted_sentinel_slots += 1
                    # Call scalar decoder ONLY on failing slots to obtain rich diagnostic reason
                    reason = decode_patch_origin(
                        embeds[b, pos],
                        magnitude_rtol=magnitude_rtol,
                    ).reason
                    decoded_row.append((int(pos), None, reason))

        n_compare = min(len(vis_positions), len(expected_origins))
        # Row-level mismatch classification (only when count matches or prefix aligns)
        observed_for_cls = [decoded_row[i][1] for i in range(n_compare)]
        mismatch_causes = _classify_row_mismatches(
            expected_origins[:n_compare],
            observed_for_cls,
            is_beam_expanded=is_beam_expanded,
        )

        for idx in range(n_compare):
            pos, observed, reason = decoded_row[idx]
            expected = expected_origins[idx]
            if observed is None:
                # If pre-scatter text_embeds was supplied and slot is untouched -> UNSAFE!
                if pre_text is not None and np.array_equal(embeds[b, pos], pre_text[b, pos]):
                    mismatched_slots += 1
                    causes_seen.add(PixBindCause.VISUAL_SLOT_UNSCATTERED)
                    _add_finding(
                        ProvenanceSlotFinding(
                            batch_row=b,
                            seq_pos=pos,
                            cause=PixBindCause.VISUAL_SLOT_UNSCATTERED,
                            expected=expected,
                            observed=None,
                            detail=(
                                f"Visual slot (row={b}, pos={pos}) still holds its untouched "
                                "pre-scatter text embedding (visual scatter skipped)."
                            ),
                        )
                    )
                else:
                    causes_seen.add(PixBindCause.UNMODELED_EMBEDDING_MIXING)
                    _add_finding(
                        ProvenanceSlotFinding(
                            batch_row=b,
                            seq_pos=pos,
                            cause=PixBindCause.UNMODELED_EMBEDDING_MIXING,
                            expected=expected,
                            observed=None,
                            detail=(
                                f"Visual slot (row={b}, pos={pos}) failed sentinel integrity "
                                f"check ({reason}); cannot prove corruption without pre-scatter baseline."
                            ),
                        )
                    )
                continue

            if observed != expected:
                mismatched_slots += 1
                # If total visual count is already mismatched, don't hallucinate transpose on shifted suffix
                if len(vis_positions) != len(expected_origins) and mismatch_causes.get(idx) == PixBindCause.SPATIAL_GRID_TRANSPOSED:
                    cause = PixBindCause.PATCH_ORDER_MISMATCH
                else:
                    cause = mismatch_causes.get(idx, PixBindCause.PATCH_ORDER_MISMATCH)
                causes_seen.add(cause)
                _add_finding(
                    ProvenanceSlotFinding(
                        batch_row=b,
                        seq_pos=pos,
                        cause=cause,
                        expected=expected,
                        observed=observed,
                        detail=(
                            f"Visual slot (row={b}, pos={pos}) expected "
                            f"{expected.as_tuple()}, observed {observed.as_tuple()}."
                        ),
                    )
                )

        if check_text_bleed:
            text_positions = np.flatnonzero((~visual_mask[b]) & active_mask[b]).tolist()
            total_text_checked += len(text_positions)
            if text_positions:
                # Vectorized scan eliminates >99.998% of text slots in O(N*16) on CPU!
                txt_vecs = embeds[b, text_positions]
                leaked_mask, leaked_coords = decode_patch_origins_batch(
                    txt_vecs,
                    magnitude_rtol=magnitude_rtol,
                )
                for leak_idx in np.flatnonzero(leaked_mask).tolist():
                    pos = int(text_positions[leak_idx])
                    c = leaked_coords[leak_idx]
                    leaked_origin = PatchOrigin(
                        sample_id=int(c[0]),
                        image_id=int(c[1]),
                        t=int(c[2]),
                        h=int(c[3]),
                        w=int(c[4]),
                    )
                    mismatched_slots += 1
                    causes_seen.add(PixBindCause.VISUAL_TEXT_BLEED)
                    _add_finding(
                        ProvenanceSlotFinding(
                            batch_row=b,
                            seq_pos=pos,
                            cause=PixBindCause.VISUAL_TEXT_BLEED,
                            expected=None,
                            observed=leaked_origin,
                            detail=(
                                f"Non-visual text slot (row={b}, pos={pos}, "
                                f"token_id={int(ids[b, pos])}) contains leaked visual "
                                f"sentinel {leaked_origin.as_tuple()}."
                            ),
                        )
                    )

    # Prioritize UNSAFE findings ahead of UNKNOWN findings inside MAX_REPORTED_FINDINGS cap
    combined_findings = (unsafe_findings + unknown_findings)[:MAX_REPORTED_FINDINGS]

    if total_active_tokens == 0 and not (causes_seen - UNKNOWN_PROVENANCE_CAUSES):
        causes_seen.add(PixBindCause.EMPTY_ACTIVE_SEQUENCE)

    unsafe_causes = causes_seen - UNKNOWN_PROVENANCE_CAUSES
    if unsafe_causes:
        verdict = EpistemicVerdict.UNSAFE
        summary = (
            f"UNSAFE: {mismatched_slots} visual provenance violation(s) across "
            f"{total_visual_checked} visual slots ({', '.join(sorted(c.value for c in unsafe_causes))})."
        )
    elif causes_seen:
        verdict = EpistemicVerdict.UNKNOWN
        summary = (
            f"UNKNOWN: verification abstained ({', '.join(sorted(c.value for c in causes_seen))})."
        )
    else:
        verdict = EpistemicVerdict.SAFE
        summary = (
            f"SAFE: All {total_visual_checked} visual slots matched exact (sample, image, t, h, w) "
            f"provenance and all {total_text_checked} text slots are clean."
        )

    return ProvenanceResult(
        verdict=verdict,
        causes=sorted(causes_seen, key=lambda c: c.value),
        total_visual_slots_checked=total_visual_checked,
        total_text_slots_checked=total_text_checked,
        mismatched_slots=mismatched_slots,
        corrupted_sentinel_slots=corrupted_sentinel_slots,
        findings=combined_findings,
        summary=summary,
    )
