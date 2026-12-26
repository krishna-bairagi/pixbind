"""Engine 2: Exact integer 4-axiom 3D M-RoPE lattice prover.

Verifies Multimodal Rotary Position Embedding (M-RoPE) 3D coordinate tensors of shape
`(3, B, S)` (axes: temporal=0, height=1, width=2) using **exact arbitrary-precision Python
integer arithmetic in Z^3** (zero int64 wraparound / overflow false-SAFE vulnerabilities!).

Four mathematical axioms checked:
  Axiom 1 — Grid Lattice Isomorphism (`MROPE_GRID_MISMATCH`):
    Every visual block of merged shape `(T_llm, H_llm, W_llm)` starting at anchor `p0`
    must satisfy:
      `pos[:, b, k] == (p0 + trunc(t * second_per_grid_t * tokens_per_second), p0 + h, p0 + w)`
    in exact row-major order, matching upstream `Qwen2_5_VLModel.get_vision_position_ids`
    (`(torch.arange(T) * time_interval).long() + start_position`).
    Strictly distinguishes IMAGE (`image_token_id`) vs VIDEO (`video_token_id`).

  Axiom 2 — Post-Vision Text Step Continuity (`MROPE_TEXT_STEP_MISMATCH`):
    Every active text token lies on the diagonal `t == h == w`, advances by `+1` from a
    preceding active text token, and immediately after a visual block steps to
    `max(p_visual) + 1` on all three axes.

  Axiom 3 — Shift-Invariant Pairwise Displacement (`MROPE_PADDING_SHIFT_MISMATCH`):
    Across all active (unmasked) tokens `i, j` in a sequence, pairwise displacements
    `pos[:, b, j] - pos[:, b, i]` in exact Z^3 must match the reference lattice.
    Uses per-row modal delta anchoring so corrupting token 0 pinpoints ONLY token 0!

  Axiom 4 — Cached `rope_deltas` Continuation Parity (`MROPE_STALE_ROPE_DELTAS`):
    When verifying an incremental cached continuation slice against a full-prefill reference,
    enforces exact slice equality `input_ids == full_input_ids[:, start:start+S]`, exact
    `attention_mask` slice equality, manifest consistency, and exact absolute Z^3 coordinate
    parity with the full-prefill reference.

Epistemic honesty:
  - Non-`(3, B, S)` position tensors -> `EpistemicVerdict.UNKNOWN` (`NON_3D_POSITION_IDS`).
  - Video grids with `T > 1` lacking explicit `second_per_grid_t` & `tokens_per_second` ->
    `EpistemicVerdict.UNKNOWN` (`UNSUPPORTED_VIDEO_TEMPORAL_SCALE`) per row (never masking
    provable `UNSAFE` violations on other rows!).
  - All-masked row with expected images -> `UNSAFE` (`MROPE_GRID_MISMATCH`).
  - Zero total active tokens across entire batch -> `UNKNOWN` (`EMPTY_ACTIVE_SEQUENCE`).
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
    MRoPEFinding,
    MRoPEResult,
    MultimodalManifest,
    PixBindCause,
    SampleManifest,
)
from pixbind.provenance.verifier import (
    ManifestGeometryError,
    validate_binary_mask,
    validate_integer_array,
)

MAX_MROPE_FINDINGS: int = 64

UNKNOWN_MROPE_CAUSES: frozenset[PixBindCause] = frozenset(
    {
        PixBindCause.NON_3D_POSITION_IDS,
        PixBindCause.UNSUPPORTED_VIDEO_TEMPORAL_SCALE,
        PixBindCause.MANIFEST_INVALID,
        PixBindCause.EMPTY_ACTIVE_SEQUENCE,
    }
)


class UnsupportedVideoScaleError(ValueError):
    """Raised when a T > 1 video grid lacks temporal scaling metadata."""


class VisualLayoutError(ValueError):
    """Raised when input_ids active token layout violates the manifest's visual blocks."""

    def __init__(self, row: int, seq_pos: int, cause: PixBindCause, detail: str) -> None:
        super().__init__(detail)
        self.row = row
        self.seq_pos = seq_pos
        self.cause = cause
        self.detail = detail


def _token_modality_map(
    input_ids: NDArray[np.int64],
    manifest: MultimodalManifest,
) -> NDArray[np.int8]:
    """0=TEXT, 1=IMAGE, 2=VIDEO (always distinguishes both reserved token IDs)."""
    mod = np.zeros(input_ids.shape, dtype=np.int8)
    mod[input_ids == manifest.image_token_id] = 1
    mod[input_ids == manifest.video_token_id] = 2
    return mod


def _temporal_offsets(spec: ImageGridSpec) -> list[int]:
    """Compute exact per-frame temporal offsets matching Qwen2_5_VLModel.get_vision_position_ids.

    Upstream transformers computes:
      `time_interval = tokens_per_second * second_per_grid_t` (for video; 1.0 for image)
      `position_temporal = (torch.arange(llm_grid_t) * time_interval).long()`
    """
    if spec.merged_t <= 1:
        return [0] * spec.merged_t
    if spec.modality == Modality.IMAGE:
        # Still images have time_interval = 1 per upstream #45325
        return list(range(spec.merged_t))
    if spec.second_per_grid_t is None or spec.tokens_per_second is None:
        raise UnsupportedVideoScaleError(
            f"Video grid image_id={spec.image_id} has T={spec.merged_t} > 1 without "
            "second_per_grid_t and tokens_per_second."
        )
    time_interval = float(spec.tokens_per_second) * float(spec.second_per_grid_t)
    # Match torch.arange(T, dtype=int64) * float(time_interval) -> .long() (float64/32 truncation)
    return [int(t * time_interval) for t in range(spec.merged_t)]


def _compute_row_mrope_reference(
    row_idx: int,
    sample: SampleManifest,
    row_ids: NDArray[np.int64],
    row_active: NDArray[np.bool_],
    row_mod: NDArray[np.int8],
    *,
    pad_fill_value: int = 1,
    rope_delta_mode: str = "active",
) -> tuple[NDArray[np.int64], int, int]:
    """Compute exact int64 3D M-RoPE reference for a single batch row.

    Returns: (pos_row (3, S), rope_delta, visual_block_count)
    """
    seq_len = int(row_ids.shape[0])
    pos_row = np.full((3, seq_len), pad_fill_value, dtype=np.int64)
    active_indices = np.flatnonzero(row_active)
    n_active = int(active_indices.size)

    if n_active == 0:
        if sample.images:
            raise VisualLayoutError(
                row=row_idx,
                seq_pos=0,
                cause=PixBindCause.MROPE_GRID_MISMATCH,
                detail=(
                    f"Row {row_idx} has 0 active tokens (all masked), but manifest expects "
                    f"{len(sample.images)} visual block(s)."
                ),
            )
        return pos_row, 0, 0

    img_cursor = 0
    next_pos = 0
    idx_ptr = 0
    max_pos_seen = -1

    while idx_ptr < n_active:
        seq_idx = int(active_indices[idx_ptr])
        tok_mod = int(row_mod[seq_idx])
        if tok_mod == 0:
            pos_row[0, seq_idx] = next_pos
            pos_row[1, seq_idx] = next_pos
            pos_row[2, seq_idx] = next_pos
            max_pos_seen = max(max_pos_seen, next_pos)
            next_pos += 1
            idx_ptr += 1
        else:
            if img_cursor >= len(sample.images):
                raise VisualLayoutError(
                    row=row_idx,
                    seq_pos=seq_idx,
                    cause=PixBindCause.MROPE_GRID_MISMATCH,
                    detail=(
                        f"Row {row_idx}, seq_pos={seq_idx}: unexpected visual token "
                        f"(manifest only defines {len(sample.images)} visual block(s))."
                    ),
                )
            spec = sample.images[img_cursor]
            img_cursor += 1
            expected_tok_mod = 1 if spec.modality == Modality.IMAGE else 2
            if tok_mod != expected_tok_mod:
                raise VisualLayoutError(
                    row=row_idx,
                    seq_pos=seq_idx,
                    cause=PixBindCause.VISUAL_MODALITY_MISMATCH,
                    detail=(
                        f"Row {row_idx}, seq_pos={seq_idx}: found "
                        f"{'image' if tok_mod == 1 else 'video'} token for {spec.modality.value} "
                        f"block image_id={spec.image_id}."
                    ),
                )
            try:
                t_len = spec.merged_t
                h_len = spec.merged_h
                w_len = spec.merged_w
            except ValueError as exc:
                raise ManifestGeometryError(str(exc)) from exc

            t_offsets = _temporal_offsets(spec)
            n_vis = t_len * h_len * w_len
            if idx_ptr + n_vis > n_active:
                raise VisualLayoutError(
                    row=row_idx,
                    seq_pos=seq_idx,
                    cause=PixBindCause.MROPE_GRID_MISMATCH,
                    detail=(
                        f"Row {row_idx}: visual block image_id={spec.image_id} requires {n_vis} "
                        f"active tokens, only {n_active - idx_ptr} remaining."
                    ),
                )

            anchor = next_pos
            block_max = anchor
            k = 0
            for t in range(t_len):
                t_val = anchor + t_offsets[t]
                for h in range(h_len):
                    h_val = anchor + h
                    for w in range(w_len):
                        w_val = anchor + w
                        cur_seq = int(active_indices[idx_ptr + k])
                        if int(row_mod[cur_seq]) != expected_tok_mod:
                            raise VisualLayoutError(
                                row=row_idx,
                                seq_pos=cur_seq,
                                cause=PixBindCause.MROPE_GRID_MISMATCH,
                                detail=(
                                    f"Row {row_idx}: visual block image_id={spec.image_id} "
                                    f"interrupted at seq_pos={cur_seq} (offset {k}/{n_vis})."
                                ),
                            )
                        pos_row[0, cur_seq] = t_val
                        pos_row[1, cur_seq] = h_val
                        pos_row[2, cur_seq] = w_val
                        block_max = max(block_max, t_val, h_val, w_val)
                        k += 1

            max_pos_seen = max(max_pos_seen, block_max)
            next_pos = block_max + 1
            idx_ptr += n_vis

    if img_cursor != len(sample.images):
        raise VisualLayoutError(
            row=row_idx,
            seq_pos=int(active_indices[-1]),
            cause=PixBindCause.MROPE_GRID_MISMATCH,
            detail=(
                f"Row {row_idx}: manifest defines {len(sample.images)} visual block(s), "
                f"but input_ids only consumed {img_cursor}."
            ),
        )

    # Installed transformers 5.x computes mrope_position_deltas = max_pos + 1 - active_len;
    # transformers 4.49 used padded seq_len. Default matches transformers 5.x ("active").
    denom = n_active if rope_delta_mode == "active" else seq_len
    delta = (max_pos_seen + 1) - denom
    return pos_row, delta, len(sample.images)


def compute_qwen_mrope_reference(
    manifest: MultimodalManifest,
    input_ids: NDArray[Any],
    *,
    attention_mask: NDArray[Any] | None = None,
    pad_fill_value: int = 1,
    rope_delta_mode: str = "active",
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Exact int64 Qwen2.5-VL 3D M-RoPE reference position_ids & rope_deltas oracle.

    Returns:
        (position_ids, rope_deltas) where:
          - position_ids has shape `(3, B, S)`, dtype `int64`
          - rope_deltas has shape `(B, 1)`, dtype `int64`
    """
    ids = validate_integer_array(input_ids, "input_ids", ndim=2)
    bsz, seq_len = ids.shape
    if bsz != manifest.batch_size:
        raise ValueError(
            f"manifest.batch_size={manifest.batch_size} != input_ids batch size {bsz}"
        )

    if attention_mask is not None:
        active = validate_binary_mask(attention_mask, (bsz, seq_len), "attention_mask")
    else:
        active = np.ones((bsz, seq_len), dtype=np.bool_)

    mod_map = _token_modality_map(ids, manifest)
    pos_ids = np.full((3, bsz, seq_len), pad_fill_value, dtype=np.int64)
    rope_deltas = np.zeros((bsz, 1), dtype=np.int64)

    for b in range(bsz):
        row_pos, delta, _ = _compute_row_mrope_reference(
            b,
            manifest.samples[b],
            ids[b],
            active[b],
            mod_map[b],
            pad_fill_value=pad_fill_value,
            rope_delta_mode=rope_delta_mode,
        )
        pos_ids[:, b, :] = row_pos
        rope_deltas[b, 0] = delta

    return pos_ids, rope_deltas


def _validate_continuation_consistency(
    manifest: MultimodalManifest,
    full_manifest: MultimodalManifest,
    ids: NDArray[np.int64],
    full_ids: NDArray[np.int64],
    active: NDArray[np.bool_],
    full_active: NDArray[np.bool_],
    start: int,
) -> None:
    """Ensure local continuation slice is strictly consistent with full context & manifests."""
    bsz, seq_len = ids.shape
    if full_ids.shape[0] != bsz:
        raise ValueError(
            f"full_input_ids batch size ({full_ids.shape[0]}) != input_ids batch size ({bsz})"
        )
    if full_manifest.batch_size != bsz:
        raise ValueError(
            f"full_manifest.batch_size ({full_manifest.batch_size}) != input_ids batch size ({bsz})"
        )
    if manifest.batch_size != bsz:
        raise ValueError(
            f"manifest.batch_size ({manifest.batch_size}) != input_ids batch size ({bsz})"
        )
    if start < 0 or start + seq_len > full_ids.shape[1]:
        raise ValueError(
            f"Invalid continuation slice [{start}:{start + seq_len}] for full length {full_ids.shape[1]}"
        )
    if not np.array_equal(ids, full_ids[:, start : start + seq_len]):
        raise ValueError(
            "Continuation input_ids does not match full_input_ids[:, start:start+S]."
        )
    if not np.array_equal(active, full_active[:, start : start + seq_len]):
        raise ValueError(
            "Continuation attention_mask does not match full_attention_mask[:, start:start+S]."
        )
    # Verify local manifest images match the trailing/corresponding image specs in full_manifest
    for b in range(bsz):
        local_imgs = manifest.samples[b].images
        full_imgs = full_manifest.samples[b].images
        if len(local_imgs) > len(full_imgs):
            raise ValueError(
                f"Row {b}: local manifest has more images ({len(local_imgs)}) than full_manifest ({len(full_imgs)})."
            )
        # Check that local images appear as a contiguous slice of full_manifest images
        if local_imgs:
            matched = False
            for off in range(len(full_imgs) - len(local_imgs) + 1):
                if full_imgs[off : off + len(local_imgs)] == local_imgs:
                    matched = True
                    break
            if not matched:
                raise ValueError(
                    f"Row {b}: local continuation manifest images do not match full_manifest images."
                )


def verify_mrope_positions(
    manifest: MultimodalManifest,
    input_ids: NDArray[Any],
    position_ids: NDArray[Any],
    *,
    attention_mask: NDArray[Any] | None = None,
    continuation_offset: int | None = None,
    full_input_ids: NDArray[Any] | None = None,
    full_attention_mask: NDArray[Any] | None = None,
    full_manifest: MultimodalManifest | None = None,
) -> MRoPEResult:
    """Engine 2: Verify exact Z^3 4-axiom 3D M-RoPE lattice (overflow-free Python ints)."""
    pos_raw = np.asarray(position_ids)
    ids = validate_integer_array(input_ids, "input_ids", ndim=2)
    bsz, seq_len = ids.shape

    if pos_raw.ndim != 3 or pos_raw.shape[0] != 3:
        return MRoPEResult(
            verdict=EpistemicVerdict.UNKNOWN,
            causes=[PixBindCause.NON_3D_POSITION_IDS],
            summary=(
                f"UNKNOWN: position_ids has shape {pos_raw.shape}; Engine 2 requires 3D M-RoPE "
                "position_ids of shape (3, B, S)."
            ),
        )

    pos_i64 = validate_integer_array(pos_raw, "position_ids", ndim=3)
    if pos_i64.shape != (3, bsz, seq_len):
        raise ValueError(
            f"position_ids shape {pos_i64.shape} != expected (3, {bsz}, {seq_len})"
        )

    # Reject orphaned continuation arguments
    is_continuation = full_input_ids is not None
    if not is_continuation and (
        continuation_offset is not None
        or full_attention_mask is not None
        or full_manifest is not None
    ):
        raise ValueError(
            "continuation_offset / full_attention_mask / full_manifest require full_input_ids."
        )

    if is_continuation:
        assert full_input_ids is not None
        if full_manifest is None:
            raise ValueError(
                "Continuation verification with full_input_ids requires full_manifest."
            )
        full_ids = validate_integer_array(full_input_ids, "full_input_ids", ndim=2)
        start = (
            continuation_offset
            if continuation_offset is not None
            else full_ids.shape[1] - seq_len
        )
        if full_attention_mask is not None:
            full_active = validate_binary_mask(
                full_attention_mask, full_ids.shape, "full_attention_mask"
            )
        else:
            full_active = np.ones(full_ids.shape, dtype=np.bool_)

        if attention_mask is not None:
            active = validate_binary_mask(attention_mask, (bsz, seq_len), "attention_mask")
        else:
            active = full_active[:, start : start + seq_len]

        _validate_continuation_consistency(
            manifest, full_manifest, ids, full_ids, active, full_active, start
        )
        ref_manifest = full_manifest
        mod_map_local = _token_modality_map(ids, ref_manifest)
        mod_map_full = _token_modality_map(full_ids, ref_manifest)
    else:
        if manifest.batch_size != bsz:
            raise ValueError(
                f"manifest.batch_size={manifest.batch_size} != input_ids batch size {bsz}"
            )
        if attention_mask is not None:
            active = validate_binary_mask(attention_mask, (bsz, seq_len), "attention_mask")
        else:
            active = np.ones((bsz, seq_len), dtype=np.bool_)
        ref_manifest = manifest
        mod_map_local = _token_modality_map(ids, manifest)
        full_ids = ids
        full_active = active
        mod_map_full = mod_map_local
        start = 0

    unsafe_findings: list[MRoPEFinding] = []
    unknown_findings: list[MRoPEFinding] = []
    causes_seen: set[PixBindCause] = set()
    total_active_checked = 0
    total_visual_blocks = 0
    violated_tokens = 0

    def _add_finding(finding: MRoPEFinding) -> None:
        if finding.cause in UNKNOWN_MROPE_CAUSES:
            if len(unknown_findings) < MAX_MROPE_FINDINGS:
                unknown_findings.append(finding)
        elif len(unsafe_findings) < MAX_MROPE_FINDINGS:
            unsafe_findings.append(finding)

    # Process row by row so an UNKNOWN on row 0 NEVER suppresses a provable UNSAFE on row 1!
    for b in range(bsz):
        try:
            full_row_pos, _, block_count = _compute_row_mrope_reference(
                b,
                ref_manifest.samples[b],
                full_ids[b],
                full_active[b],
                mod_map_full[b],
            )
        except UnsupportedVideoScaleError as exc:
            causes_seen.add(PixBindCause.UNSUPPORTED_VIDEO_TEMPORAL_SCALE)
            _add_finding(
                MRoPEFinding(
                    batch_row=b,
                    seq_pos=0,
                    cause=PixBindCause.UNSUPPORTED_VIDEO_TEMPORAL_SCALE,
                    detail=str(exc),
                )
            )
            continue
        except ManifestGeometryError as exc:
            causes_seen.add(PixBindCause.MANIFEST_INVALID)
            _add_finding(
                MRoPEFinding(
                    batch_row=b,
                    seq_pos=0,
                    cause=PixBindCause.MANIFEST_INVALID,
                    detail=str(exc),
                )
            )
            continue
        except VisualLayoutError as exc:
            violated_tokens += 1
            causes_seen.add(exc.cause)
            _add_finding(
                MRoPEFinding(
                    batch_row=exc.row,
                    seq_pos=exc.seq_pos,
                    cause=exc.cause,
                    detail=exc.detail,
                )
            )
            continue

        ref_row = full_row_pos[:, start : start + seq_len] if is_continuation else full_row_pos
        active_indices = np.flatnonzero(active[b])
        if active_indices.size == 0:
            continue

        total_active_checked += int(active_indices.size)
        total_visual_blocks += len(manifest.samples[b].images) if is_continuation else block_count

        # Exact arbitrary-precision Python integer Z^3 shift & coordinate comparison
        # (completely immune to int64 wraparound like [2**63 - 1, -2**63]!).
        if is_continuation:
            shift_t, shift_h, shift_w = 0, 0, 0
            shift_uniform_ok = True
        else:
            # Per-row modal delta in exact Z^3 so a single corrupt token at index 0
            # never shifts the anchor and falsely blames all subsequent correct tokens!
            deltas: list[tuple[int, int, int]] = []
            for s_np in active_indices:
                s = int(s_np)
                dt = int(pos_i64[0, b, s]) - int(ref_row[0, s])
                dh = int(pos_i64[1, b, s]) - int(ref_row[1, s])
                dw = int(pos_i64[2, b, s]) - int(ref_row[2, s])
                deltas.append((dt, dh, dw))
            modal_delta, _ = Counter(deltas).most_common(1)[0]
            if modal_delta[0] == modal_delta[1] == modal_delta[2]:
                shift_t, shift_h, shift_w = modal_delta
                shift_uniform_ok = True
            else:
                # Non-uniform modal axis shift -> anchor on axis 0 and report axis shift violation
                shift_t = shift_h = shift_w = modal_delta[0]
                shift_uniform_ok = False

        prev_was_visual = False
        row_had_visual_mismatch = False
        for s_np in active_indices:
            s = int(s_np)
            obs_t = (int(pos_i64[0, b, s]), int(pos_i64[1, b, s]), int(pos_i64[2, b, s]))
            exp_t = (
                int(ref_row[0, s]) + shift_t,
                int(ref_row[1, s]) + shift_h,
                int(ref_row[2, s]) + shift_w,
            )
            cur_vis = bool(mod_map_local[b, s] != 0)

            if obs_t != exp_t:
                violated_tokens += 1
                if is_continuation:
                    cause = PixBindCause.MROPE_STALE_ROPE_DELTAS
                elif cur_vis:
                    if (
                        obs_t[0] == obs_t[1] == obs_t[2]
                        and not (exp_t[0] == exp_t[1] == exp_t[2])
                    ):
                        cause = PixBindCause.MROPE_AXIS_DEGENERATE
                    else:
                        cause = PixBindCause.MROPE_GRID_MISMATCH
                    row_had_visual_mismatch = True
                elif not shift_uniform_ok:
                    cause = PixBindCause.MROPE_PADDING_SHIFT_MISMATCH
                elif prev_was_visual or row_had_visual_mismatch or obs_t[0] == obs_t[1] == obs_t[2]:
                    cause = PixBindCause.MROPE_TEXT_STEP_MISMATCH
                else:
                    cause = PixBindCause.MROPE_AXIS_DEGENERATE

                causes_seen.add(cause)
                _add_finding(
                    MRoPEFinding(
                        batch_row=b,
                        seq_pos=s,
                        cause=cause,
                        expected_pos=exp_t,
                        observed_pos=obs_t,
                        detail=(
                            f"Row {b}, seq_pos={s} ({'visual' if cur_vis else 'text'}): "
                            f"expected 3D M-RoPE {exp_t}, observed {obs_t}."
                        ),
                    )
                )

            prev_was_visual = cur_vis

    if int(np.sum(active)) == 0 and not (causes_seen - UNKNOWN_MROPE_CAUSES):
        causes_seen.add(PixBindCause.EMPTY_ACTIVE_SEQUENCE)

    combined_findings = (unsafe_findings + unknown_findings)[:MAX_MROPE_FINDINGS]
    unsafe_causes = causes_seen - UNKNOWN_MROPE_CAUSES

    if unsafe_causes:
        verdict = EpistemicVerdict.UNSAFE
        summary = (
            f"UNSAFE: {violated_tokens}/{total_active_checked} active tokens violated "
            f"3D M-RoPE axioms ({', '.join(sorted(c.value for c in unsafe_causes))})."
        )
    elif causes_seen:
        verdict = EpistemicVerdict.UNKNOWN
        summary = (
            f"UNKNOWN: 3D M-RoPE verification abstained "
            f"({', '.join(sorted(c.value for c in causes_seen))})."
        )
    else:
        verdict = EpistemicVerdict.SAFE
        summary = (
            f"SAFE: All {total_active_checked} active tokens across {total_visual_blocks} "
            "visual block(s) satisfy exact Z^3 3D M-RoPE lattice axioms."
        )

    return MRoPEResult(
        verdict=verdict,
        causes=sorted(causes_seen, key=lambda c: c.value),
        total_active_tokens_checked=total_active_checked,
        total_visual_blocks_checked=total_visual_blocks,
        violated_tokens=violated_tokens,
        findings=combined_findings,
        summary=summary,
    )
