"""PixBindBench: 25-case deterministic multimodal provenance & 3D M-RoPE verification suite.

Breakdown:
  - 14 UNSAFE failure cases (Engine 1 provenance + Engine 2 3D M-RoPE)
  -  7 SAFE clean controls (incl. independent golden fractional-video temporal scaling
     `spg=0.75, tps=2.0, T=3` -> exact offsets `[0, 1, 3]` that rejects any temporal=0 mutant!)
  -  4 UNKNOWN epistemic-honesty cases (D < 64, linear projector mixing, 1D RoPE position_ids,
     unscaled T > 1 video grids)

Enforces EXACT expected cause-set equality (no unexplained spurious causes allowed!) and
explicit confusion-matrix accounting for UNKNOWN false-UNSAFE and false-SAFE errors.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from pixbind.models import (
    BenchCaseResult,
    BenchSummary,
    EpistemicVerdict,
    ImageGridSpec,
    Modality,
    MultimodalManifest,
    PixBindCause,
    SampleManifest,
    VerificationReport,
)
from pixbind.mrope.lattice import compute_qwen_mrope_reference
from pixbind.provenance.verifier import (
    build_sentinel_stream,
    expand_manifest_for_beams,
    expand_visual_features_for_beams,
    scatter_visual_embeds,
)
from pixbind.sentinel.codec import cast_bfloat16_sim
from pixbind.verifier import build_multimodal_sequence, verify_multimodal_binding

CaseFn = Callable[[], VerificationReport]


def _make_clean_inputs(
    manifest: MultimodalManifest,
    hidden_dim: int = 128,
    left_pad_lengths: list[int] | None = None,
    seed: int = 0,
) -> tuple[
    np.ndarray[tuple[int, int], np.dtype[np.int64]],
    np.ndarray[tuple[int, int], np.dtype[np.int64]],
    np.ndarray[tuple[int, int, int], np.dtype[np.float32]],
    np.ndarray[tuple[int, int, int], np.dtype[np.int64]],
]:
    rng = np.random.default_rng(seed)
    ids, attn = build_multimodal_sequence(manifest, left_pad_lengths=left_pad_lengths)
    txt = rng.normal(0.0, 0.15, size=(ids.shape[0], ids.shape[1], hidden_dim)).astype(np.float32)
    vis = build_sentinel_stream(manifest, hidden_dim, dtype=np.float32)
    embeds = scatter_visual_embeds(ids, txt, vis)
    pos, _ = compute_qwen_mrope_reference(manifest, ids, attention_mask=attn)
    return ids, attn, embeds, pos


def _build_cases() -> list[tuple[str, str, EpistemicVerdict, set[PixBindCause], str, CaseFn]]:
    cases: list[tuple[str, str, EpistemicVerdict, set[PixBindCause], str, CaseFn]] = []

    # --- 14 UNSAFE CASES ---

    # 1. transformers#49274 beam image group corruption (1 sample, 2 images, 2 beams)
    def c01() -> VerificationReport:
        m = MultimodalManifest(
            samples=[
                SampleManifest(
                    sample_id=0,
                    images=[
                        ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4),
                        ImageGridSpec(image_id=1, grid_t=1, grid_h=4, grid_w=4),
                    ],
                )
            ]
        )
        em = expand_manifest_for_beams(m, 2)
        ids, attn = build_multimodal_sequence(em)
        txt = np.zeros((ids.shape[0], ids.shape[1], 128), dtype=np.float32)
        vis = expand_visual_features_for_beams(
            m, build_sentinel_stream(m, 128), 2, buggy_per_image_repeat=True
        )
        return verify_multimodal_binding(
            em, ids, inputs_embeds=scatter_visual_embeds(ids, txt, vis), attention_mask=attn
        )

    cases.append(
        (
            "PB-U01",
            "provenance",
            EpistemicVerdict.UNSAFE,
            {PixBindCause.BEAM_IMAGE_GROUP_CORRUPTED},
            "Multi-image beam expansion repeat_interleave bug ([A,B] -> [A,A]/[B,B], transformers#49274)",
            c01,
        )
    )

    # 2. Multi-sample, multi-image beam corruption (B=2, num_beams=3)
    def c02() -> VerificationReport:
        m = MultimodalManifest(
            samples=[
                SampleManifest(
                    sample_id=0,
                    images=[
                        ImageGridSpec(image_id=0, grid_t=1, grid_h=2, grid_w=4),
                        ImageGridSpec(image_id=1, grid_t=1, grid_h=2, grid_w=4),
                    ],
                ),
                SampleManifest(
                    sample_id=1,
                    images=[
                        ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=2),
                        ImageGridSpec(image_id=1, grid_t=1, grid_h=4, grid_w=2),
                    ],
                ),
            ]
        )
        em = expand_manifest_for_beams(m, 3)
        ids, attn = build_multimodal_sequence(em)
        txt = np.zeros((ids.shape[0], ids.shape[1], 128), dtype=np.float32)
        vis = expand_visual_features_for_beams(
            m, build_sentinel_stream(m, 128), 3, buggy_per_image_repeat=True
        )
        return verify_multimodal_binding(
            em, ids, inputs_embeds=scatter_visual_embeds(ids, txt, vis), attention_mask=attn
        )

    cases.append(
        (
            "PB-U02",
            "provenance",
            EpistemicVerdict.UNSAFE,
            {PixBindCause.BEAM_IMAGE_GROUP_CORRUPTED},
            "Batched multi-sample B=2 num_beams=3 per-image repeat_interleave corruption",
            c02,
        )
    )

    # 3. Row-0 cloning across visual placeholder slots
    def c03() -> VerificationReport:
        m = MultimodalManifest(
            samples=[
                SampleManifest(
                    sample_id=0,
                    images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)],
                )
            ]
        )
        ids, attn = build_multimodal_sequence(m)
        txt = np.zeros((ids.shape[0], ids.shape[1], 128), dtype=np.float32)
        vis = build_sentinel_stream(m, 128)
        embeds = scatter_visual_embeds(ids, txt, vis, buggy_non_bool_row0_clone=True)
        return verify_multimodal_binding(m, ids, inputs_embeds=embeds, attention_mask=attn)

    cases.append(
        (
            "PB-U03",
            "provenance",
            EpistemicVerdict.UNSAFE,
            {PixBindCause.SLOT_ROW_CLONED},
            "Row-0 cloning into every visual placeholder slot",
            c03,
        )
    )

    # 4. Multi-image swap within single sample ([A, B] -> [B, A])
    def c04() -> VerificationReport:
        m = MultimodalManifest(
            samples=[
                SampleManifest(
                    sample_id=0,
                    images=[
                        ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4),
                        ImageGridSpec(image_id=1, grid_t=1, grid_h=4, grid_w=4),
                    ],
                )
            ]
        )
        ids, attn = build_multimodal_sequence(m)
        txt = np.zeros((ids.shape[0], ids.shape[1], 128), dtype=np.float32)
        vis = build_sentinel_stream(m, 128)
        swapped = np.concatenate([vis[4:], vis[:4]], axis=0)
        return verify_multimodal_binding(
            m, ids, inputs_embeds=scatter_visual_embeds(ids, txt, swapped), attention_mask=attn
        )

    cases.append(
        (
            "PB-U04",
            "provenance",
            EpistemicVerdict.UNSAFE,
            {PixBindCause.MULTI_IMAGE_SWAP},
            "Same-sample multi-image order swap ([img0, img1] -> [img1, img0])",
            c04,
        )
    )

    # 5. Cross-sample bleed (sample 0 & sample 1 visual streams swapped)
    def c05() -> VerificationReport:
        m = MultimodalManifest(
            samples=[
                SampleManifest(
                    sample_id=0,
                    images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)],
                ),
                SampleManifest(
                    sample_id=1,
                    images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)],
                ),
            ]
        )
        ids, attn = build_multimodal_sequence(m)
        txt = np.zeros((ids.shape[0], ids.shape[1], 128), dtype=np.float32)
        vis = build_sentinel_stream(m, 128)
        swapped = np.concatenate([vis[4:], vis[:4]], axis=0)
        return verify_multimodal_binding(
            m, ids, inputs_embeds=scatter_visual_embeds(ids, txt, swapped), attention_mask=attn
        )

    cases.append(
        (
            "PB-U05",
            "provenance",
            EpistemicVerdict.UNSAFE,
            {PixBindCause.CROSS_SAMPLE_BLEED},
            "Cross-sample visual feature bleed in batch (sample 0 receives sample 1)",
            c05,
        )
    )

    # 6. Exact H/W spatial grid transpose inside a 2x2 square merged image
    def c06() -> VerificationReport:
        m = MultimodalManifest(
            samples=[
                SampleManifest(
                    sample_id=0,
                    images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)],
                )
            ]
        )
        ids, attn = build_multimodal_sequence(m)
        txt = np.zeros((ids.shape[0], ids.shape[1], 128), dtype=np.float32)
        vis = build_sentinel_stream(m, 128)
        # Merged grid is (2, 2); transpose swaps (0,1) <-> (1,0) strictly!
        transposed = vis.reshape(2, 2, 128).transpose(1, 0, 2).reshape(4, 128)
        return verify_multimodal_binding(
            m, ids, inputs_embeds=scatter_visual_embeds(ids, txt, transposed), attention_mask=attn
        )

    cases.append(
        (
            "PB-U06",
            "provenance",
            EpistemicVerdict.UNSAFE,
            {PixBindCause.SPATIAL_GRID_TRANSPOSED},
            "Column-major / H-W transposed patch order inside a 2x2 merged image",
            c06,
        )
    )

    # 7. Visual placeholder token count mismatch (tail placeholder dropped — no shift noise)
    def c07() -> VerificationReport:
        m = MultimodalManifest(
            samples=[
                SampleManifest(
                    sample_id=0,
                    images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)],
                )
            ]
        )
        ids, attn, embeds, _ = _make_clean_inputs(m)
        ids_bad = ids.copy()
        embeds_bad = embeds.copy()
        last_vis = int(np.flatnonzero(ids_bad[0] == m.image_token_id)[-1])
        ids_bad[0, last_vis] = 25
        embeds_bad[0, last_vis] = 0.0
        return verify_multimodal_binding(m, ids_bad, inputs_embeds=embeds_bad, attention_mask=attn)

    cases.append(
        (
            "PB-U07",
            "provenance",
            EpistemicVerdict.UNSAFE,
            {PixBindCause.VISUAL_COUNT_MISMATCH},
            "Visual placeholder count mismatch (missing image token vs image_grid_thw)",
            c07,
        )
    )

    # 8. Visual sentinel leaked into non-visual text token slot
    def c08() -> VerificationReport:
        m = MultimodalManifest(
            samples=[
                SampleManifest(
                    sample_id=0,
                    images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)],
                )
            ]
        )
        ids, attn, embeds, _ = _make_clean_inputs(m)
        embeds_bad = embeds.copy()
        vis_pos = int(np.flatnonzero(ids[0] == m.image_token_id)[0])
        embeds_bad[0, 0] = embeds_bad[0, vis_pos]
        return verify_multimodal_binding(m, ids, inputs_embeds=embeds_bad, attention_mask=attn)

    cases.append(
        (
            "PB-U08",
            "provenance",
            EpistemicVerdict.UNSAFE,
            {PixBindCause.VISUAL_TEXT_BLEED},
            "Visual sentinel overwritten into a non-visual text token position",
            c08,
        )
    )

    # 9. M-RoPE grid mismatch (2x2 image given 1x4 coordinates — wrong spatial_merge_size)
    def c09() -> VerificationReport:
        m = MultimodalManifest(
            samples=[
                SampleManifest(
                    sample_id=0,
                    images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)],
                )
            ]
        )
        ids, attn, _, pos = _make_clean_inputs(m)
        pos_bad = pos.copy()
        vis_idx = np.flatnonzero(ids[0] == m.image_token_id)
        anchor = int(pos_bad[0, 0, vis_idx[0]])
        pos_bad[1, 0, vis_idx] = anchor
        pos_bad[2, 0, vis_idx] = anchor + np.arange(4, dtype=np.int64)
        return verify_multimodal_binding(m, ids, position_ids=pos_bad, attention_mask=attn)

    cases.append(
        (
            "PB-U09",
            "mrope",
            EpistemicVerdict.UNSAFE,
            {PixBindCause.MROPE_GRID_MISMATCH},
            "M-RoPE 2x2 visual lattice confused with 1x4 strip",
            c09,
        )
    )

    # 10. M-RoPE visual patches flattened to 1D diagonal (degenerate axes)
    def c10() -> VerificationReport:
        m = MultimodalManifest(
            samples=[
                SampleManifest(
                    sample_id=0,
                    images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)],
                )
            ]
        )
        ids, attn, _, pos = _make_clean_inputs(m)
        pos_bad = pos.copy()
        vis_idx = np.flatnonzero(ids[0] == m.image_token_id)
        anchor = int(pos[0, 0, vis_idx[0]])
        # Flatten ONLY visual block to 1D diagonal (keeping post-vision text unchanged)
        for k, idx in enumerate(vis_idx):
            pos_bad[:, 0, idx] = anchor + k
        return verify_multimodal_binding(m, ids, position_ids=pos_bad, attention_mask=attn)

    cases.append(
        (
            "PB-U10",
            "mrope",
            EpistemicVerdict.UNSAFE,
            {PixBindCause.MROPE_AXIS_DEGENERATE},
            "Visual patches assigned flat 1D text positions (t == h == w)",
            c10,
        )
    )

    # 11. M-RoPE post-vision text step off-by-2 (jumps to max(p_visual)+3 instead of +1)
    def c11() -> VerificationReport:
        m = MultimodalManifest(
            samples=[
                SampleManifest(
                    sample_id=0,
                    images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)],
                )
            ]
        )
        ids, attn, _, pos = _make_clean_inputs(m)
        pos_bad = pos.copy()
        last_vis = int(np.flatnonzero(ids[0] == m.image_token_id)[-1])
        pos_bad[:, 0, last_vis + 1 :] += 2
        return verify_multimodal_binding(m, ids, position_ids=pos_bad, attention_mask=attn)

    cases.append(
        (
            "PB-U11",
            "mrope",
            EpistemicVerdict.UNSAFE,
            {PixBindCause.MROPE_TEXT_STEP_MISMATCH},
            "Post-vision text tokens jump by +2 past max(p_visual)+1",
            c11,
        )
    )

    # 12. M-RoPE left-padding shift corruption (non-uniform axis shift on text-only left-padded row)
    def c12() -> VerificationReport:
        m = MultimodalManifest(
            samples=[
                SampleManifest(
                    sample_id=0,
                    images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)],
                ),
                SampleManifest(sample_id=1, images=[]),
            ]
        )
        ids, attn, _, pos = _make_clean_inputs(m)
        pos_bad = pos.copy()
        # Shift only axis 2 (width) on left-padded row 1 by +3
        pos_bad[2, 1, :] += 3
        return verify_multimodal_binding(m, ids, position_ids=pos_bad, attention_mask=attn)

    cases.append(
        (
            "PB-U12",
            "mrope",
            EpistemicVerdict.UNSAFE,
            {PixBindCause.MROPE_PADDING_SHIFT_MISMATCH},
            "Non-uniform axis shift (+3 on width axis only) on left-padded row",
            c12,
        )
    )

    # 13. Cached Turn-2 image flattened by stale rope_deltas
    def c13() -> VerificationReport:
        t1 = MultimodalManifest(
            samples=[SampleManifest(sample_id=0, images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)])]
        )
        t2 = MultimodalManifest(
            samples=[SampleManifest(sample_id=0, images=[ImageGridSpec(image_id=1, grid_t=1, grid_h=4, grid_w=4)])]
        )
        full = MultimodalManifest(
            samples=[
                SampleManifest(
                    sample_id=0,
                    images=[
                        ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4),
                        ImageGridSpec(image_id=1, grid_t=1, grid_h=4, grid_w=4),
                    ],
                )
            ]
        )
        t1_ids, t1_attn = build_multimodal_sequence(t1)
        t2_ids, t2_attn = build_multimodal_sequence(t2)
        full_ids = np.concatenate([t1_ids, t2_ids], axis=1)
        full_attn = np.concatenate([t1_attn, t2_attn], axis=1)
        _, t1_deltas = compute_qwen_mrope_reference(t1, t1_ids, attention_mask=t1_attn)
        c_len = t1_ids.shape[1]
        t2_len = t2_ids.shape[1]
        stale_1d = np.arange(c_len, c_len + t2_len, dtype=np.int64) + int(t1_deltas[0, 0])
        stale_pos = np.broadcast_to(stale_1d[None, None, :], (3, 1, t2_len)).copy()
        return verify_multimodal_binding(
            t2,
            t2_ids,
            position_ids=stale_pos,
            attention_mask=t2_attn,
            continuation_offset=c_len,
            full_input_ids=full_ids,
            full_attention_mask=full_attn,
            full_manifest=full,
        )

    cases.append(
        (
            "PB-U13",
            "mrope",
            EpistemicVerdict.UNSAFE,
            {PixBindCause.MROPE_STALE_ROPE_DELTAS},
            "Cached KV continuation with Turn-2 image flattened to 1D by stale rope_deltas",
            c13,
        )
    )

    # 14. Cached Turn-2 text-only continuation missing rope_deltas offset
    def c14() -> VerificationReport:
        t1 = MultimodalManifest(
            samples=[SampleManifest(sample_id=0, images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)])]
        )
        t2 = MultimodalManifest(samples=[SampleManifest(sample_id=0, images=[])])
        t1_ids, t1_attn = build_multimodal_sequence(t1)
        t2_ids, t2_attn = build_multimodal_sequence(t2)
        full_ids = np.concatenate([t1_ids, t2_ids], axis=1)
        full_attn = np.concatenate([t1_attn, t2_attn], axis=1)
        c_len = t1_ids.shape[1]
        t2_len = t2_ids.shape[1]
        wrong_1d = np.arange(c_len, c_len + t2_len, dtype=np.int64)
        wrong_pos = np.broadcast_to(wrong_1d[None, None, :], (3, 1, t2_len)).copy()
        return verify_multimodal_binding(
            t2,
            t2_ids,
            position_ids=wrong_pos,
            attention_mask=t2_attn,
            continuation_offset=c_len,
            full_input_ids=full_ids,
            full_attention_mask=full_attn,
            full_manifest=t1,
        )

    cases.append(
        (
            "PB-U14",
            "mrope",
            EpistemicVerdict.UNSAFE,
            {PixBindCause.MROPE_STALE_ROPE_DELTAS},
            "Cached text continuation missing rope_deltas offset after Turn-1 image",
            c14,
        )
    )

    # --- 7 SAFE CLEAN CONTROLS (0% FPR verification, incl. independent golden video!) ---

    # 15. Clean multi-sample ragged left-padded batch
    def c15() -> VerificationReport:
        m = MultimodalManifest(
            samples=[
                SampleManifest(
                    sample_id=0,
                    images=[
                        ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=6),
                        ImageGridSpec(image_id=1, grid_t=1, grid_h=2, grid_w=4),
                    ],
                ),
                SampleManifest(
                    sample_id=1,
                    images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=2)],
                ),
            ]
        )
        ids, attn, embeds, pos = _make_clean_inputs(m)
        return verify_multimodal_binding(
            m, ids, inputs_embeds=embeds, position_ids=pos, attention_mask=attn
        )

    cases.append(
        (
            "PB-S01",
            "control_safe",
            EpistemicVerdict.SAFE,
            set(),
            "Clean ragged left-padded multi-sample multi-image batch (Engine 1 + Engine 2)",
            c15,
        )
    )

    # 16. Clean BF16 quantized + sqrt(D) scaled bipolar sentinels
    def c16() -> VerificationReport:
        m = MultimodalManifest(
            samples=[
                SampleManifest(
                    sample_id=7,
                    images=[ImageGridSpec(image_id=3, grid_t=1, grid_h=6, grid_w=6)],
                )
            ]
        )
        ids, attn = build_multimodal_sequence(m)
        txt = np.zeros((ids.shape[0], ids.shape[1], 128), dtype=np.float32)
        vis = cast_bfloat16_sim(build_sentinel_stream(m, 128) * float(np.sqrt(128.0)))
        embeds = scatter_visual_embeds(ids, txt, vis)
        pos, _ = compute_qwen_mrope_reference(m, ids, attention_mask=attn)
        return verify_multimodal_binding(
            m, ids, inputs_embeds=embeds, position_ids=pos, attention_mask=attn
        )

    cases.append(
        (
            "PB-S02",
            "control_safe",
            EpistemicVerdict.SAFE,
            set(),
            "Clean BF16-quantized + sqrt(128) scaled sentinels (scale & BF16 invariant)",
            c16,
        )
    )

    # 17. Clean properly beam-expanded multi-image batch (num_beams=3)
    def c17() -> VerificationReport:
        m = MultimodalManifest(
            samples=[
                SampleManifest(
                    sample_id=0,
                    images=[
                        ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4),
                        ImageGridSpec(image_id=1, grid_t=1, grid_h=2, grid_w=4),
                    ],
                )
            ]
        )
        em = expand_manifest_for_beams(m, 3)
        ids, attn = build_multimodal_sequence(em)
        txt = np.zeros((ids.shape[0], ids.shape[1], 128), dtype=np.float32)
        vis = expand_visual_features_for_beams(
            m, build_sentinel_stream(m, 128), 3, buggy_per_image_repeat=False
        )
        embeds = scatter_visual_embeds(ids, txt, vis)
        pos, _ = compute_qwen_mrope_reference(em, ids, attention_mask=attn)
        return verify_multimodal_binding(
            em, ids, inputs_embeds=embeds, position_ids=pos, attention_mask=attn
        )

    cases.append(
        (
            "PB-S03",
            "control_safe",
            EpistemicVerdict.SAFE,
            set(),
            "Clean multi-image beam search expansion (num_beams=3, group-preserving)",
            c17,
        )
    )

    # 18. Clean uniform additive RoPE shift (+17 on all 3 axes)
    def c18() -> VerificationReport:
        m = MultimodalManifest(
            samples=[
                SampleManifest(
                    sample_id=0,
                    images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)],
                )
            ]
        )
        ids, attn, embeds, pos = _make_clean_inputs(m)
        shifted_pos = pos + 17
        return verify_multimodal_binding(
            m, ids, inputs_embeds=embeds, position_ids=shifted_pos, attention_mask=attn
        )

    cases.append(
        (
            "PB-S04",
            "control_safe",
            EpistemicVerdict.SAFE,
            set(),
            "Clean uniform additive +17 M-RoPE shift across all 3 axes (shift-invariant 0% FPR)",
            c18,
        )
    )

    # 19. Independent hand-derived GOLDEN fractional-video coordinates (spg=0.75, tps=2.0, T=3)
    # NOT generated by compute_qwen_mrope_reference! Fails immediately if temporal scaling is broken!
    def c19() -> VerificationReport:
        m = MultimodalManifest(
            samples=[
                SampleManifest(
                    sample_id=0,
                    images=[
                        ImageGridSpec(
                            image_id=0,
                            grid_t=3,
                            grid_h=2,
                            grid_w=2,
                            spatial_merge_size=2,
                            modality=Modality.VIDEO,
                            second_per_grid_t=0.75,
                            tokens_per_second=2.0,
                        )
                    ],
                )
            ]
        )
        # Sequence: [text(10), video(152), video(152), video(152), text(11)]
        # Anchor = 1; trunc(t * 1.5) = [0, 1, 3] -> t_pos = [1, 2, 4], h = [1, 1, 1], w = [1, 1, 1]
        # Post-video text = max(4, 1, 1) + 1 = 5!
        ids = np.array([[10, 152, 152, 152, 11]], dtype=np.int64)
        attn = np.ones_like(ids)
        golden_pos = np.array(
            [
                [[0, 1, 2, 4, 5]],  # temporal axis
                [[0, 1, 1, 1, 5]],  # height axis
                [[0, 1, 1, 1, 5]],  # width axis
            ],
            dtype=np.int64,
        )
        return verify_multimodal_binding(m, ids, position_ids=golden_pos, attention_mask=attn)

    cases.append(
        (
            "PB-S05",
            "control_safe",
            EpistemicVerdict.SAFE,
            set(),
            "Independent golden fractional-video M-RoPE (spg=0.75, tps=2.0, T=3 -> t=[1,2,4])",
            c19,
        )
    )

    # 20. Clean cached Turn-2 text continuation applying exact rope_deltas
    def c20() -> VerificationReport:
        t1 = MultimodalManifest(
            samples=[SampleManifest(sample_id=0, images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)])]
        )
        t2 = MultimodalManifest(samples=[SampleManifest(sample_id=0, images=[])])
        t1_ids, t1_attn = build_multimodal_sequence(t1)
        t2_ids, t2_attn = build_multimodal_sequence(t2)
        full_ids = np.concatenate([t1_ids, t2_ids], axis=1)
        full_attn = np.concatenate([t1_attn, t2_attn], axis=1)
        _, t1_deltas = compute_qwen_mrope_reference(t1, t1_ids, attention_mask=t1_attn)
        c_len = t1_ids.shape[1]
        t2_len = t2_ids.shape[1]
        exact_1d = np.arange(c_len, c_len + t2_len, dtype=np.int64) + int(t1_deltas[0, 0])
        exact_pos = np.broadcast_to(exact_1d[None, None, :], (3, 1, t2_len)).copy()
        return verify_multimodal_binding(
            t2,
            t2_ids,
            position_ids=exact_pos,
            attention_mask=t2_attn,
            continuation_offset=c_len,
            full_input_ids=full_ids,
            full_attention_mask=full_attn,
            full_manifest=t1,
        )

    cases.append(
        (
            "PB-S06",
            "control_safe",
            EpistemicVerdict.SAFE,
            set(),
            "Clean cached Turn-2 text continuation with exact rope_deltas offset",
            c20,
        )
    )

    # 21. Independent hand-derived GOLDEN 2x2 image M-RoPE (non-circular oracle check)
    def c21() -> VerificationReport:
        m = MultimodalManifest(
            samples=[SampleManifest(sample_id=0, images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)])]
        )
        ids = np.array([[0, 10, 151, 151, 151, 151, 11]], dtype=np.int64)
        attn = np.array([[0, 1, 1, 1, 1, 1, 1]], dtype=np.int64)
        golden_pos = np.array(
            [
                [[1, 0, 1, 1, 1, 1, 3]],
                [[1, 0, 1, 1, 2, 2, 3]],
                [[1, 0, 1, 2, 1, 2, 3]],
            ],
            dtype=np.int64,
        )
        return verify_multimodal_binding(m, ids, position_ids=golden_pos, attention_mask=attn)

    cases.append(
        (
            "PB-S07",
            "control_safe",
            EpistemicVerdict.SAFE,
            set(),
            "Independent golden left-padded 2x2 image M-RoPE (non-circular reference)",
            c21,
        )
    )

    # --- 4 HONEST EPISTEMIC UNKNOWN CASES ---

    # 22. Hidden dimension < 64 -> UNKNOWN
    def c22() -> VerificationReport:
        m = MultimodalManifest(
            samples=[SampleManifest(sample_id=0, images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)])]
        )
        ids, attn = build_multimodal_sequence(m)
        embeds = np.ones((ids.shape[0], ids.shape[1], 32), dtype=np.float32)
        return verify_multimodal_binding(m, ids, inputs_embeds=embeds, attention_mask=attn)

    cases.append(
        (
            "PB-K01",
            "epistemic_unknown",
            EpistemicVerdict.UNKNOWN,
            {PixBindCause.INSUFFICIENT_SENTINEL_DIM},
            "hidden_dim=32 < 64 fails closed to UNKNOWN (INSUFFICIENT_SENTINEL_DIM)",
            c22,
        )
    )

    # 23. Linear projector / LayerNorm mixing -> UNKNOWN
    def c23() -> VerificationReport:
        m = MultimodalManifest(
            samples=[SampleManifest(sample_id=0, images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)])]
        )
        ids, attn, embeds, _ = _make_clean_inputs(m, hidden_dim=128)
        rng = np.random.default_rng(123)
        proj = rng.normal(0.0, 0.25, size=(128, 128)).astype(np.float32)
        mixed = embeds @ proj
        return verify_multimodal_binding(m, ids, inputs_embeds=mixed, attention_mask=attn)

    cases.append(
        (
            "PB-K02",
            "epistemic_unknown",
            EpistemicVerdict.UNKNOWN,
            {PixBindCause.UNMODELED_EMBEDDING_MIXING},
            "Unmodeled linear projector mixing fails closed to UNKNOWN (never false positive)",
            c23,
        )
    )

    # 24. 1D RoPE position_ids of shape (B, S) -> UNKNOWN
    def c24() -> VerificationReport:
        m = MultimodalManifest(
            samples=[SampleManifest(sample_id=0, images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)])]
        )
        ids, attn = build_multimodal_sequence(m)
        pos_1d = np.arange(ids.shape[1], dtype=np.int64)[None, :]
        return verify_multimodal_binding(m, ids, position_ids=pos_1d, attention_mask=attn)

    cases.append(
        (
            "PB-K03",
            "epistemic_unknown",
            EpistemicVerdict.UNKNOWN,
            {PixBindCause.NON_3D_POSITION_IDS},
            "1D RoPE position_ids (B, S) fails closed to UNKNOWN (NON_3D_POSITION_IDS)",
            c24,
        )
    )

    # 25. Video with T > 1 missing temporal scaling metadata -> UNKNOWN
    def c25() -> VerificationReport:
        m = MultimodalManifest(
            samples=[
                SampleManifest(
                    sample_id=0,
                    images=[
                        ImageGridSpec(
                            image_id=0,
                            grid_t=3,
                            grid_h=4,
                            grid_w=4,
                            modality=Modality.VIDEO,
                        )
                    ],
                )
            ]
        )
        ids, attn = build_multimodal_sequence(m)
        pos_3d = np.zeros((3, ids.shape[0], ids.shape[1]), dtype=np.int64)
        return verify_multimodal_binding(m, ids, position_ids=pos_3d, attention_mask=attn)

    cases.append(
        (
            "PB-K04",
            "epistemic_unknown",
            EpistemicVerdict.UNKNOWN,
            {PixBindCause.UNSUPPORTED_VIDEO_TEMPORAL_SCALE},
            "Video T=3 without second_per_grid_t/tokens_per_second fails closed to UNKNOWN",
            c25,
        )
    )

    return cases


def run_benchmark() -> BenchSummary:
    """Execute all 25 PixBindBench cases with exact cause-set verification & strict accounting."""
    cases = _build_cases()
    results: list[BenchCaseResult] = []
    t_total0 = time.perf_counter()

    tp = fp = fn = tn = unk_exp = unk_match = unk_false_unsafe = unk_false_safe = 0

    for case_id, category, exp_verdict, exp_causes, desc, fn_call in cases:
        t0 = time.perf_counter()
        try:
            report = fn_call()
            obs_verdict = report.verdict
            obs_causes = list(report.causes)
        except Exception:
            obs_verdict = EpistemicVerdict.UNKNOWN
            obs_causes = []
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        verdict_ok = obs_verdict == exp_verdict
        cause_ok = set(obs_causes) == exp_causes
        passed = verdict_ok and cause_ok

        if exp_verdict == EpistemicVerdict.UNSAFE:
            if passed:
                tp += 1
            else:
                fn += 1
        elif exp_verdict == EpistemicVerdict.SAFE:
            if passed:
                tn += 1
            else:
                fp += 1
        elif exp_verdict == EpistemicVerdict.UNKNOWN:
            unk_exp += 1
            if passed:
                unk_match += 1
            elif obs_verdict == EpistemicVerdict.UNSAFE:
                unk_false_unsafe += 1
            elif obs_verdict == EpistemicVerdict.SAFE:
                unk_false_safe += 1

        results.append(
            BenchCaseResult(
                case_id=case_id,
                category=category,
                expected_verdict=exp_verdict,
                observed_verdict=obs_verdict,
                expected_causes=sorted(exp_causes, key=lambda c: c.value),
                observed_causes=obs_causes,
                passed=passed,
                elapsed_ms=round(elapsed_ms, 3),
                description=desc,
            )
        )

    total_elapsed_ms = (time.perf_counter() - t_total0) * 1000.0
    passed_count = sum(1 for r in results if r.passed)
    return BenchSummary(
        total_cases=len(results),
        passed_cases=passed_count,
        failed_cases=len(results) - passed_count,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        true_negatives=tn,
        unknown_expected=unk_exp,
        unknown_matched=unk_match,
        unknown_false_unsafe=unk_false_unsafe,
        unknown_false_safe=unk_false_safe,
        total_elapsed_ms=round(total_elapsed_ms, 2),
        results=results,
    )
