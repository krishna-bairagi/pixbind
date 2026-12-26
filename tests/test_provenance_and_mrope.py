"""Unit & Hypothesis property tests for Engine 1 (Provenance) and Engine 2 (3D M-RoPE)."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from pixbind.models import (
    EpistemicVerdict,
    ImageGridSpec,
    MultimodalManifest,
    PixBindCause,
    SampleManifest,
)
from pixbind.mrope.lattice import compute_qwen_mrope_reference, verify_mrope_positions
from pixbind.provenance.verifier import (
    build_sentinel_stream,
    expand_manifest_for_beams,
    expand_visual_features_for_beams,
    scatter_visual_embeds,
    verify_visual_provenance,
)
from pixbind.verifier import build_multimodal_sequence, verify_multimodal_binding


@st.composite
def random_manifests(draw: st.DrawFn) -> MultimodalManifest:
    n_samples = draw(st.integers(min_value=1, max_value=3))
    samples: list[SampleManifest] = []
    for s_idx in range(n_samples):
        n_imgs = draw(st.integers(min_value=1, max_value=3))
        imgs: list[ImageGridSpec] = []
        for i_idx in range(n_imgs):
            mh = draw(st.integers(min_value=1, max_value=3))
            mw = draw(st.integers(min_value=1, max_value=3))
            imgs.append(
                ImageGridSpec(
                    image_id=i_idx,
                    grid_t=1,
                    grid_h=mh * 2,
                    grid_w=mw * 2,
                    spatial_merge_size=2,
                )
            )
        samples.append(SampleManifest(sample_id=s_idx, images=imgs))
    return MultimodalManifest(samples=samples, spatial_merge_size=2)


@given(
    manifest=random_manifests(),
    num_beams=st.integers(min_value=1, max_value=3),
    uniform_shift=st.integers(min_value=0, max_value=40),
)
@settings(max_examples=40, deadline=None)
def test_property_clean_batch_always_safe_under_beams_and_uniform_shift(
    manifest: MultimodalManifest,
    num_beams: int,
    uniform_shift: int,
) -> None:
    expanded = expand_manifest_for_beams(manifest, num_beams)
    ids, attn = build_multimodal_sequence(expanded)
    txt = np.zeros((ids.shape[0], ids.shape[1], 64), dtype=np.float32)
    base_vis = build_sentinel_stream(manifest, 64)
    exp_vis = expand_visual_features_for_beams(
        manifest, base_vis, num_beams, buggy_per_image_repeat=False
    )
    embeds = scatter_visual_embeds(ids, txt, exp_vis)
    pos, _ = compute_qwen_mrope_reference(expanded, ids, attention_mask=attn)
    pos_shifted = pos + uniform_shift

    report = verify_multimodal_binding(
        expanded,
        ids,
        inputs_embeds=embeds,
        position_ids=pos_shifted,
        attention_mask=attn,
    )
    assert report.verdict == EpistemicVerdict.SAFE
    assert report.causes == []


@given(manifest=random_manifests(), num_beams=st.integers(min_value=2, max_value=3))
@settings(max_examples=30, deadline=None)
def test_property_buggy_repeat_interleave_caught_whenever_multi_image(
    manifest: MultimodalManifest,
    num_beams: int,
) -> None:
    has_multi = any(len(s.images) >= 2 for s in manifest.samples)
    expanded = expand_manifest_for_beams(manifest, num_beams)
    ids, attn = build_multimodal_sequence(expanded)
    txt = np.zeros((ids.shape[0], ids.shape[1], 64), dtype=np.float32)
    base_vis = build_sentinel_stream(manifest, 64)
    bug_vis = expand_visual_features_for_beams(
        manifest, base_vis, num_beams, buggy_per_image_repeat=True
    )
    embeds = scatter_visual_embeds(ids, txt, bug_vis)
    res = verify_visual_provenance(expanded, ids, embeds, attention_mask=attn)
    if has_multi:
        assert res.verdict == EpistemicVerdict.UNSAFE
        assert PixBindCause.BEAM_IMAGE_GROUP_CORRUPTED in res.causes
    else:
        # Single-image-per-sample is invariant to per-image vs per-sample repeat
        assert res.verdict == EpistemicVerdict.SAFE


def test_mrope_2x2_vs_1x4_grid_confusion_caught() -> None:
    manifest = MultimodalManifest(
        samples=[
            SampleManifest(
                sample_id=0,
                images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4, spatial_merge_size=2)],
            )
        ]
    )
    ids, attn = build_multimodal_sequence(manifest)
    pos, _ = compute_qwen_mrope_reference(manifest, ids, attention_mask=attn)
    # Replace 2x2 visual lattice with 1x4 strip
    vis_idx = np.flatnonzero(ids[0] == manifest.image_token_id)
    anchor = int(pos[0, 0, vis_idx[0]])
    bad_pos = pos.copy()
    bad_pos[1, 0, vis_idx] = anchor
    bad_pos[2, 0, vis_idx] = anchor + np.arange(4, dtype=np.int64)
    res = verify_mrope_positions(manifest, ids, bad_pos, attention_mask=attn)
    assert res.verdict == EpistemicVerdict.UNSAFE
    assert PixBindCause.MROPE_GRID_MISMATCH in res.causes


def test_unknown_verdict_never_false_positive_on_linear_mixing() -> None:
    manifest = MultimodalManifest(
        samples=[
            SampleManifest(
                sample_id=0,
                images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4, spatial_merge_size=2)],
            )
        ]
    )
    ids, attn = build_multimodal_sequence(manifest)
    txt = np.zeros((ids.shape[0], ids.shape[1], 128), dtype=np.float32)
    vis = build_sentinel_stream(manifest, 128)
    embeds = scatter_visual_embeds(ids, txt, vis)
    rng = np.random.default_rng(99)
    mixed = embeds @ rng.normal(0.0, 0.2, size=(128, 128)).astype(np.float32)
    res = verify_visual_provenance(manifest, ids, mixed, attention_mask=attn)
    assert res.verdict == EpistemicVerdict.UNKNOWN
    assert PixBindCause.UNMODELED_EMBEDDING_MIXING in res.causes
