"""Built-in CPU-only <100ms interactive demo for pixbind."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pixbind.lint.vlm_linter import lint_source
from pixbind.minimizer.ddmin import minimize_failing_manifest
from pixbind.models import (
    ImageGridSpec,
    LintFinding,
    MinimizationResult,
    MultimodalManifest,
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


@dataclass(frozen=True)
class DemoOutcome:
    """Structured results from the built-in zero-GPU pixbind demo."""

    clean_bf16_scaled_report: VerificationReport
    beam_49274_bug_report: VerificationReport
    stale_rope_deltas_report: VerificationReport
    minimization: MinimizationResult
    lint_findings: list[LintFinding]


_DEMO_LINT_SNIPPET = """\
def buggy_vlm_glue(self, input_ids, inputs_embeds, pixel_values, image_grid_thw, cache_length):
    # Bug 1 (PB001): non-bool int64 mask passed to masked_scatter
    mask = (input_ids == 151).long()
    inputs_embeds = inputs_embeds.masked_scatter(mask, image_embeds)

    # Bug 2 (PB002): per-image repeat_interleave scrambles multi-image beams (transformers#49274)
    pixel_values = pixel_values.repeat_interleave(2, dim=0)
    image_grid_thw = image_grid_thw.repeat_interleave(2, dim=0)

    # Bug 3 (PB003): cached rope_deltas reuse without checking new image_grid_thw
    if self.rope_deltas is not None and cache_length > 0:
        position_ids = position_ids + self.rope_deltas

    # Bug 4 (PB004): raw grid_thw.prod() without dividing by spatial_merge_size**2 (vllm#23371)
    num_tokens = image_grid_thw.prod(-1)
    return inputs_embeds, num_tokens
"""


def run_demo() -> DemoOutcome:
    """Execute the deterministic pure-NumPy CPU demo (<100ms)."""
    rng = np.random.default_rng(42)
    hidden_dim = 128
    embed_scale = float(np.sqrt(hidden_dim))

    # 1. Clean multi-image beam-expanded batch in simulated BF16 + sqrt(D) embed_scale -> SAFE
    base_manifest = MultimodalManifest(
        samples=[
            SampleManifest(
                sample_id=0,
                images=[
                    ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4, spatial_merge_size=2),
                    ImageGridSpec(image_id=1, grid_t=1, grid_h=4, grid_w=4, spatial_merge_size=2),
                ],
            )
        ],
        spatial_merge_size=2,
    )
    expanded_manifest = expand_manifest_for_beams(base_manifest, num_beams=2)
    ids_exp, attn_exp = build_multimodal_sequence(expanded_manifest)
    text_embeds = rng.normal(0.0, 0.2, size=(ids_exp.shape[0], ids_exp.shape[1], hidden_dim)).astype(
        np.float32
    )
    base_sentinels = build_sentinel_stream(base_manifest, hidden_dim, amplitude=1.0)
    clean_vis = expand_visual_features_for_beams(
        base_manifest, base_sentinels, num_beams=2, buggy_per_image_repeat=False
    )
    # Apply BF16 quantization AND Gemma3/LLaVA sqrt(D) positive scaling
    clean_vis_bf16 = cast_bfloat16_sim(clean_vis * embed_scale)
    clean_embeds = scatter_visual_embeds(ids_exp, text_embeds, clean_vis_bf16)
    ref_pos, _ = compute_qwen_mrope_reference(expanded_manifest, ids_exp, attention_mask=attn_exp)
    clean_report = verify_multimodal_binding(
        expanded_manifest,
        ids_exp,
        inputs_embeds=clean_embeds,
        position_ids=ref_pos,
        attention_mask=attn_exp,
        metadata={"demo": "clean_bf16_scaled"},
    )

    # 2. transformers#49274 multi-image beam corruption: [A, B] -> [A, A] / [B, B] -> UNSAFE
    buggy_vis = expand_visual_features_for_beams(
        base_manifest, base_sentinels, num_beams=2, buggy_per_image_repeat=True
    )
    buggy_embeds = scatter_visual_embeds(ids_exp, text_embeds, buggy_vis)
    beam_bug_report = verify_multimodal_binding(
        expanded_manifest,
        ids_exp,
        inputs_embeds=buggy_embeds,
        position_ids=ref_pos,
        attention_mask=attn_exp,
        metadata={"demo": "beam_49274_bug"},
    )

    # 3. Cached Turn-2 image flattened to 1D text positions by stale rope_deltas -> UNSAFE
    t1_manifest = MultimodalManifest(
        samples=[
            SampleManifest(
                sample_id=0,
                images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4, spatial_merge_size=2)],
            )
        ],
        spatial_merge_size=2,
    )
    t2_manifest = MultimodalManifest(
        samples=[
            SampleManifest(
                sample_id=0,
                images=[ImageGridSpec(image_id=1, grid_t=1, grid_h=4, grid_w=4, spatial_merge_size=2)],
            )
        ],
        spatial_merge_size=2,
    )
    full_manifest = MultimodalManifest(
        samples=[
            SampleManifest(
                sample_id=0,
                images=[
                    ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4, spatial_merge_size=2),
                    ImageGridSpec(image_id=1, grid_t=1, grid_h=4, grid_w=4, spatial_merge_size=2),
                ],
            )
        ],
        spatial_merge_size=2,
    )
    t1_ids, t1_attn = build_multimodal_sequence(t1_manifest)
    t2_ids, t2_attn = build_multimodal_sequence(t2_manifest)
    full_ids = np.concatenate([t1_ids, t2_ids], axis=1)
    full_attn = np.concatenate([t1_attn, t2_attn], axis=1)
    _, t1_deltas = compute_qwen_mrope_reference(t1_manifest, t1_ids, attention_mask=t1_attn)
    # Stale rope_deltas 1D continuation: arange(cache_len, cache_len + t2_len) + t1_deltas
    cache_len = t1_ids.shape[1]
    t2_len = t2_ids.shape[1]
    stale_1d = np.arange(cache_len, cache_len + t2_len, dtype=np.int64) + int(t1_deltas[0, 0])
    stale_pos = np.broadcast_to(stale_1d[None, None, :], (3, 1, t2_len)).copy()
    stale_rope_report = verify_multimodal_binding(
        t2_manifest,
        t2_ids,
        position_ids=stale_pos,
        attention_mask=t2_attn,
        continuation_offset=cache_len,
        full_input_ids=full_ids,
        full_attention_mask=full_attn,
        full_manifest=full_manifest,
        metadata={"demo": "stale_rope_deltas"},
    )

    # 4. Zeller ddmin minimization: shrink 4-sample / 7-image failing batch -> 1 sample / 2 images
    big_manifest = MultimodalManifest(
        samples=[
            SampleManifest(
                sample_id=0,
                images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=2, grid_w=2, spatial_merge_size=2)],
            ),
            SampleManifest(
                sample_id=1,
                images=[
                    ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4, spatial_merge_size=2),
                    ImageGridSpec(image_id=1, grid_t=1, grid_h=4, grid_w=4, spatial_merge_size=2),
                    ImageGridSpec(image_id=2, grid_t=1, grid_h=2, grid_w=4, spatial_merge_size=2),
                ],
            ),
            SampleManifest(
                sample_id=2,
                images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=2, grid_w=4, spatial_merge_size=2)],
            ),
            SampleManifest(
                sample_id=3,
                images=[
                    ImageGridSpec(image_id=0, grid_t=1, grid_h=2, grid_w=2, spatial_merge_size=2),
                    ImageGridSpec(image_id=1, grid_t=1, grid_h=2, grid_w=2, spatial_merge_size=2),
                ],
            ),
        ],
        num_beams=2,
        spatial_merge_size=2,
    )

    def _eval_buggy_beams(sub: MultimodalManifest) -> VerificationReport:
        exp_m = expand_manifest_for_beams(sub, num_beams=2)
        s_ids, s_attn = build_multimodal_sequence(exp_m)
        s_txt = np.zeros((s_ids.shape[0], s_ids.shape[1], 64), dtype=np.float32)
        s_base = build_sentinel_stream(sub, 64)
        s_bug = expand_visual_features_for_beams(
            sub, s_base, num_beams=2, buggy_per_image_repeat=True
        )
        s_emb = scatter_visual_embeds(s_ids, s_txt, s_bug)
        return verify_multimodal_binding(
            exp_m,
            s_ids,
            inputs_embeds=s_emb,
            attention_mask=s_attn,
        )

    minimization = minimize_failing_manifest(
        big_manifest,
        _eval_buggy_beams,
        bug_mode="beam_repeat_interleave",
    )

    # 5. Static AST linter on multimodal glue snippet
    lint_findings = lint_source(_DEMO_LINT_SNIPPET, file_path="demo_vlm_glue.py")

    return DemoOutcome(
        clean_bf16_scaled_report=clean_report,
        beam_49274_bug_report=beam_bug_report,
        stale_rope_deltas_report=stale_rope_report,
        minimization=minimization,
        lint_findings=lint_findings,
    )
