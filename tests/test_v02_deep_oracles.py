"""Deep v0.2.0 oracle tests: 200-case Qwen2.5-VL differential fuzz, live LLaVA 1D-RoPE,
vectorized 32k-token parity/speed, real captured-trace ddmin, PB005/PB006, and pytest helper.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from pixbind.cli import app
from pixbind.lint.vlm_linter import lint_source
from pixbind.minimizer.ddmin import minimize_captured_trace
from pixbind.models import (
    EpistemicVerdict,
    ImageGridSpec,
    Modality,
    MultimodalManifest,
    PatchOrigin,
    PixBindCause,
    SampleManifest,
)
from pixbind.mrope.lattice import compute_qwen_mrope_reference
from pixbind.provenance.verifier import (
    build_sentinel_stream,
    scatter_visual_embeds,
    verify_visual_provenance,
)
from pixbind.sentinel.codec import (
    decode_patch_origin,
    decode_patch_origins_batch,
    encode_patch_origins,
)
from pixbind.testing import assert_multimodal_binding
from pixbind.verifier import build_multimodal_sequence

os.environ.setdefault("HF_HUB_OFFLINE", "1")
runner = CliRunner()


def test_differential_200_cases_vs_real_transformers_qwen25_get_rope_index() -> None:
    """Prove 0/200 disagreements between pure-NumPy oracle and REAL transformers get_rope_index."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from pixbind.adapters.qwen25_vl_adapter import _build_qwen_token_type_ids, build_tiny_qwen25_vl

    model = build_tiny_qwen25_vl(hidden_size=128, spatial_merge_size=2)
    rng = np.random.default_rng(2026)

    for case_idx in range(200):
        bsz = int(rng.integers(1, 4))
        samples: list[SampleManifest] = []
        img_grids: list[list[int]] = []
        vid_grids: list[list[int]] = []
        vid_spgs: list[float] = []

        for b in range(bsz):
            n_items = int(rng.integers(1, 4))
            specs: list[ImageGridSpec] = []
            for i in range(n_items):
                is_video = bool(rng.random() < 0.4)
                mh = int(rng.integers(1, 4))
                mw = int(rng.integers(1, 4))
                if is_video:
                    gt = int(rng.integers(1, 5))
                    spg = float(rng.choice([0.5, 0.75, 1.0, 1.33, 2.0]))
                    specs.append(
                        ImageGridSpec(
                            image_id=i,
                            grid_t=gt,
                            grid_h=mh * 2,
                            grid_w=mw * 2,
                            spatial_merge_size=2,
                            modality=Modality.VIDEO,
                            second_per_grid_t=spg,
                            tokens_per_second=2.0,
                        )
                    )
                    vid_grids.append([gt, mh * 2, mw * 2])
                    vid_spgs.append(spg)
                else:
                    specs.append(
                        ImageGridSpec(
                            image_id=i,
                            grid_t=1,
                            grid_h=mh * 2,
                            grid_w=mw * 2,
                            spatial_merge_size=2,
                            modality=Modality.IMAGE,
                        )
                    )
                    img_grids.append([1, mh * 2, mw * 2])
            samples.append(SampleManifest(sample_id=b, images=specs))

        manifest = MultimodalManifest(samples=samples, spatial_merge_size=2)
        ids_np, attn_np = build_multimodal_sequence(
            manifest,
            prefix_text_tokens=int(rng.integers(1, 4)),
            inter_image_text_tokens=int(rng.integers(1, 3)),
            suffix_text_tokens=int(rng.integers(1, 4)),
        )
        tt_np = _build_qwen_token_type_ids(ids_np)

        our_pos, our_deltas = compute_qwen_mrope_reference(
            manifest, ids_np, attention_mask=attn_np, pad_fill_value=0
        )

        with torch.no_grad():
            hf_pos, hf_deltas = model.model.get_rope_index(
                input_ids=torch.from_numpy(ids_np),
                mm_token_type_ids=torch.from_numpy(tt_np),
                image_grid_thw=(
                    torch.tensor(img_grids, dtype=torch.long) if img_grids else None
                ),
                video_grid_thw=(
                    torch.tensor(vid_grids, dtype=torch.long) if vid_grids else None
                ),
                second_per_grid_ts=(
                    torch.tensor(vid_spgs, dtype=torch.float32) if vid_spgs else None
                ),
                attention_mask=torch.from_numpy(attn_np),
            )

        hf_pos_np = hf_pos.cpu().numpy()
        hf_deltas_np = hf_deltas.cpu().numpy()

        # Compare every active position AND rope_deltas!
        for b in range(bsz):
            active = attn_np[b] != 0
            assert np.array_equal(our_pos[:, b, active], hf_pos_np[:, b, active]), (
                f"Case {case_idx} row {b} position_ids mismatch!\n"
                f"ours={our_pos[:, b, active]}\nhf={hf_pos_np[:, b, active]}"
            )
        assert np.array_equal(our_deltas, hf_deltas_np), (
            f"Case {case_idx} rope_deltas mismatch! ours={our_deltas}, hf={hf_deltas_np}"
        )


def test_live_llava_1d_rope_probe_universal_and_honest_unknown() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from pixbind.adapters.llava_1d_adapter import run_llava_1d_scenario

    for dtype_str in ("float32", "bfloat16"):
        res = run_llava_1d_scenario("clean_prefill", dtype_str=dtype_str)  # type: ignore[arg-type]
        assert res.report.verdict == EpistemicVerdict.SAFE
        assert res.mrope_only_report is not None
        assert res.mrope_only_report.verdict == EpistemicVerdict.UNKNOWN
        assert PixBindCause.NON_3D_POSITION_IDS in res.mrope_only_report.causes

    res_beam = run_llava_1d_scenario("beam_expand_precomputed")
    assert res_beam.report.verdict == EpistemicVerdict.SAFE

    res_swap = run_llava_1d_scenario("multi_image_swap_bug")
    assert res_swap.report.verdict == EpistemicVerdict.UNSAFE
    assert PixBindCause.MULTI_IMAGE_SWAP in res_swap.report.causes

    res_unscat = run_llava_1d_scenario("unscattered_skip_bug")
    assert res_unscat.report.verdict == EpistemicVerdict.UNSAFE
    assert PixBindCause.VISUAL_SLOT_UNSCATTERED in res_unscat.report.causes


def test_vectorized_decoder_exact_parity_and_32k_long_context_speed() -> None:
    rng = np.random.default_rng(77)
    origins = [
        PatchOrigin(sample_id=i % 256, image_id=(i // 4) % 256, t=0, h=i % 16, w=(i * 3) % 16)
        for i in range(64)
    ]
    valid_vecs = encode_patch_origins(origins, 128, amplitude=11.3137, dtype=np.float32)
    noise_vecs = rng.normal(0.0, 0.3, size=(64, 128)).astype(np.float32)
    # Mix valid, noise, corrupted-bit, zero-channel, and NaN rows
    corrupt = valid_vecs[:4].copy()
    corrupt[0, 17] *= -1.0  # payload bit flip
    corrupt[1, 65] *= -1.0  # tail parity flip
    corrupt[2, 5] = 0.0  # zero channel
    corrupt[3, 10] = np.nan  # NaN
    mixed = np.concatenate([valid_vecs, noise_vecs, corrupt], axis=0)

    b_valid, b_coords = decode_patch_origins_batch(mixed)
    for idx in range(mixed.shape[0]):
        s_out = decode_patch_origin(mixed[idx])
        assert bool(b_valid[idx]) == s_out.is_valid, f"Parity mismatch at row {idx}"
        if s_out.is_valid:
            assert s_out.origin is not None
            assert tuple(int(x) for x in b_coords[idx]) == s_out.origin.as_tuple()

    # 32,768-token long-context provenance + text-bleed scan benchmark
    manifest = MultimodalManifest(
        samples=[
            SampleManifest(
                sample_id=0,
                images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=32, grid_w=32, spatial_merge_size=2)],
            )
        ]
    )
    seq_len = 32_768
    ids = np.full((1, seq_len), 15, dtype=np.int64)
    ids[0, 100 : 100 + 256] = manifest.image_token_id
    embeds = rng.normal(0.0, 0.1, size=(1, seq_len, 128)).astype(np.float32)
    vis = build_sentinel_stream(manifest, 128)
    embeds = scatter_visual_embeds(ids, embeds, vis)

    t0 = time.perf_counter()
    res = verify_visual_provenance(manifest, ids, embeds)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res.verdict == EpistemicVerdict.SAFE
    assert res.total_visual_slots_checked == 256
    assert res.total_text_slots_checked == seq_len - 256
    assert elapsed_ms < 500.0, f"32k-token scan too slow: {elapsed_ms:.1f} ms"


def test_real_captured_trace_ddmin_and_cli_tensors_flag(tmp_path: Path) -> None:
    # 4-sample captured trace where ONLY sample 2 has a MULTI_IMAGE_SWAP bug!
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
            SampleManifest(
                sample_id=2,
                images=[
                    ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4),
                    ImageGridSpec(image_id=1, grid_t=1, grid_h=4, grid_w=4),
                ],
            ),
            SampleManifest(
                sample_id=3,
                images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)],
            ),
        ]
    )
    ids, attn = build_multimodal_sequence(m)
    txt = np.zeros((ids.shape[0], ids.shape[1], 64), dtype=np.float32)
    vis = build_sentinel_stream(m, 64)
    embeds = scatter_visual_embeds(ids, txt, vis)

    # Inject MULTI_IMAGE_SWAP ONLY in sample 2!
    s2_vis_pos = np.flatnonzero((ids[2] == m.image_token_id) & (attn[2] != 0))
    tmp = embeds[2, s2_vis_pos[:4]].copy()
    embeds[2, s2_vis_pos[:4]] = embeds[2, s2_vis_pos[4:8]]
    embeds[2, s2_vis_pos[4:8]] = tmp

    res = minimize_captured_trace(m, ids, inputs_embeds=embeds, attention_mask=attn)
    assert res.original_samples == 4
    assert res.minimized_samples == 1
    assert res.kept_sample_indices == [2]
    assert PixBindCause.MULTI_IMAGE_SWAP in res.preserved_causes

    # Standalone captured-trace reproducer runs zero-pixbind under python -O!
    repro_path = tmp_path / "captured_repro.py"
    repro_path.write_text(res.reproducer_code, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-O", str(repro_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "REPRODUCED CAPTURED TRACE FAILURE" in proc.stdout

    # CLI `pixbind minimize --tensors` end-to-end
    m_path = tmp_path / "m.json"
    t_path = tmp_path / "trace.npz"
    m_path.write_text(m.model_dump_json(), encoding="utf-8")
    np.savez(t_path, input_ids=ids, inputs_embeds=embeds, attention_mask=attn)
    cli_res = runner.invoke(app, ["minimize", str(m_path), "--tensors", str(t_path), "--json"])
    assert cli_res.exit_code == 0, cli_res.output


def test_pb005_pb006_linter_rules_and_pytest_assert_helper() -> None:
    code = """\
def expand_vlm(self, input_ids, position_ids, attention_mask, image_grid_thw):
    position_ids = position_ids.repeat_interleave(2, dim=0)
    position_ids = attention_mask.cumsum(-1) - 1
    return position_ids
"""
    findings = lint_source(code, "vlm_expand.py")
    rules = {f.rule_id for f in findings}
    assert "PB005" in rules
    assert "PB006" in rules

    # PB005 & PB006 false-positive guards: canonical HF 2-line masked_fill_ and ndim==3 branch must pass clean!
    clean_hf = """\
def expand_vlm_clean(self, input_ids, position_ids, attention_mask, image_grid_thw):
    if position_ids.ndim == 3:
        position_ids = position_ids.repeat_interleave(2, dim=1)
    else:
        position_ids = position_ids.repeat_interleave(2, dim=0)
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 1)
    return position_ids
"""
    assert lint_source(clean_hf, "clean_hf.py") == []

    # Round-2 P0-1: captured-trace reproducer independently reproduces non-diagonal M-RoPE swap!
    m_mr = MultimodalManifest(
        samples=[SampleManifest(sample_id=0, images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)])]
    )
    mr_ids, mr_attn = build_multimodal_sequence(m_mr)
    mr_pos, _ = compute_qwen_mrope_reference(m_mr, mr_ids, attention_mask=mr_attn)
    mr_bad = mr_pos.copy()
    # Swap H and W axes (non-diagonal M-RoPE bug!)
    mr_bad[1], mr_bad[2] = mr_pos[2].copy(), mr_pos[1].copy()
    mr_min = minimize_captured_trace(m_mr, mr_ids, position_ids=mr_bad, attention_mask=mr_attn)
    mr_proc = subprocess.run(
        [sys.executable, "-O", "-c", mr_min.reproducer_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert mr_proc.returncode == 1
    assert "REPRODUCED CAPTURED TRACE FAILURE" in mr_proc.stdout

    # assert_multimodal_binding passes on clean, raises crisp AssertionError on UNSAFE
    m = MultimodalManifest(
        samples=[SampleManifest(sample_id=0, images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)])]
    )
    ids, attn = build_multimodal_sequence(m)
    txt = np.zeros((1, ids.shape[1], 64), dtype=np.float32)
    vis = build_sentinel_stream(m, 64)
    clean_embeds = scatter_visual_embeds(ids, txt, vis)
    pos, _ = compute_qwen_mrope_reference(m, ids, attention_mask=attn)
    rep = assert_multimodal_binding(m, ids, inputs_embeds=clean_embeds, position_ids=pos, attention_mask=attn)
    assert rep.verdict == EpistemicVerdict.SAFE

    bad_embeds = scatter_visual_embeds(ids, txt, vis, buggy_non_bool_row0_clone=True)
    with pytest.raises(AssertionError, match="SLOT_ROW_CLONED"):
        assert_multimodal_binding(m, ids, inputs_embeds=bad_embeds, position_ids=pos, attention_mask=attn)
