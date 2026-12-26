"""Adversarial regression tests covering every P0 & P1 finding from Codex + Claude gstack /review."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from pixbind.cli import app
from pixbind.lint.vlm_linter import lint_path, lint_source
from pixbind.minimizer.ddmin import generate_standalone_reproducer, minimize_failing_manifest
from pixbind.models import (
    EpistemicVerdict,
    ImageGridSpec,
    Modality,
    MultimodalManifest,
    PatchOrigin,
    PixBindCause,
    SampleManifest,
    VerificationReport,
)
from pixbind.mrope.lattice import compute_qwen_mrope_reference, verify_mrope_positions
from pixbind.provenance.verifier import (
    build_sentinel_stream,
    expand_manifest_for_beams,
    scatter_visual_embeds,
    verify_visual_provenance,
)
from pixbind.report.html_report import render_html_report
from pixbind.report.sarif import verification_report_to_sarif
from pixbind.sentinel.codec import cast_bfloat16_sim, decode_patch_origin, encode_patch_origin
from pixbind.verifier import build_multimodal_sequence, verify_multimodal_binding

runner = CliRunner()


# --- P0-01: Exact Z^3 arithmetic (no int64 wraparound / uint64 overflow false-SAFE) ---


def test_p0_01_mrope_int64_wraparound_and_uint64_rejected() -> None:
    m = MultimodalManifest(samples=[SampleManifest(sample_id=0, images=[])])
    ids = np.array([[10, 11]], dtype=np.int64)
    wrap_pos = np.tile(np.array([2**63 - 1, -(2**63)], dtype=np.int64), (3, 1, 1))
    res = verify_mrope_positions(m, ids, wrap_pos)
    assert res.verdict == EpistemicVerdict.UNSAFE

    u64_pos = np.tile(np.array([2**64 - 1, 0], dtype=np.uint64), (3, 1, 1))
    with pytest.raises(ValueError, match="INT64_MAX"):
        verify_mrope_positions(m, ids, u64_pos)


# --- P0-02: Fractional video temporal scaling matches Qwen2.5-VL trunc(t * spg * tps) ---


@pytest.mark.parametrize(
    ("spg", "tps", "grid_t", "expected_t"),
    [
        (0.75, 2.0, 3, [0, 1, 3]),
        (0.5, 3.0, 4, [0, 1, 3, 4]),
        (0.5, 1.0, 4, [0, 0, 1, 1]),
    ],
)
def test_p0_02_fractional_video_temporal_offsets_exact(
    spg: float, tps: float, grid_t: int, expected_t: list[int]
) -> None:
    m = MultimodalManifest(
        samples=[
            SampleManifest(
                sample_id=0,
                images=[
                    ImageGridSpec(
                        image_id=0,
                        grid_t=grid_t,
                        grid_h=2,
                        grid_w=2,
                        spatial_merge_size=2,
                        modality=Modality.VIDEO,
                        second_per_grid_t=spg,
                        tokens_per_second=tps,
                    )
                ],
            )
        ]
    )
    ids = np.array([[152] * grid_t + [10]], dtype=np.int64)
    pos, _ = compute_qwen_mrope_reference(m, ids)
    assert pos[0, 0, :grid_t].tolist() == expected_t
    assert pos[0, 0, grid_t] == max(expected_t) + 1


# --- P0-03 & P0-04: Continuation slice & attention_mask consistency ---


def test_p0_03_p0_04_continuation_mismatch_and_bad_mask_rejected() -> None:
    local_m = MultimodalManifest(
        samples=[SampleManifest(sample_id=0, images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)])]
    )
    full_m = MultimodalManifest(samples=[SampleManifest(sample_id=0, images=[])])
    local_ids = np.array([[151, 151, 151, 151]], dtype=np.int64)
    full_ids = np.array([[8, 9, 10, 11, 12]], dtype=np.int64)
    diag = np.broadcast_to(np.array([1, 2, 3, 4], dtype=np.int64)[None, None, :], (3, 1, 4))

    with pytest.raises(ValueError, match="does not match"):
        verify_mrope_positions(
            local_m,
            local_ids,
            diag,
            continuation_offset=1,
            full_input_ids=full_ids,
            full_manifest=full_m,
        )

    # Wrong local attention_mask shape or mismatch with full_attention_mask
    ids2 = np.array([[10, 11]], dtype=np.int64)
    full_ids2 = np.array([[9, 10, 11]], dtype=np.int64)
    pos2 = np.broadcast_to(np.array([1, 66], dtype=np.int64)[None, None, :], (3, 1, 2))
    with pytest.raises(ValueError, match="attention_mask shape"):
        verify_mrope_positions(
            full_m,
            ids2,
            pos2,
            attention_mask=np.array([[1]], dtype=np.int64),
            full_input_ids=full_ids2,
            full_manifest=full_m,
        )
    with pytest.raises(ValueError, match="does not match full_attention_mask"):
        verify_mrope_positions(
            full_m,
            ids2,
            pos2,
            attention_mask=np.array([[0, 0]], dtype=np.int64),
            full_input_ids=full_ids2,
            full_attention_mask=np.array([[1, 1, 1]], dtype=np.int64),
            full_manifest=full_m,
        )


# --- P0-05: Strict IMAGE vs VIDEO modality separation ---


def test_p0_05_image_video_modality_swap_and_stray_video_caught() -> None:
    m = MultimodalManifest(
        samples=[
            SampleManifest(
                sample_id=0,
                images=[
                    ImageGridSpec(image_id=0, grid_t=1, grid_h=2, grid_w=2, modality=Modality.IMAGE),
                    ImageGridSpec(image_id=1, grid_t=1, grid_h=2, grid_w=2, modality=Modality.VIDEO),
                ],
            )
        ]
    )
    # Swapped token types: video first, image second!
    swapped_ids = np.array([[152, 10, 151]], dtype=np.int64)
    txt = np.zeros((1, 3, 64), dtype=np.float32)
    vis = build_sentinel_stream(m, 64)
    embeds = scatter_visual_embeds(swapped_ids, txt, vis)
    diag = np.broadcast_to(np.array([0, 1, 2], dtype=np.int64)[None, None, :], (3, 1, 3))

    rep = verify_multimodal_binding(m, swapped_ids, inputs_embeds=embeds, position_ids=diag)
    assert rep.verdict == EpistemicVerdict.UNSAFE
    assert PixBindCause.VISUAL_MODALITY_MISMATCH in rep.causes

    # Stray video token in text-only manifest MUST fail
    text_m = MultimodalManifest(samples=[SampleManifest(sample_id=0, images=[])])
    stray_ids = np.array([[152]], dtype=np.int64)
    res_p = verify_visual_provenance(text_m, stray_ids, np.zeros((1, 1, 64), dtype=np.float32))
    assert res_p.verdict == EpistemicVerdict.UNSAFE
    assert PixBindCause.VISUAL_COUNT_MISMATCH in res_p.causes


# --- P0-06: Duplicate sample_id & image_id rejected at model construction ---


def test_p0_06_duplicate_sample_and_image_ids_rejected() -> None:
    with pytest.raises(ValidationError, match="Duplicate image_id"):
        SampleManifest(
            sample_id=0,
            images=[
                ImageGridSpec(image_id=0, grid_t=1, grid_h=2, grid_w=2),
                ImageGridSpec(image_id=0, grid_t=1, grid_h=2, grid_w=2),
            ],
        )

    with pytest.raises(ValidationError, match="Duplicate sample_id"):
        MultimodalManifest(
            samples=[
                SampleManifest(sample_id=7, images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=2, grid_w=2)]),
                SampleManifest(sample_id=7, images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=2, grid_w=2)]),
            ]
        )

    with pytest.raises(ValidationError, match="Reserved token IDs"):
        MultimodalManifest(samples=[], image_token_id=151, video_token_id=151)


# --- P0-07: All-masked row with images -> UNSAFE; all-masked text-only -> UNKNOWN ---


def test_p0_07_all_masked_rows_never_vacuous_safe() -> None:
    img_m = MultimodalManifest(
        samples=[SampleManifest(sample_id=0, images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)])]
    )
    ids = np.array([[0]], dtype=np.int64)
    attn = np.array([[0]], dtype=np.int64)
    pos = np.full((3, 1, 1), 41, dtype=np.int64)
    res_img = verify_mrope_positions(img_m, ids, pos, attention_mask=attn)
    assert res_img.verdict == EpistemicVerdict.UNSAFE
    assert PixBindCause.MROPE_GRID_MISMATCH in res_img.causes

    txt_m = MultimodalManifest(samples=[SampleManifest(sample_id=0, images=[])])
    res_txt = verify_mrope_positions(txt_m, ids, pos, attention_mask=attn)
    assert res_txt.verdict == EpistemicVerdict.UNKNOWN
    assert PixBindCause.EMPTY_ACTIVE_SEQUENCE in res_txt.causes


# --- P0-09 & P0-10: Exhaustive bug_mode, effective num_beams, fixpoint ddmin ---


def test_p0_09_p0_10_reproducer_modes_and_fixpoint_ddmin(tmp_path: Path) -> None:
    m = MultimodalManifest(
        samples=[
            SampleManifest(
                sample_id=0,
                images=[
                    ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4),
                    ImageGridSpec(image_id=1, grid_t=1, grid_h=4, grid_w=4),
                ],
            )
        ],
        num_beams=1,  # default num_beams=1!
    )
    with pytest.raises(ValueError, match="Unsupported bug_mode"):
        generate_standalone_reproducer(m, [], bug_mode="unknown_mode")  # type: ignore[arg-type]

    # Even when manifest had num_beams=1, beam_repeat_interleave reproducer normalizes NUM_BEAMS=2!
    code = generate_standalone_reproducer(
        m, [PixBindCause.BEAM_IMAGE_GROUP_CORRUPTED], bug_mode="beam_repeat_interleave"
    )
    assert "NUM_BEAMS = 2" in code
    script = tmp_path / "beam_repro.py"
    script.write_text(code, encoding="utf-8")
    p = subprocess.run([sys.executable, "-O", str(script)], capture_output=True, text=True, check=False)
    assert p.returncode == 1
    assert "BEAM_IMAGE_GROUP_CORRUPTED" in p.stdout

    # mrope_flat_visual mode independently verifies M-RoPE flattening
    mrope_code = generate_standalone_reproducer(
        m, [PixBindCause.MROPE_AXIS_DEGENERATE], bug_mode="mrope_flat_visual"
    )
    mscript = tmp_path / "mrope_repro.py"
    mscript.write_text(mrope_code, encoding="utf-8")
    pm = subprocess.run([sys.executable, "-O", str(mscript)], capture_output=True, text=True, check=False)
    assert pm.returncode == 1
    assert "MROPE_AXIS_DEGENERATE" in pm.stdout

    # Fixpoint ddmin allows reducing down to 0 images when failure persists with 0 images!
    def _always_fails_with_sample0(sub: MultimodalManifest) -> VerificationReport:
        if any(s.sample_id == 0 for s in sub.samples):
            return VerificationReport(
                verdict=EpistemicVerdict.UNSAFE,
                causes=[PixBindCause.MROPE_AXIS_DEGENERATE],
            )
        return VerificationReport(verdict=EpistemicVerdict.SAFE)

    res = minimize_failing_manifest(m, _always_fails_with_sample0, bug_mode="mrope_flat_visual")
    assert res.minimized_samples == 1
    assert res.minimized_images == 0


# --- P1-01, P1-05, P1-06, P1-08: Precedence, overflow-safe codec, row-clone under beams, unscattered ---


def test_p1_codec_overflow_zero_channel_and_quiet_nan() -> None:
    origin = PatchOrigin(sample_id=1, image_id=2, t=0, h=1, w=1)
    x = encode_patch_origin(origin, 64).astype(np.float64) * 1e308
    x[1] = 0.0
    assert not decode_patch_origin(x).is_valid

    with pytest.raises(ValueError, match="magnitude_rtol"):
        decode_patch_origin(encode_patch_origin(origin, 64), magnitude_rtol=float("nan"))

    # Signaling NaN payload stays NaN (never becomes Inf) in cast_bfloat16_sim
    snan = np.array([0x7F800001], dtype=np.uint32).view(np.float32)
    out = cast_bfloat16_sim(snan)
    assert np.isnan(out[0])


def test_p1_unknown_never_masks_unsafe_and_row_clone_under_beams_and_unscattered() -> None:
    # D=32 (UNKNOWN) + missing visual placeholder (UNSAFE) -> UNSAFE wins!
    m = MultimodalManifest(
        samples=[SampleManifest(sample_id=0, images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)])]
    )
    res_d32 = verify_visual_provenance(
        m,
        np.array([[10, 11]], dtype=np.int64),
        np.ones((1, 2, 32), dtype=np.float32),
    )
    assert res_d32.verdict == EpistemicVerdict.UNSAFE
    assert PixBindCause.VISUAL_COUNT_MISMATCH in res_d32.causes

    # Beam + row0 clone reports SLOT_ROW_CLONED (NOT BEAM_IMAGE_GROUP_CORRUPTED)
    m2 = MultimodalManifest(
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
    em2 = expand_manifest_for_beams(m2, 2)
    ids2, attn2 = build_multimodal_sequence(em2)
    txt2 = np.zeros((ids2.shape[0], ids2.shape[1], 64), dtype=np.float32)
    vis2 = build_sentinel_stream(em2, 64)
    cloned = scatter_visual_embeds(ids2, txt2, vis2, buggy_non_bool_row0_clone=True)
    res_clone = verify_visual_provenance(em2, ids2, cloned, attention_mask=attn2)
    assert res_clone.verdict == EpistemicVerdict.UNSAFE
    assert set(res_clone.causes) == {PixBindCause.SLOT_ROW_CLONED}

    # Unscattered visual slot detected when text_embeds baseline is provided
    ids1, attn1 = build_multimodal_sequence(m)
    rng = np.random.default_rng(1)
    txt1 = rng.normal(0.0, 0.2, size=(1, ids1.shape[1], 64)).astype(np.float32)
    res_unscat = verify_visual_provenance(m, ids1, txt1.copy(), attention_mask=attn1, text_embeds=txt1)
    assert res_unscat.verdict == EpistemicVerdict.UNSAFE
    assert PixBindCause.VISUAL_SLOT_UNSCATTERED in res_unscat.causes


def test_p1_modal_delta_pinpoints_corrupt_token0_only() -> None:
    m = MultimodalManifest(
        samples=[SampleManifest(sample_id=0, images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)])]
    )
    ids, attn = build_multimodal_sequence(m)
    pos, _ = compute_qwen_mrope_reference(m, ids, attention_mask=attn)
    pos_bad = pos.copy()
    pos_bad[0, 0, 0] += 3  # corrupt ONLY token 0!
    res = verify_mrope_positions(m, ids, pos_bad, attention_mask=attn)
    assert res.verdict == EpistemicVerdict.UNSAFE
    assert res.violated_tokens == 1
    assert res.findings[0].seq_pos == 0


# --- Linter P0-1, P1-1, P1-2, P1-4: hidden ancestor dirs, scoping, subscript assign, PB000 ---


def test_linter_hidden_parent_scoping_subscript_and_syntax_error(tmp_path: Path) -> None:
    hidden_parent = tmp_path / ".worktree" / "proj"
    hidden_parent.mkdir(parents=True)
    f = hidden_parent / "glue.py"
    f.write_text(
        """\
def func_a(ids, embeds, vis):
    mask = (ids == 151).long().unsqueeze(-1)
    embeds[mask] = vis

def func_b(ids, embeds, vis):
    mask = (ids == 151).long()
    mask = mask.bool()
    return embeds.masked_scatter(mask, vis)
""",
        encoding="utf-8",
    )
    rep = lint_path(hidden_parent)
    assert rep.files_scanned == 1
    pb001 = [x for x in rep.findings if x.rule_id == "PB001"]
    assert len(pb001) == 1  # Only func_a flagged; func_b killed taint via .bool()!
    assert pb001[0].line == 3

    # Syntax error emits PB000 (not silently clean!)
    bad_findings = lint_source("def broken(:\n", "broken.py")
    assert len(bad_findings) == 1
    assert bad_findings[0].rule_id == "PB000"


# --- CLI P1-7, P1-8, P1-12, P1-13: full-manifest, bad NPZ, write error -> exit 2, SARIF UNKNOWN ---


def test_cli_strict_validation_write_error_exit2_and_sarif_unknown(tmp_path: Path) -> None:
    m = MultimodalManifest(
        samples=[SampleManifest(sample_id=0, images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)])]
    )
    m_path = tmp_path / "m.json"
    m_path.write_text(m.model_dump_json(), encoding="utf-8")

    # Fractional input_ids -> exit 2 (NOT SAFE!)
    bad_npz = tmp_path / "bad_float.npz"
    np.savez(
        bad_npz,
        input_ids=np.array([[10.5, 11.2]], dtype=np.float32),
        inputs_embeds=np.zeros((1, 2, 64), dtype=np.float32),
    )
    r_float = runner.invoke(app, ["verify", str(m_path), str(bad_npz)])
    assert r_float.exit_code == 2

    # Unwritable --sarif-out (path is an existing directory!) -> exit 2 (NOT exit 1!)
    ids, attn = build_multimodal_sequence(m)
    txt = np.zeros((1, ids.shape[1], 64), dtype=np.float32)
    vis = build_sentinel_stream(m, 64)
    ok_npz = tmp_path / "ok.npz"
    np.savez(ok_npz, input_ids=ids, inputs_embeds=scatter_visual_embeds(ids, txt, vis), attention_mask=attn)
    r_io = runner.invoke(app, ["verify", str(m_path), str(ok_npz), "--sarif-out", str(tmp_path)])
    assert r_io.exit_code == 2

    # SARIF for cause-level UNKNOWN (D=32) MUST emit non-empty warning result!
    unk_rep = verify_multimodal_binding(m, ids, inputs_embeds=np.ones((1, ids.shape[1], 32), dtype=np.float32))
    assert unk_rep.verdict == EpistemicVerdict.UNKNOWN
    sarif = verification_report_to_sarif(unk_rep)
    assert len(sarif["runs"][0]["results"]) >= 1
    assert sarif["runs"][0]["results"][0]["level"] == "warning"
    assert sarif["runs"][0]["invocations"][0]["properties"]["verdict"] == "UNKNOWN"

    # HTML escaping of special characters
    xss_rep = unk_rep.model_copy(update={"summary": "<script>alert('x')</script> & \"quote\""})
    html_out = render_html_report(xss_rep)
    assert "<script>" not in html_out
    assert "&lt;script&gt;" in html_out

    # CLI --full-manifest continuation verification succeeds (exit 0)
    t2 = MultimodalManifest(
        samples=[SampleManifest(sample_id=0, images=[ImageGridSpec(image_id=1, grid_t=1, grid_h=2, grid_w=2)])]
    )
    full = MultimodalManifest(
        samples=[
            SampleManifest(
                sample_id=0,
                images=[
                    ImageGridSpec(image_id=0, grid_t=1, grid_h=2, grid_w=2),
                    ImageGridSpec(image_id=1, grid_t=1, grid_h=2, grid_w=2),
                ],
            )
        ]
    )
    t2_p = tmp_path / "t2.json"
    full_p = tmp_path / "full.json"
    t2_p.write_text(t2.model_dump_json(), encoding="utf-8")
    full_p.write_text(full.model_dump_json(), encoding="utf-8")
    t1_ids = np.array([[10, 151]], dtype=np.int64)
    t2_ids = np.array([[10, 151]], dtype=np.int64)
    full_ids = np.concatenate([t1_ids, t2_ids], axis=1)
    full_pos, _ = compute_qwen_mrope_reference(full, full_ids)
    cont_npz = tmp_path / "cont.npz"
    np.savez(
        cont_npz,
        input_ids=t2_ids,
        position_ids=full_pos[:, :, 2:],
        full_input_ids=full_ids,
        continuation_offset=np.int64(2),
    )
    r_cont = runner.invoke(
        app, ["verify", str(t2_p), str(cont_npz), "--full-manifest", str(full_p), "--json"]
    )
    assert r_cont.exit_code == 0, r_cont.output
    assert json.loads(r_cont.stdout)["verdict"] == "SAFE"

    # CLI minimize with custom image_token_id=777 succeeds!
    custom_m = MultimodalManifest(
        samples=[
            SampleManifest(
                sample_id=0,
                images=[
                    ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4),
                    ImageGridSpec(image_id=1, grid_t=1, grid_h=4, grid_w=4),
                ],
            )
        ],
        image_token_id=777,
    )
    cm_path = tmp_path / "custom.json"
    cm_path.write_text(custom_m.model_dump_json(), encoding="utf-8")
    r_min = runner.invoke(app, ["minimize", str(cm_path), "--json"])
    assert r_min.exit_code == 0, r_min.output
    assert json.loads(r_min.stdout)["minimized_images"] == 2
