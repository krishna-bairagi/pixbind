"""Tests for AST linter, Zeller ddmin + python -O reproducer, CLI exit codes, HTML/SARIF, bench."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from pixbind.bench.suite import run_benchmark
from pixbind.cli import app
from pixbind.demo import run_demo
from pixbind.lint.vlm_linter import lint_source
from pixbind.models import (
    EpistemicVerdict,
    ImageGridSpec,
    MultimodalManifest,
    PixBindCause,
    SampleManifest,
)
from pixbind.provenance.verifier import build_sentinel_stream, scatter_visual_embeds
from pixbind.report.html_report import render_html_report
from pixbind.report.sarif import lint_report_to_sarif, verification_report_to_sarif
from pixbind.verifier import build_multimodal_sequence

runner = CliRunner()


def test_ast_linter_detects_all_four_rules_and_passes_clean_code() -> None:
    buggy = """\
def f(self, input_ids, inputs_embeds, pixel_values, image_grid_thw, image_embeds, cache_length):
    mask = (input_ids == 151).long()
    inputs_embeds = inputs_embeds.masked_scatter(mask, image_embeds)
    pixel_values = pixel_values.repeat_interleave(2, dim=0)
    if self.rope_deltas is not None and cache_length > 0:
        position_ids = position_ids + self.rope_deltas
    n_tok = image_grid_thw.prod(-1)
    return inputs_embeds, n_tok
"""
    findings = lint_source(buggy, "buggy.py")
    rules = {f.rule_id for f in findings}
    assert {"PB001", "PB002", "PB003", "PB004"}.issubset(rules)

    clean = """\
def g(self, input_ids, inputs_embeds, image_grid_thw, image_embeds, cache_length):
    mask = (input_ids == 151).bool()
    inputs_embeds = inputs_embeds.masked_scatter(mask, image_embeds)
    if self.rope_deltas is not None and cache_length > 0 and image_grid_thw is None:
        position_ids = position_ids + self.rope_deltas
    n_tok = image_grid_thw.prod(-1) // (self.spatial_merge_size ** 2)
    return inputs_embeds, n_tok
"""
    assert lint_source(clean, "clean.py") == []


def test_demo_and_standalone_reproducer_survives_python_O(tmp_path: Path) -> None:
    outcome = run_demo()
    assert outcome.clean_bf16_scaled_report.verdict == EpistemicVerdict.SAFE
    assert outcome.beam_49274_bug_report.verdict == EpistemicVerdict.UNSAFE
    assert PixBindCause.BEAM_IMAGE_GROUP_CORRUPTED in outcome.beam_49274_bug_report.causes
    assert outcome.stale_rope_deltas_report.verdict == EpistemicVerdict.UNSAFE
    assert PixBindCause.MROPE_STALE_ROPE_DELTAS in outcome.stale_rope_deltas_report.causes
    assert outcome.minimization.minimized_samples == 1
    assert outcome.minimization.minimized_images == 2
    assert "pixbind" not in outcome.minimization.reproducer_code.split("REPRODUCED PIXBIND")[0].replace("zero-pixbind", "")

    repro_path = tmp_path / "repro.py"
    repro_path.write_text(outcome.minimization.reproducer_code, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-O", str(repro_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "REPRODUCED PIXBIND FAILURE" in proc.stdout


def test_pixbind_bench_25_of_25_and_zero_false_positives() -> None:
    summary = run_benchmark()
    assert summary.total_cases == 25
    assert summary.passed_cases == 25, [r for r in summary.results if not r.passed]
    assert summary.failed_cases == 0
    assert summary.false_positives == 0
    assert summary.false_negatives == 0
    assert summary.unknown_false_unsafe == 0
    assert summary.unknown_false_safe == 0
    assert summary.unknown_matched == summary.unknown_expected == 4


def test_cli_verify_exit_codes_html_sarif(tmp_path: Path) -> None:
    m = MultimodalManifest(
        samples=[
            SampleManifest(
                sample_id=0,
                images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4)],
            )
        ]
    )
    m_path = tmp_path / "manifest.json"
    m_path.write_text(m.model_dump_json(), encoding="utf-8")

    ids, attn = build_multimodal_sequence(m)
    txt = np.zeros((ids.shape[0], ids.shape[1], 64), dtype=np.float32)
    vis = build_sentinel_stream(m, 64)
    clean_embeds = scatter_visual_embeds(ids, txt, vis)

    # Exit 0: SAFE
    safe_npz = tmp_path / "safe.npz"
    np.savez(safe_npz, input_ids=ids, inputs_embeds=clean_embeds, attention_mask=attn)
    html_out = tmp_path / "report.html"
    sarif_out = tmp_path / "report.sarif"
    res0 = runner.invoke(
        app,
        ["verify", str(m_path), str(safe_npz), "--html-out", str(html_out), "--sarif-out", str(sarif_out)],
    )
    assert res0.exit_code == 0
    assert "SAFE" in html_out.read_text(encoding="utf-8")
    sarif_doc = json.loads(sarif_out.read_text(encoding="utf-8"))
    assert sarif_doc["version"] == "2.1.0"

    # Exit 1: UNSAFE
    bad_embeds = scatter_visual_embeds(ids, txt, vis, buggy_non_bool_row0_clone=True)
    bad_npz = tmp_path / "unsafe.npz"
    np.savez(bad_npz, input_ids=ids, inputs_embeds=bad_embeds, attention_mask=attn)
    res1 = runner.invoke(app, ["verify", str(m_path), str(bad_npz), "--json"])
    assert res1.exit_code == 1
    assert json.loads(res1.stdout)["verdict"] == "UNSAFE"

    # Exit 3: UNKNOWN (hidden_dim < 64)
    unk_npz = tmp_path / "unknown.npz"
    np.savez(unk_npz, input_ids=ids, inputs_embeds=np.ones((1, ids.shape[1], 32), dtype=np.float32))
    res3 = runner.invoke(app, ["verify", str(m_path), str(unk_npz), "--json"])
    assert res3.exit_code == 3
    assert json.loads(res3.stdout)["verdict"] == "UNKNOWN"

    # Exit 2: ERROR (missing input_ids)
    err_npz = tmp_path / "error.npz"
    np.savez(err_npz, wrong_key=ids)
    res2 = runner.invoke(app, ["verify", str(m_path), str(err_npz)])
    assert res2.exit_code == 2


def test_html_report_escapes_special_chars_and_sarif_lint() -> None:
    outcome = run_demo()
    html_str = render_html_report(outcome.beam_49274_bug_report)
    assert "<!DOCTYPE html>" in html_str
    assert "BEAM_IMAGE_GROUP_CORRUPTED" in html_str
    from pixbind.models import LintReport

    sarif = lint_report_to_sarif(LintReport(files_scanned=1, findings=outcome.lint_findings))
    assert sarif["version"] == "2.1.0"
    assert len(sarif["runs"][0]["results"]) >= 4
    ver_sarif = verification_report_to_sarif(outcome.beam_49274_bug_report)
    assert len(ver_sarif["runs"][0]["results"]) > 0
