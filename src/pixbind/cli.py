"""Typer CLI for pixbind with strict exit precedence (2 > 1 > 3 > 0) and durable atomic writes."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import cast

import numpy as np
import typer
from rich.console import Console

from pixbind.bench.suite import run_benchmark
from pixbind.demo import run_demo
from pixbind.lint.vlm_linter import lint_path
from pixbind.minimizer.ddmin import (
    SUPPORTED_BUG_MODES,
    BugMode,
    minimize_captured_trace,
    minimize_failing_manifest,
)
from pixbind.models import EpistemicVerdict, MultimodalManifest, VerificationReport
from pixbind.mrope.lattice import compute_qwen_mrope_reference
from pixbind.provenance.verifier import (
    build_sentinel_stream,
    expand_manifest_for_beams,
    expand_visual_features_for_beams,
    scatter_visual_embeds,
)
from pixbind.report.html_report import render_html_report
from pixbind.report.sarif import dumps_sarif, lint_report_to_sarif, verification_report_to_sarif
from pixbind.report.terminal import (
    render_bench_summary,
    render_demo_outcome,
    render_lint_report,
    render_verification_report,
)
from pixbind.verifier import build_multimodal_sequence, verify_multimodal_binding

app = typer.Typer(
    name="pixbind",
    help="Deterministic VLM visual-feature provenance & 3D M-RoPE lattice verifier.",
    add_completion=False,
    pretty_exceptions_show_locals=False,
)

# Exit codes (strict precedence: 2 > 1 > 3 > 0)
EXIT_SAFE = 0
EXIT_UNSAFE = 1
EXIT_ERROR = 2
EXIT_UNKNOWN = 3


def _atomic_write_text(path: Path, content: str) -> None:
    """Write text atomically with fsync and owner-only 0o600 permissions (POSIX)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".pixbind_tmp_")
    fd_owned = True
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd_owned = False
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        if os.name == "posix":
            os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    except Exception:
        if fd_owned:
            os.close(fd)
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _verdict_to_exit_code(verdict: EpistemicVerdict) -> int:
    if verdict == EpistemicVerdict.UNSAFE:
        return EXIT_UNSAFE
    if verdict == EpistemicVerdict.UNKNOWN:
        return EXIT_UNKNOWN
    return EXIT_SAFE


@app.command()
def demo(
    json_out: bool = typer.Option(False, "--json", help="Emit structured JSON output."),
) -> None:
    """Run the built-in <100ms zero-GPU visual provenance & 3D M-RoPE verification demo."""
    try:
        outcome = run_demo()
        if json_out:
            payload = {
                "clean_bf16_scaled": outcome.clean_bf16_scaled_report.model_dump(mode="json"),
                "beam_49274_bug": outcome.beam_49274_bug_report.model_dump(mode="json"),
                "stale_rope_deltas": outcome.stale_rope_deltas_report.model_dump(mode="json"),
                "minimization": outcome.minimization.model_dump(mode="json"),
                "lint_findings": [f.model_dump(mode="json") for f in outcome.lint_findings],
            }
            typer.echo(json.dumps(payload, indent=2))
        else:
            render_demo_outcome(outcome, Console())
    except Exception as exc:
        Console(stderr=True).print(f"[bold red]pixbind demo error:[/bold red] {exc}")
        raise typer.Exit(EXIT_ERROR) from exc
    raise typer.Exit(EXIT_SAFE)


@app.command()
def verify(
    manifest_file: Path = typer.Argument(
        ..., exists=True, readable=True, help="Path to MultimodalManifest JSON file."
    ),
    tensors_file: Path = typer.Argument(
        ...,
        exists=True,
        readable=True,
        help="Path to .npz archive containing input_ids and inputs_embeds and/or position_ids.",
    ),
    full_manifest_file: Path | None = typer.Option(
        None,
        "--full-manifest",
        exists=True,
        readable=True,
        help="Optional full-context MultimodalManifest JSON for cached Turn-2 continuation verification.",
    ),
    json_out: Path | None = typer.Option(None, "--json-out", help="Write JSON report to path."),
    html_out: Path | None = typer.Option(None, "--html-out", help="Write HTML report to path."),
    sarif_out: Path | None = typer.Option(None, "--sarif-out", help="Write SARIF 2.1.0 report to path."),
    emit_json: bool = typer.Option(False, "--json", help="Print JSON report to stdout."),
) -> None:
    """Verify a captured multimodal trace (.json manifest + .npz tensors)."""
    try:
        manifest = MultimodalManifest.model_validate_json(manifest_file.read_text(encoding="utf-8"))
        full_manifest = (
            MultimodalManifest.model_validate_json(full_manifest_file.read_text(encoding="utf-8"))
            if full_manifest_file is not None
            else None
        )
        with np.load(tensors_file, allow_pickle=False) as data:
            if "input_ids" not in data:
                raise ValueError("NPZ archive must contain 'input_ids'.")
            input_ids = data["input_ids"]
            inputs_embeds = data.get("inputs_embeds")
            text_embeds = data.get("text_embeds")
            position_ids = data.get("position_ids")
            attention_mask = data.get("attention_mask")
            full_input_ids = data.get("full_input_ids")
            full_attention_mask = data.get("full_attention_mask")
            continuation_offset: int | None = None
            if "continuation_offset" in data:
                raw_off = np.asarray(data["continuation_offset"])
                if raw_off.size != 1 or not np.issubdtype(raw_off.dtype, np.integer):
                    raise ValueError(
                        f"continuation_offset must be a scalar integer, got shape={raw_off.shape}, dtype={raw_off.dtype}"
                    )
                continuation_offset = int(raw_off.item())

        report = verify_multimodal_binding(
            manifest,
            input_ids,
            inputs_embeds=inputs_embeds,
            text_embeds=text_embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            continuation_offset=continuation_offset,
            full_input_ids=full_input_ids,
            full_attention_mask=full_attention_mask,
            full_manifest=full_manifest,
        )

        # Keep ALL output serialization inside operational error handler so I/O failure -> EXIT_ERROR (2)
        if json_out is not None:
            _atomic_write_text(json_out, report.model_dump_json(indent=2))
        if html_out is not None:
            _atomic_write_text(html_out, render_html_report(report))
        if sarif_out is not None:
            _atomic_write_text(
                sarif_out,
                dumps_sarif(verification_report_to_sarif(report, artifact_uri=str(tensors_file))),
            )

        if emit_json:
            typer.echo(report.model_dump_json(indent=2))
        else:
            render_verification_report(report, Console())
    except Exception as exc:
        Console(stderr=True).print(f"[bold red]pixbind error:[/bold red] {exc}")
        raise typer.Exit(EXIT_ERROR) from exc

    raise typer.Exit(_verdict_to_exit_code(report.verdict))


@app.command()
def lint(
    target: Path = typer.Argument(
        ..., exists=True, help="Python file or directory to statically lint (never executes code)."
    ),
    sarif_out: Path | None = typer.Option(None, "--sarif-out", help="Write SARIF 2.1.0 output."),
    emit_json: bool = typer.Option(False, "--json", help="Print JSON output to stdout."),
) -> None:
    """Statically lint Python VLM glue code for PB001-PB004 anti-patterns (non-executing)."""
    try:
        report = lint_path(target)
        if sarif_out is not None:
            _atomic_write_text(sarif_out, dumps_sarif(lint_report_to_sarif(report)))
        if emit_json:
            typer.echo(report.model_dump_json(indent=2))
        else:
            render_lint_report(report, Console())
    except Exception as exc:
        Console(stderr=True).print(f"[bold red]pixbind lint error:[/bold red] {exc}")
        raise typer.Exit(EXIT_ERROR) from exc

    if report.files_scanned == 0 or report.parse_errors > 0:
        raise typer.Exit(EXIT_ERROR)
    raise typer.Exit(EXIT_UNSAFE if report.error_count > 0 else EXIT_SAFE)


@app.command()
def minimize(
    manifest_file: Path = typer.Argument(
        ..., exists=True, readable=True, help="Path to failing MultimodalManifest JSON."
    ),
    tensors_file: Path | None = typer.Option(
        None,
        "--tensors",
        exists=True,
        readable=True,
        help="Optional real captured failing .npz trace to minimize directly with Zeller ddmin.",
    ),
    bug_mode: str = typer.Option(
        "beam_repeat_interleave",
        "--bug-mode",
        help="Synthetic bug mode (when --tensors is omitted): beam_repeat_interleave | non_bool_row0_clone | mrope_flat_visual.",
    ),
    repro_out: Path | None = typer.Option(
        None, "--repro-out", help="Write standalone zero-pixbind witness script to path."
    ),
    emit_json: bool = typer.Option(False, "--json", help="Emit JSON output to stdout."),
) -> None:
    """Minimize a failing multimodal batch (real --tensors trace or synthetic mode) with Zeller ddmin."""
    try:
        manifest = MultimodalManifest.model_validate_json(manifest_file.read_text(encoding="utf-8"))
        if tensors_file is not None:
            with np.load(tensors_file, allow_pickle=False) as data:
                if "input_ids" not in data:
                    raise ValueError("NPZ archive must contain 'input_ids'.")
                res = minimize_captured_trace(
                    manifest,
                    data["input_ids"],
                    inputs_embeds=data.get("inputs_embeds"),
                    position_ids=data.get("position_ids"),
                    attention_mask=data.get("attention_mask"),
                    text_embeds=data.get("text_embeds"),
                )
        else:
            if bug_mode not in SUPPORTED_BUG_MODES:
                raise ValueError(
                    f"Unsupported --bug-mode: {bug_mode!r}; expected one of {sorted(SUPPORTED_BUG_MODES)}"
                )
            typed_mode = cast(BugMode, bug_mode)

            def _eval_fn(sub: MultimodalManifest) -> VerificationReport:
                if typed_mode == "beam_repeat_interleave":
                    beams = max(2, sub.num_beams)
                    em = expand_manifest_for_beams(sub, beams)
                    s_ids, s_attn = build_multimodal_sequence(em)
                    s_txt = np.zeros((s_ids.shape[0], s_ids.shape[1], 64), dtype=np.float32)
                    s_vis = expand_visual_features_for_beams(
                        sub, build_sentinel_stream(sub, 64), beams, buggy_per_image_repeat=True
                    )
                    return verify_multimodal_binding(
                        em,
                        s_ids,
                        inputs_embeds=scatter_visual_embeds(
                            s_ids,
                            s_txt,
                            s_vis,
                            image_token_id=sub.image_token_id,
                            video_token_id=sub.video_token_id,
                        ),
                        attention_mask=s_attn,
                    )
                if typed_mode == "non_bool_row0_clone":
                    s_ids, s_attn = build_multimodal_sequence(sub)
                    s_txt = np.zeros((s_ids.shape[0], s_ids.shape[1], 64), dtype=np.float32)
                    s_vis = build_sentinel_stream(sub, 64)
                    return verify_multimodal_binding(
                        sub,
                        s_ids,
                        inputs_embeds=scatter_visual_embeds(
                            s_ids,
                            s_txt,
                            s_vis,
                            image_token_id=sub.image_token_id,
                            video_token_id=sub.video_token_id,
                            buggy_non_bool_row0_clone=True,
                        ),
                        attention_mask=s_attn,
                    )
                s_ids, s_attn = build_multimodal_sequence(sub)
                seq_len = s_ids.shape[1]
                bsz = s_ids.shape[0]
                flat = np.broadcast_to(
                    np.arange(seq_len, dtype=np.int64)[None, None, :], (3, bsz, seq_len)
                ).copy()
                compute_qwen_mrope_reference(sub, s_ids, attention_mask=s_attn)
                return verify_multimodal_binding(
                    sub, s_ids, position_ids=flat, attention_mask=s_attn
                )

            res = minimize_failing_manifest(manifest, _eval_fn, bug_mode=typed_mode)
        if repro_out is not None:
            _atomic_write_text(repro_out, res.reproducer_code)

        if emit_json:
            typer.echo(res.model_dump_json(indent=2))
        else:
            Console().print(
                f"Minimized {res.original_samples} samples/{res.original_images} images -> "
                f"{res.minimized_samples} sample(s)/{res.minimized_images} image(s) "
                f"in {res.probes_executed} probes; preserved: {[c.value for c in res.preserved_causes]}"
            )
    except Exception as exc:
        Console(stderr=True).print(f"[bold red]pixbind minimize error:[/bold red] {exc}")
        raise typer.Exit(EXIT_ERROR) from exc
    raise typer.Exit(EXIT_SAFE)


@app.command()
def bench(
    emit_json: bool = typer.Option(False, "--json", help="Emit JSON benchmark summary."),
) -> None:
    """Run the 25-case PixBindBench suite (positives, 0% FPR controls, honest UNKNOWNs)."""
    try:
        summary = run_benchmark()
        if emit_json:
            typer.echo(summary.model_dump_json(indent=2))
        else:
            render_bench_summary(summary, Console())
    except Exception as exc:
        Console(stderr=True).print(f"[bold red]pixbind bench error:[/bold red] {exc}")
        raise typer.Exit(EXIT_ERROR) from exc
    raise typer.Exit(EXIT_SAFE if summary.failed_cases == 0 else EXIT_ERROR)


def main() -> None:
    try:
        app()
    except SystemExit:
        raise
    except Exception as exc:  # pragma: no cover
        Console(stderr=True).print(f"[bold red]pixbind fatal error:[/bold red] {exc}")
        raise SystemExit(EXIT_ERROR) from exc


if __name__ == "__main__":
    main()
