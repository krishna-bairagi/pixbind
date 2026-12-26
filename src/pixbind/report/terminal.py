"""Rich terminal rendering for pixbind reports, lint results, and benchmarks."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from pixbind.demo import DemoOutcome
from pixbind.models import (
    BenchSummary,
    EpistemicVerdict,
    LintReport,
    VerificationReport,
)


def _verdict_style(verdict: EpistemicVerdict) -> str:
    if verdict == EpistemicVerdict.SAFE:
        return "bold green"
    if verdict == EpistemicVerdict.UNSAFE:
        return "bold red"
    return "bold yellow"


def render_verification_report(report: VerificationReport, console: Console | None = None) -> None:
    """Pretty-print a VerificationReport to a Rich console."""
    out = console or Console()
    style = _verdict_style(report.verdict)
    causes_str = ", ".join(c.value for c in report.causes) if report.causes else "none"
    out.print(
        Panel(
            f"[{style}]{report.verdict.value}[/{style}]  (causes: {causes_str})\n{report.summary}",
            title="pixbind Verification Report",
            border_style="red" if report.verdict == EpistemicVerdict.UNSAFE else "green",
        )
    )

    if report.provenance is not None and report.provenance.findings:
        tbl = Table(title="Engine 1: Visual-Slot Provenance Findings (first 12)")
        tbl.add_column("Row", justify="right")
        tbl.add_column("Pos", justify="right")
        tbl.add_column("Cause")
        tbl.add_column("Expected (s,i,t,h,w)")
        tbl.add_column("Observed (s,i,t,h,w)")
        for f in report.provenance.findings[:12]:
            tbl.add_row(
                str(f.batch_row),
                str(f.seq_pos),
                f.cause.value,
                str(f.expected.as_tuple()) if f.expected else "-",
                str(f.observed.as_tuple()) if f.observed else "CORRUPT",
            )
        out.print(tbl)

    if report.mrope is not None and report.mrope.findings:
        tbl = Table(title="Engine 2: 3D M-RoPE Lattice Findings (first 12)")
        tbl.add_column("Row", justify="right")
        tbl.add_column("Pos", justify="right")
        tbl.add_column("Cause")
        tbl.add_column("Expected (t,h,w)")
        tbl.add_column("Observed (t,h,w)")
        for mf in report.mrope.findings[:12]:
            tbl.add_row(
                str(mf.batch_row),
                str(mf.seq_pos),
                mf.cause.value,
                str(mf.expected_pos) if mf.expected_pos else "-",
                str(mf.observed_pos) if mf.observed_pos else "-",
            )
        out.print(tbl)


def render_lint_report(report: LintReport, console: Console | None = None) -> None:
    """Pretty-print a static AST LintReport."""
    out = console or Console()
    tbl = Table(
        title=f"pixbind Static Multimodal Glue Lint ({report.files_scanned} file(s), "
        f"{report.error_count} error(s), {report.warning_count} warning(s))"
    )
    tbl.add_column("Rule")
    tbl.add_column("Severity")
    tbl.add_column("Location")
    tbl.add_column("Message")
    for f in report.findings:
        sev_style = "bold red" if f.severity == "error" else "yellow"
        tbl.add_row(
            f.rule_id,
            f"[{sev_style}]{f.severity.upper()}[/{sev_style}]",
            f"{f.file_path}:{f.line}:{f.col}",
            f.message,
        )
    out.print(tbl)


def render_bench_summary(summary: BenchSummary, console: Console | None = None) -> None:
    """Pretty-print PixBindBench results."""
    out = console or Console()
    tbl = Table(title=f"PixBindBench ({summary.passed_cases}/{summary.total_cases} passed in {summary.total_elapsed_ms:.1f} ms)")
    tbl.add_column("ID")
    tbl.add_column("Category")
    tbl.add_column("Expected")
    tbl.add_column("Observed")
    tbl.add_column("Status")
    tbl.add_column("ms", justify="right")
    tbl.add_column("Description")

    for r in summary.results:
        st = "[green]PASS[/green]" if r.passed else "[red]FAIL[/red]"
        tbl.add_row(
            r.case_id,
            r.category,
            r.expected_verdict.value,
            r.observed_verdict.value,
            st,
            f"{r.elapsed_ms:.2f}",
            r.description,
        )
    out.print(tbl)
    out.print(
        f"Metrics: TP={summary.true_positives}  FP={summary.false_positives}  "
        f"TN={summary.true_negatives}  FN={summary.false_negatives}  "
        f"UNKNOWN={summary.unknown_matched}/{summary.unknown_expected}"
    )


def render_demo_outcome(outcome: DemoOutcome, console: Console | None = None) -> None:
    """Pretty-print the built-in zero-GPU pixbind demo."""
    out = console or Console()
    out.print(
        Panel(
            "pixbind — Deterministic VLM Visual-Feature Provenance & 3D M-RoPE Lattice Verifier\n"
            "Zero GPUs • Zero Downloaded Weights • Bipolar CRC-8 Sentinels (FP32/FP16/BF16)",
            border_style="cyan",
        )
    )
    out.print("\n[bold]1. Clean BF16 + sqrt(128)-Scaled Multi-Image Beam Batch:[/bold]")
    render_verification_report(outcome.clean_bf16_scaled_report, out)

    out.print("\n[bold]2. Multi-Image Beam Expansion Corruption (transformers#49274 class):[/bold]")
    render_verification_report(outcome.beam_49274_bug_report, out)

    out.print("\n[bold]3. Cached Turn-2 Image Flattened by Stale rope_deltas:[/bold]")
    render_verification_report(outcome.stale_rope_deltas_report, out)

    m = outcome.minimization
    out.print(
        Panel(
            f"Shrunk failing batch: {m.original_samples} samples / {m.original_images} images "
            f"-> {m.minimized_samples} sample / {m.minimized_images} images "
            f"in {m.probes_executed} probes\n"
            f"Preserved causes: {', '.join(c.value for c in m.preserved_causes)}",
            title="4. Zeller ddmin Failure Minimization",
            border_style="magenta",
        )
    )

    out.print("\n[bold]5. Static AST Multimodal Glue Linter:[/bold]")
    render_lint_report(
        LintReport(files_scanned=1, findings=outcome.lint_findings),
        out,
    )
