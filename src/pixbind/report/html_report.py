"""Self-contained XSS-safe HTML report renderer for pixbind verification reports."""

from __future__ import annotations

import html

from pixbind.models import EpistemicVerdict, VerificationReport

HTML_FINDING_CAP: int = 50


def render_html_report(report: VerificationReport) -> str:
    """Render a standalone, HTML-escaped verification report."""
    badge_color = {
        EpistemicVerdict.SAFE: "#16a34a",
        EpistemicVerdict.UNSAFE: "#dc2626",
        EpistemicVerdict.UNKNOWN: "#ca8a04",
    }[report.verdict]

    causes_html = ", ".join(html.escape(c.value) for c in report.causes) or "none"

    prov_rows: list[str] = []
    prov_omitted = 0
    if report.provenance is not None:
        prov_omitted = max(0, len(report.provenance.findings) - HTML_FINDING_CAP)
        for f in report.provenance.findings[:HTML_FINDING_CAP]:
            exp_s = html.escape(str(f.expected.as_tuple())) if f.expected else "-"
            obs_s = html.escape(str(f.observed.as_tuple())) if f.observed else "CORRUPT"
            prov_rows.append(
                f"<tr><td>{f.batch_row}</td><td>{f.seq_pos}</td>"
                f"<td><code>{html.escape(f.cause.value)}</code></td>"
                f"<td><code>{exp_s}</code></td><td><code>{obs_s}</code></td>"
                f"<td>{html.escape(f.detail)}</td></tr>"
            )

    mrope_rows: list[str] = []
    mrope_omitted = 0
    if report.mrope is not None:
        mrope_omitted = max(0, len(report.mrope.findings) - HTML_FINDING_CAP)
        for mf in report.mrope.findings[:HTML_FINDING_CAP]:
            exp_s = html.escape(str(mf.expected_pos)) if mf.expected_pos else "-"
            obs_s = html.escape(str(mf.observed_pos)) if mf.observed_pos else "-"
            mrope_rows.append(
                f"<tr><td>{mf.batch_row}</td><td>{mf.seq_pos}</td>"
                f"<td><code>{html.escape(mf.cause.value)}</code></td>"
                f"<td><code>{exp_s}</code></td><td><code>{obs_s}</code></td>"
                f"<td>{html.escape(mf.detail)}</td></tr>"
            )

    prov_note = f"<p><em>... and {prov_omitted} more finding(s) omitted.</em></p>" if prov_omitted else ""
    mrope_note = f"<p><em>... and {mrope_omitted} more finding(s) omitted.</em></p>" if mrope_omitted else ""

    prov_section = (
        "<h2>Engine 1: Visual-Slot Provenance Findings</h2>"
        "<table><thead><tr><th>Row</th><th>Pos</th><th>Cause</th>"
        "<th>Expected</th><th>Observed</th><th>Detail</th></tr></thead>"
        f"<tbody>{''.join(prov_rows)}</tbody></table>{prov_note}"
        if prov_rows
        else ""
    )
    mrope_section = (
        "<h2>Engine 2: 3D M-RoPE Lattice Findings</h2>"
        "<table><thead><tr><th>Row</th><th>Pos</th><th>Cause</th>"
        "<th>Expected (t,h,w)</th><th>Observed (t,h,w)</th><th>Detail</th></tr></thead>"
        f"<tbody>{''.join(mrope_rows)}</tbody></table>{mrope_note}"
        if mrope_rows
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>pixbind Verification Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 2rem; color: #111827; }}
  .badge {{ display: inline-block; padding: 0.3rem 0.7rem; border-radius: 0.35rem; color: #fff; font-weight: 700; background: {badge_color}; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 1rem; font-size: 0.9rem; }}
  th, td {{ border: 1px solid #e5e7eb; padding: 0.45rem 0.6rem; text-align: left; }}
  th {{ background: #f3f4f6; }}
  code {{ background: #f3f4f6; padding: 0.1rem 0.3rem; border-radius: 0.25rem; }}
</style>
</head>
<body>
  <h1>pixbind Verification Report</h1>
  <p><span class="badge">{html.escape(report.verdict.value)}</span> &nbsp; Causes: <code>{causes_html}</code></p>
  <p>{html.escape(report.summary)}</p>
  {prov_section}
  {mrope_section}
</body>
</html>
"""
