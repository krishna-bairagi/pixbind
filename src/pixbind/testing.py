"""Drop-in pytest / CI assertion helpers for verifying VLM multimodal binding."""

from __future__ import annotations

from typing import Any

from numpy.typing import NDArray

from pixbind.models import EpistemicVerdict, MultimodalManifest, VerificationReport
from pixbind.sentinel.codec import DEFAULT_MAGNITUDE_RTOL
from pixbind.verifier import verify_multimodal_binding


def assert_multimodal_binding(
    manifest: MultimodalManifest,
    input_ids: NDArray[Any],
    *,
    inputs_embeds: NDArray[Any] | None = None,
    text_embeds: NDArray[Any] | None = None,
    position_ids: NDArray[Any] | None = None,
    attention_mask: NDArray[Any] | None = None,
    continuation_offset: int | None = None,
    full_input_ids: NDArray[Any] | None = None,
    full_attention_mask: NDArray[Any] | None = None,
    full_manifest: MultimodalManifest | None = None,
    allow_unknown: bool = False,
    magnitude_rtol: float = DEFAULT_MAGNITUDE_RTOL,
) -> VerificationReport:
    """Assert that a multimodal forward capture satisfies `pixbind` binding invariants.

    Raises AssertionError with a concise slot-level diagnostic table on UNSAFE (or UNKNOWN
    unless `allow_unknown=True`).
    """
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
        magnitude_rtol=magnitude_rtol,
    )
    if report.verdict == EpistemicVerdict.SAFE:
        return report
    if report.verdict == EpistemicVerdict.UNKNOWN and allow_unknown:
        return report

    lines = [
        f"pixbind multimodal binding assertion failed: verdict={report.verdict.value}",
        f"causes={[c.value for c in report.causes]}",
        f"summary={report.summary}",
    ]
    if report.provenance is not None and report.provenance.findings:
        lines.append("First provenance findings:")
        for pf in report.provenance.findings[:5]:
            lines.append(f"  - row={pf.batch_row} pos={pf.seq_pos} {pf.cause.value}: {pf.detail}")
    if report.mrope is not None and report.mrope.findings:
        lines.append("First M-RoPE findings:")
        for mf in report.mrope.findings[:5]:
            lines.append(f"  - row={mf.batch_row} pos={mf.seq_pos} {mf.cause.value}: {mf.detail}")
    raise AssertionError("\n".join(lines))
