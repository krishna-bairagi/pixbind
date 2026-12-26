"""SARIF 2.1.0 serializer for pixbind static lint findings & verification reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

from pixbind.models import EpistemicVerdict, LintReport, PixBindCause, VerificationReport
from pixbind.mrope.lattice import UNKNOWN_MROPE_CAUSES
from pixbind.provenance.verifier import UNKNOWN_PROVENANCE_CAUSES

_ALL_UNKNOWN_CAUSES = UNKNOWN_PROVENANCE_CAUSES | UNKNOWN_MROPE_CAUSES

_RULE_DESCRIPTIONS: dict[str, str] = {
    "PB000": "Python file parse or encoding failure during static multimodal lint.",
    "PB001": "Non-boolean mask passed to masked_scatter or tensor subscript assignment.",
    "PB002": "Direct repeat_interleave on packed multimodal visual tensor scrambles multi-image beams.",
    "PB003": "Cached rope_deltas continuation branch unguarded against new multimodal turn tokens.",
    "PB004": "Raw grid_thw.prod() patch count missing spatial_merge_size division.",
    "PB005": "3D M-RoPE position_ids expanded along dim=0 instead of batch dim=1.",
    "PB006": "attention_mask.cumsum() used for position_ids without inline masked_fill guard.",
}


def _to_sarif_uri(raw_path: str) -> str:
    p = Path(raw_path)
    posix = p.as_posix().lstrip("/") if p.is_absolute() else p.as_posix()
    return quote(posix, safe="/:@-._~")


def lint_report_to_sarif(report: LintReport, version: str = "0.1.0") -> dict[str, Any]:
    """Serialize a LintReport into SARIF 2.1.0 JSON structure."""
    rules_seen: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for f in report.findings:
        if f.rule_id not in rules_seen:
            rules_seen[f.rule_id] = {
                "id": f.rule_id,
                "shortDescription": {
                    "text": _RULE_DESCRIPTIONS.get(f.rule_id, f.rule_id)
                },
                "help": {"text": f.remediation or f.message},
            }
        results.append(
            {
                "ruleId": f.rule_id,
                "level": "error" if f.severity == "error" else "warning",
                "message": {"text": f.message},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": _to_sarif_uri(f.file_path)},
                            "region": {
                                "startLine": f.line,
                                "startColumn": f.col + 1,
                            },
                        }
                    }
                ],
            }
        )

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "pixbind",
                        "version": version,
                        "informationUri": "https://github.com/krishna-bairagi/pixbind",
                        "rules": list(rules_seen.values()),
                    }
                },
                "invocations": [
                    {
                        "executionSuccessful": report.parse_errors == 0,
                        "properties": {
                            "files_scanned": report.files_scanned,
                            "parse_errors": report.parse_errors,
                        },
                    }
                ],
                "results": results,
            }
        ],
    }


def verification_report_to_sarif(
    report: VerificationReport,
    artifact_uri: str = "multimodal_trace.npz",
    version: str = "0.1.0",
) -> dict[str, Any]:
    """Serialize a runtime VerificationReport into SARIF 2.1.0 JSON.

    Always emits non-empty `warning` results for cause-level `UNKNOWN` verdicts so
    code scanning never conflates abstention (`UNKNOWN`) with `SAFE`!
    """
    uri = _to_sarif_uri(artifact_uri)
    results: list[dict[str, Any]] = []
    rules: dict[str, dict[str, Any]] = {}
    emitted_causes: set[PixBindCause] = set()

    if report.provenance is not None:
        for pf in report.provenance.findings:
            rid = pf.cause.value
            emitted_causes.add(pf.cause)
            level = "warning" if pf.cause in _ALL_UNKNOWN_CAUSES else "error"
            rules.setdefault(rid, {"id": rid, "shortDescription": {"text": rid}})
            results.append(
                {
                    "ruleId": rid,
                    "level": level,
                    "message": {"text": pf.detail},
                    "locations": [
                        {
                            "physicalLocation": {
                                "artifactLocation": {"uri": uri},
                            },
                            "logicalLocations": [
                                {
                                    "name": f"batch[{pf.batch_row}].seq[{pf.seq_pos}]",
                                    "kind": "tensor-slot",
                                }
                            ],
                        }
                    ],
                    "properties": {"batch_row": pf.batch_row, "seq_pos": pf.seq_pos},
                }
            )

    if report.mrope is not None:
        for mf in report.mrope.findings:
            rid = mf.cause.value
            emitted_causes.add(mf.cause)
            level = "warning" if mf.cause in _ALL_UNKNOWN_CAUSES else "error"
            rules.setdefault(rid, {"id": rid, "shortDescription": {"text": rid}})
            results.append(
                {
                    "ruleId": rid,
                    "level": level,
                    "message": {"text": mf.detail},
                    "locations": [
                        {
                            "physicalLocation": {
                                "artifactLocation": {"uri": uri},
                            },
                            "logicalLocations": [
                                {
                                    "name": f"batch[{mf.batch_row}].seq[{mf.seq_pos}]",
                                    "kind": "mrope-token",
                                }
                            ],
                        }
                    ],
                    "properties": {"batch_row": mf.batch_row, "seq_pos": mf.seq_pos},
                }
            )

    # Emit cause-level results for any cause not already covered by a slot finding (e.g. K01-K04 UNKNOWN!)
    for cause in report.causes:
        if cause in emitted_causes:
            continue
        rid = cause.value
        level = "warning" if cause in _ALL_UNKNOWN_CAUSES else "error"
        rules.setdefault(rid, {"id": rid, "shortDescription": {"text": rid}})
        results.append(
            {
                "ruleId": rid,
                "level": level,
                "message": {"text": report.summary or f"pixbind verdict {report.verdict.value}: {rid}"},
                "locations": [
                    {
                        "physicalLocation": {"artifactLocation": {"uri": uri}},
                    }
                ],
                "properties": {"verdict": report.verdict.value},
            }
        )

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "pixbind",
                        "version": version,
                        "informationUri": "https://github.com/krishna-bairagi/pixbind",
                        "rules": list(rules.values()),
                    }
                },
                "invocations": [
                    {
                        "executionSuccessful": report.verdict != EpistemicVerdict.UNSAFE,
                        "properties": {
                            "verdict": report.verdict.value,
                            "causes": [c.value for c in report.causes],
                        },
                    }
                ],
                "results": results,
            }
        ],
    }


def dumps_sarif(sarif_doc: dict[str, Any]) -> str:
    return json.dumps(sarif_doc, indent=2, sort_keys=False)
