"""Strict Pydantic data models for pixbind multimodal provenance & M-RoPE verification."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EpistemicVerdict(StrEnum):
    """Three-valued epistemic verdict — never conflate unmodeled transforms with bugs."""

    SAFE = "SAFE"
    UNSAFE = "UNSAFE"
    UNKNOWN = "UNKNOWN"


class PixBindCause(StrEnum):
    """Canonical failure & epistemic-unknown cause taxonomy."""

    # Engine 1: Visual-slot provenance failures (UNSAFE)
    BEAM_IMAGE_GROUP_CORRUPTED = "BEAM_IMAGE_GROUP_CORRUPTED"
    MULTI_IMAGE_SWAP = "MULTI_IMAGE_SWAP"
    CROSS_SAMPLE_BLEED = "CROSS_SAMPLE_BLEED"
    SLOT_ROW_CLONED = "SLOT_ROW_CLONED"
    SPATIAL_GRID_TRANSPOSED = "SPATIAL_GRID_TRANSPOSED"
    PATCH_ORDER_MISMATCH = "PATCH_ORDER_MISMATCH"
    VISUAL_COUNT_MISMATCH = "VISUAL_COUNT_MISMATCH"
    VISUAL_MODALITY_MISMATCH = "VISUAL_MODALITY_MISMATCH"
    VISUAL_BLOCK_SPLIT = "VISUAL_BLOCK_SPLIT"
    VISUAL_SLOT_UNSCATTERED = "VISUAL_SLOT_UNSCATTERED"
    VISUAL_TEXT_BLEED = "VISUAL_TEXT_BLEED"

    # Engine 2: 3D M-RoPE lattice failures (UNSAFE)
    MROPE_GRID_MISMATCH = "MROPE_GRID_MISMATCH"
    MROPE_TEXT_STEP_MISMATCH = "MROPE_TEXT_STEP_MISMATCH"
    MROPE_PADDING_SHIFT_MISMATCH = "MROPE_PADDING_SHIFT_MISMATCH"
    MROPE_STALE_ROPE_DELTAS = "MROPE_STALE_ROPE_DELTAS"
    MROPE_AXIS_DEGENERATE = "MROPE_AXIS_DEGENERATE"

    # Honest epistemic unknowns (UNKNOWN)
    INSUFFICIENT_SENTINEL_DIM = "INSUFFICIENT_SENTINEL_DIM"
    UNMODELED_EMBEDDING_MIXING = "UNMODELED_EMBEDDING_MIXING"
    NON_3D_POSITION_IDS = "NON_3D_POSITION_IDS"
    UNSUPPORTED_VIDEO_TEMPORAL_SCALE = "UNSUPPORTED_VIDEO_TEMPORAL_SCALE"
    MANIFEST_RANGE_EXCEEDED = "MANIFEST_RANGE_EXCEEDED"
    MANIFEST_INVALID = "MANIFEST_INVALID"
    EMPTY_ACTIVE_SEQUENCE = "EMPTY_ACTIVE_SEQUENCE"


class Modality(StrEnum):
    """Multimodal input modality."""

    IMAGE = "image"
    VIDEO = "video"


class PatchOrigin(BaseModel):
    """Exact origin coordinates of a single merged visual patch token."""

    model_config = ConfigDict(frozen=True)

    sample_id: int = Field(ge=0, le=255)
    image_id: int = Field(ge=0, le=255)
    t: int = Field(ge=0, le=255)
    h: int = Field(ge=0, le=255)
    w: int = Field(ge=0, le=255)

    def as_tuple(self) -> tuple[int, int, int, int, int]:
        return (self.sample_id, self.image_id, self.t, self.h, self.w)


class ImageGridSpec(BaseModel):
    """Specification of a single image or video grid in a multimodal sample."""

    model_config = ConfigDict(frozen=True)

    image_id: int = Field(ge=0, le=255)
    grid_t: int = Field(ge=1, le=4096)
    grid_h: int = Field(ge=1, le=4096)
    grid_w: int = Field(ge=1, le=4096)
    spatial_merge_size: int = Field(default=2, ge=1, le=64)
    modality: Modality = Modality.IMAGE
    second_per_grid_t: float | None = None
    tokens_per_second: float | None = None

    @model_validator(mode="after")
    def _validate_temporal_params(self) -> ImageGridSpec:
        if self.second_per_grid_t is not None and (
            not math.isfinite(self.second_per_grid_t) or self.second_per_grid_t <= 0.0
        ):
            raise ValueError(
                f"second_per_grid_t must be finite and positive, got {self.second_per_grid_t}"
            )
        if self.tokens_per_second is not None and (
            not math.isfinite(self.tokens_per_second) or self.tokens_per_second <= 0.0
        ):
            raise ValueError(
                f"tokens_per_second must be finite and positive, got {self.tokens_per_second}"
            )
        return self

    @property
    def merged_t(self) -> int:
        return self.grid_t

    @property
    def merged_h(self) -> int:
        if self.grid_h % self.spatial_merge_size != 0:
            raise ValueError(
                f"grid_h={self.grid_h} is not divisible by spatial_merge_size={self.spatial_merge_size}"
            )
        return self.grid_h // self.spatial_merge_size

    @property
    def merged_w(self) -> int:
        if self.grid_w % self.spatial_merge_size != 0:
            raise ValueError(
                f"grid_w={self.grid_w} is not divisible by spatial_merge_size={self.spatial_merge_size}"
            )
        return self.grid_w // self.spatial_merge_size

    @property
    def merged_token_count(self) -> int:
        return self.merged_t * self.merged_h * self.merged_w


class SampleManifest(BaseModel):
    """Per-sample multimodal specification (before or after validated beam expansion)."""

    model_config = ConfigDict(frozen=True)

    sample_id: int = Field(ge=0, le=255)
    images: list[ImageGridSpec] = Field(default_factory=list)
    beam_group_id: int | None = None
    beam_index: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_unique_image_ids(self) -> SampleManifest:
        seen: set[int] = set()
        for img in self.images:
            if img.image_id in seen:
                raise ValueError(
                    f"Duplicate image_id={img.image_id} within sample_id={self.sample_id}; "
                    "distinct images in the same sample must have unique image_id values "
                    "so swaps remain observable."
                )
            seen.add(img.image_id)
        return self

    @property
    def total_visual_tokens(self) -> int:
        return sum(img.merged_token_count for img in self.images)


class MultimodalManifest(BaseModel):
    """Complete batch manifest describing expected visual tokens and geometry."""

    model_config = ConfigDict(frozen=True)

    samples: list[SampleManifest]
    image_token_id: int = 151
    video_token_id: int = 152
    pad_token_id: int = 0
    num_beams: int = Field(default=1, ge=1)
    spatial_merge_size: int = Field(default=2, ge=1)

    @model_validator(mode="after")
    def _validate_manifest_invariants(self) -> MultimodalManifest:
        # 1. Reserved special token IDs must be mutually distinct
        if len({self.image_token_id, self.video_token_id, self.pad_token_id}) != 3:
            raise ValueError(
                f"Reserved token IDs must be distinct: image={self.image_token_id}, "
                f"video={self.video_token_id}, pad={self.pad_token_id}"
            )

        # 2. Unique sample_id across independent logical samples; duplicate sample_id is
        # ONLY permitted for validated beam replicas sharing a non-None beam_group_id,
        # identical image specs, and distinct beam_index values.
        by_sample_id: dict[int, list[SampleManifest]] = {}
        by_beam_group: dict[int, list[SampleManifest]] = {}
        for s in self.samples:
            by_sample_id.setdefault(s.sample_id, []).append(s)
            if s.beam_group_id is not None:
                by_beam_group.setdefault(s.beam_group_id, []).append(s)

        for sid, rows in by_sample_id.items():
            if len(rows) == 1:
                continue
            group_ids = {r.beam_group_id for r in rows}
            if None in group_ids or len(group_ids) != 1:
                raise ValueError(
                    f"Duplicate sample_id={sid} across unrelated samples; cross-sample swaps "
                    "would be unobservable. Duplicate sample_id is only valid for beam replicas "
                    "sharing a non-None beam_group_id."
                )
            beam_indices = [r.beam_index for r in rows]
            if len(set(beam_indices)) != len(beam_indices):
                raise ValueError(
                    f"Duplicate beam_index values in beam group for sample_id={sid}: {beam_indices}"
                )
            ref_images = rows[0].images
            if any(r.images != ref_images for r in rows[1:]):
                raise ValueError(
                    f"Beam replicas for sample_id={sid} must share identical image specifications."
                )

        for gid, rows in by_beam_group.items():
            sids = {r.sample_id for r in rows}
            if len(sids) != 1:
                raise ValueError(
                    f"beam_group_id={gid} mixes distinct sample_ids={sorted(sids)}."
                )

        return self

    @property
    def batch_size(self) -> int:
        return len(self.samples)

    @property
    def total_visual_tokens(self) -> int:
        return sum(s.total_visual_tokens for s in self.samples)


class ProvenanceSlotFinding(BaseModel):
    """Exact per-slot visual-feature provenance mismatch or epistemic unknown."""

    model_config = ConfigDict(frozen=True)

    batch_row: int = Field(ge=0)
    seq_pos: int = Field(ge=0)
    cause: PixBindCause
    expected: PatchOrigin | None = None
    observed: PatchOrigin | None = None
    detail: str


class ProvenanceResult(BaseModel):
    """Engine 1 result: universal visual-feature slot provenance audit."""

    model_config = ConfigDict(frozen=True)

    verdict: EpistemicVerdict
    causes: list[PixBindCause] = Field(default_factory=list)
    total_visual_slots_checked: int = 0
    total_text_slots_checked: int = 0
    mismatched_slots: int = 0
    corrupted_sentinel_slots: int = 0
    findings: list[ProvenanceSlotFinding] = Field(default_factory=list)
    summary: str = ""


class MRoPEFinding(BaseModel):
    """Exact per-token or pairwise 3D M-RoPE axiom violation."""

    model_config = ConfigDict(frozen=True)

    batch_row: int = Field(ge=0)
    seq_pos: int = Field(ge=0)
    cause: PixBindCause
    expected_pos: tuple[int, int, int] | None = None
    observed_pos: tuple[int, int, int] | None = None
    detail: str


class MRoPEResult(BaseModel):
    """Engine 2 result: exact int64 4-axiom 3D M-RoPE lattice verification."""

    model_config = ConfigDict(frozen=True)

    verdict: EpistemicVerdict
    causes: list[PixBindCause] = Field(default_factory=list)
    total_active_tokens_checked: int = 0
    total_visual_blocks_checked: int = 0
    violated_tokens: int = 0
    findings: list[MRoPEFinding] = Field(default_factory=list)
    summary: str = ""


class VerificationReport(BaseModel):
    """Combined Engine 1 (Provenance) + Engine 2 (M-RoPE) verification report."""

    model_config = ConfigDict(frozen=True)

    verdict: EpistemicVerdict
    causes: list[PixBindCause] = Field(default_factory=list)
    provenance: ProvenanceResult | None = None
    mrope: MRoPEResult | None = None
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)
    summary: str = ""


class LintFinding(BaseModel):
    """Static AST finding for multimodal glue anti-patterns."""

    model_config = ConfigDict(frozen=True)

    rule_id: str
    severity: Literal["error", "warning"]
    file_path: str
    line: int = Field(ge=1)
    col: int = Field(ge=0)
    message: str
    snippet: str = ""
    remediation: str = ""


class LintReport(BaseModel):
    """Aggregated static AST lint report."""

    model_config = ConfigDict(frozen=True)

    files_scanned: int = 0
    parse_errors: int = 0
    findings: list[LintFinding] = Field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "warning")


class MinimizationResult(BaseModel):
    """Output of failure-signature-preserving Zeller ddmin minimization."""

    model_config = ConfigDict(frozen=True)

    original_samples: int
    original_images: int
    minimized_samples: int
    minimized_images: int
    target_causes: list[PixBindCause]
    preserved_causes: list[PixBindCause]
    probes_executed: int
    kept_sample_indices: list[int]
    reproducer_code: str


class BenchCaseResult(BaseModel):
    """Single case outcome in PixBindBench."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    category: str
    expected_verdict: EpistemicVerdict
    observed_verdict: EpistemicVerdict
    expected_causes: list[PixBindCause] = Field(default_factory=list)
    observed_causes: list[PixBindCause] = Field(default_factory=list)
    passed: bool
    elapsed_ms: float
    description: str


class BenchSummary(BaseModel):
    """Aggregate summary of PixBindBench."""

    model_config = ConfigDict(frozen=True)

    total_cases: int
    passed_cases: int
    failed_cases: int
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    unknown_expected: int
    unknown_matched: int
    unknown_false_unsafe: int = 0
    unknown_false_safe: int = 0
    total_elapsed_ms: float
    results: list[BenchCaseResult]
