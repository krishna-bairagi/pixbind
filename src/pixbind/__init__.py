"""pixbind: Deterministic VLM visual-feature provenance & 3D M-RoPE lattice verifier."""

from pixbind.bench.suite import run_benchmark
from pixbind.demo import run_demo
from pixbind.lint.vlm_linter import lint_path, lint_source
from pixbind.minimizer.ddmin import (
    generate_standalone_reproducer,
    minimize_captured_trace,
    minimize_failing_manifest,
)
from pixbind.models import (
    BenchCaseResult,
    BenchSummary,
    EpistemicVerdict,
    ImageGridSpec,
    LintFinding,
    LintReport,
    MinimizationResult,
    Modality,
    MRoPEFinding,
    MRoPEResult,
    MultimodalManifest,
    PatchOrigin,
    PixBindCause,
    ProvenanceResult,
    ProvenanceSlotFinding,
    SampleManifest,
    VerificationReport,
)
from pixbind.mrope.lattice import compute_qwen_mrope_reference, verify_mrope_positions
from pixbind.provenance.verifier import (
    build_sentinel_stream,
    expand_manifest_for_beams,
    expand_visual_features_for_beams,
    scatter_visual_embeds,
    verify_visual_provenance,
)
from pixbind.sentinel.codec import (
    MIN_SENTINEL_DIM,
    cast_bfloat16_sim,
    crc8_smbus_batch,
    decode_patch_origin,
    decode_patch_origins_batch,
    encode_patch_origin,
    encode_patch_origins,
)
from pixbind.testing import assert_multimodal_binding
from pixbind.verifier import build_multimodal_sequence, verify_multimodal_binding

__version__ = "0.2.0"

__all__ = [
    "MIN_SENTINEL_DIM",
    "BenchCaseResult",
    "BenchSummary",
    "EpistemicVerdict",
    "ImageGridSpec",
    "LintFinding",
    "LintReport",
    "MRoPEFinding",
    "MRoPEResult",
    "MinimizationResult",
    "Modality",
    "MultimodalManifest",
    "PatchOrigin",
    "PixBindCause",
    "ProvenanceResult",
    "ProvenanceSlotFinding",
    "SampleManifest",
    "VerificationReport",
    "__version__",
    "assert_multimodal_binding",
    "build_multimodal_sequence",
    "build_sentinel_stream",
    "cast_bfloat16_sim",
    "compute_qwen_mrope_reference",
    "crc8_smbus_batch",
    "decode_patch_origin",
    "decode_patch_origins_batch",
    "encode_patch_origin",
    "encode_patch_origins",
    "expand_manifest_for_beams",
    "expand_visual_features_for_beams",
    "generate_standalone_reproducer",
    "lint_path",
    "lint_source",
    "minimize_captured_trace",
    "minimize_failing_manifest",
    "run_benchmark",
    "run_demo",
    "scatter_visual_embeds",
    "verify_mrope_positions",
    "verify_multimodal_binding",
    "verify_visual_provenance",
]
