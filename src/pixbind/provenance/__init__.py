"""Engine 1: Universal visual-feature slot provenance verifier."""

from pixbind.provenance.verifier import (
    build_sentinel_stream,
    expand_manifest_for_beams,
    expand_visual_features_for_beams,
    expected_origins_for_image,
    expected_origins_for_sample,
    scatter_visual_embeds,
    verify_visual_provenance,
)

__all__ = [
    "build_sentinel_stream",
    "expand_manifest_for_beams",
    "expand_visual_features_for_beams",
    "expected_origins_for_image",
    "expected_origins_for_sample",
    "scatter_visual_embeds",
    "verify_visual_provenance",
]
