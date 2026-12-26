"""Example 2: Minimize a real captured failing trace with Zeller ddmin (zero PyTorch required).

Run:
    uv run python examples/02_captured_trace_ddmin.py
"""

from __future__ import annotations

import numpy as np

from pixbind import (
    ImageGridSpec,
    MultimodalManifest,
    SampleManifest,
    build_multimodal_sequence,
    build_sentinel_stream,
    minimize_captured_trace,
    scatter_visual_embeds,
)


def main() -> None:
    manifest = MultimodalManifest(
        samples=[
            SampleManifest(
                sample_id=i,
                images=[
                    ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4),
                    ImageGridSpec(image_id=1, grid_t=1, grid_h=4, grid_w=4),
                ],
            )
            for i in range(4)
        ]
    )
    ids, attn = build_multimodal_sequence(manifest)
    txt = np.zeros((ids.shape[0], ids.shape[1], 64), dtype=np.float32)
    embeds = scatter_visual_embeds(ids, txt, build_sentinel_stream(manifest, 64))

    # Corrupt ONLY sample 2 by swapping its two images
    vis_pos = np.flatnonzero((ids[2] == manifest.image_token_id) & (attn[2] != 0))
    embeds[2, vis_pos[:4]], embeds[2, vis_pos[4:8]] = (
        embeds[2, vis_pos[4:8]].copy(),
        embeds[2, vis_pos[:4]].copy(),
    )

    result = minimize_captured_trace(manifest, ids, inputs_embeds=embeds, attention_mask=attn)
    print(
        f"Shrunk real trace from {result.original_samples} samples -> {result.minimized_samples} "
        f"sample (kept index={result.kept_sample_indices}) in {result.probes_executed} probes!"
    )
    print(f"Preserved causes: {[c.value for c in result.preserved_causes]}")


if __name__ == "__main__":
    main()
