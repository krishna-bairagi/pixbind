"""Example 1: Drop-in 3-line PyTorch VLM forward verification with `probe_vlm_forward`.

Run offline on CPU (zero downloaded weights):
    HF_HUB_OFFLINE=1 uv run python examples/01_drop_in_pytorch_probe.py
"""

from __future__ import annotations

import os

import torch

from pixbind import (
    ImageGridSpec,
    MultimodalManifest,
    SampleManifest,
    build_multimodal_sequence,
)
from pixbind.adapters.llava_1d_adapter import build_tiny_llava
from pixbind.adapters.torch_probe import probe_vlm_forward

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def main() -> None:
    model = build_tiny_llava(hidden_size=128, image_token_id=151)
    manifest = MultimodalManifest(
        samples=[
            SampleManifest(
                sample_id=0,
                images=[
                    ImageGridSpec(image_id=0, grid_t=1, grid_h=2, grid_w=2, spatial_merge_size=1),
                    ImageGridSpec(image_id=1, grid_t=1, grid_h=2, grid_w=2, spatial_merge_size=1),
                ],
            )
        ],
        spatial_merge_size=1,
    )
    input_ids, attention_mask = build_multimodal_sequence(manifest)

    # 3 lines of instrumentation — captures pre-scatter text_embeds + post-scatter inputs_embeds!
    with probe_vlm_forward(model, manifest, hidden_size=128) as probe, torch.no_grad():
        mm_out = probe.sentinel_encoder_outputs()
        model(
            input_ids=torch.from_numpy(input_ids),
            attention_mask=torch.from_numpy(attention_mask),
            mm_encoder_outputs=mm_out,
        )

    report = probe.verify(input_ids, attention_mask=attention_mask, verify_mrope=False)
    print(f"Verdict: {report.verdict.value}")
    print(f"Summary: {report.summary}")


if __name__ == "__main__":
    main()
