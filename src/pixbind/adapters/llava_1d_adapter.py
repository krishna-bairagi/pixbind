"""Live offline 1D-RoPE LLaVA CPU adapter (`LlavaForConditionalGeneration`).

Proves Engine 1 (Visual-Slot Provenance) works universally on 1D-RoPE VLMs (independent of
3D M-RoPE), while Engine 2 cleanly abstains with `EpistemicVerdict.UNKNOWN (NON_3D_POSITION_IDS)`
when given 2D `(B, S)` 1D-RoPE `position_ids`!

Exercises REAL `transformers` `LlavaForConditionalGeneration`:
  - `clean_prefill`: multi-image left-padded real LLaVA forward via `probe_vlm_forward` -> SAFE
  - `beam_expand_precomputed`: real `LlavaForConditionalGeneration._expand_inputs_for_generation`
    on `mm_encoder_outputs` (`num_beams=2`) -> SAFE
  - `multi_image_swap_bug`: swapped per-image `mm_encoder_outputs` -> UNSAFE (`MULTI_IMAGE_SWAP`)
  - `unscattered_skip_bug`: omitted visual scatter caught automatically via `probe_vlm_forward`'s
    captured pre-scatter `text_embeds` baseline -> UNSAFE (`VISUAL_SLOT_UNSCATTERED`)
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from pixbind.adapters.torch_probe import probe_vlm_forward
from pixbind.models import (
    ImageGridSpec,
    MultimodalManifest,
    SampleManifest,
    VerificationReport,
)
from pixbind.provenance.verifier import expand_manifest_for_beams
from pixbind.verifier import build_multimodal_sequence

LlavaScenario = Literal[
    "clean_prefill",
    "beam_expand_precomputed",
    "multi_image_swap_bug",
    "unscattered_skip_bug",
]


@dataclass(frozen=True)
class Llava1DAdapterResult:
    """Result of executing a real offline 1D-RoPE LLaVA CPU scenario."""

    scenario: LlavaScenario
    transformers_version: str
    torch_version: str
    report: VerificationReport
    mrope_only_report: VerificationReport | None = None


def build_tiny_llava(
    *,
    hidden_size: int = 128,
    image_token_id: int = 151,
) -> Any:
    """Construct a tiny offline config-only LlavaForConditionalGeneration on CPU."""
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    llava_cfg_cls: Any = transformers.LlavaConfig
    llava_model_cls: Any = transformers.LlavaForConditionalGeneration

    cfg = llava_cfg_cls(
        text_config={
            "model_type": "llama",
            "vocab_size": 256,
            "hidden_size": hidden_size,
            "intermediate_size": hidden_size * 2,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
        },
        vision_config={
            "model_type": "clip_vision_model",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 28,
            "patch_size": 14,
        },
        image_token_index=image_token_id,
        vision_feature_select_strategy="full",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model: Any = llava_model_cls(cfg)
    model.eval()
    return model


def run_llava_1d_scenario(
    scenario: LlavaScenario,
    *,
    hidden_size: int = 128,
    dtype_str: Literal["float32", "bfloat16"] = "float32",
) -> Llava1DAdapterResult:
    """Execute a live real-`transformers` 1D-RoPE LLaVA scenario on CPU using `probe_vlm_forward`."""
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    modeling_outputs = importlib.import_module("transformers.modeling_outputs")

    model = build_tiny_llava(hidden_size=hidden_size, image_token_id=151)
    model_dtype = torch.bfloat16 if dtype_str == "bfloat16" else torch.float32
    if dtype_str == "bfloat16":
        model = model.to(dtype=torch.bfloat16)

    if scenario == "clean_prefill":
        # 1D-RoPE LLaVA uses spatial_merge_size=1 (flat patch grids)
        manifest = MultimodalManifest(
            samples=[
                SampleManifest(
                    sample_id=0,
                    images=[
                        ImageGridSpec(image_id=0, grid_t=1, grid_h=2, grid_w=2, spatial_merge_size=1),
                        ImageGridSpec(image_id=1, grid_t=1, grid_h=2, grid_w=2, spatial_merge_size=1),
                    ],
                ),
                SampleManifest(
                    sample_id=1,
                    images=[
                        ImageGridSpec(image_id=0, grid_t=1, grid_h=2, grid_w=2, spatial_merge_size=1),
                    ],
                ),
            ],
            spatial_merge_size=1,
        )
        ids_np, attn_np = build_multimodal_sequence(manifest)
        # Explicit 1D RoPE position_ids of shape (B, S)
        pos_1d = np.cumsum(attn_np, axis=1) - 1
        pos_1d[attn_np == 0] = 0

        with probe_vlm_forward(model, manifest, hidden_size=hidden_size) as probe, torch.no_grad():
            mm_out = probe.sentinel_encoder_outputs(dtype=model_dtype)
            model(
                input_ids=torch.from_numpy(ids_np),
                attention_mask=torch.from_numpy(attn_np),
                position_ids=torch.from_numpy(pos_1d),
                mm_encoder_outputs=mm_out,
            )

        # Engine 1 alone -> SAFE!
        prov_report = probe.verify(ids_np, attention_mask=attn_np, verify_mrope=False)
        # Engine 1 + Engine 2 with 1D position_ids -> UNKNOWN (NON_3D_POSITION_IDS)!
        combined_report = probe.verify(ids_np, attention_mask=attn_np, verify_mrope=True)
        return Llava1DAdapterResult(
            scenario=scenario,
            transformers_version=str(transformers.__version__),
            torch_version=str(torch.__version__),
            report=prov_report,
            mrope_only_report=combined_report,
        )

    if scenario == "beam_expand_precomputed":
        base_manifest = MultimodalManifest(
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
        num_beams = 2
        ids_np, attn_np = build_multimodal_sequence(base_manifest)
        expanded_manifest = expand_manifest_for_beams(base_manifest, num_beams)

        with probe_vlm_forward(model, base_manifest, hidden_size=hidden_size) as probe, torch.no_grad():
            mm_out = probe.sentinel_encoder_outputs(dtype=model_dtype)
            exp_ids, exp_kwargs = model._expand_inputs_for_generation(
                expand_size=num_beams,
                input_ids=torch.from_numpy(ids_np),
                attention_mask=torch.from_numpy(attn_np),
                mm_encoder_outputs=mm_out,
            )
            model(
                input_ids=exp_ids,
                attention_mask=exp_kwargs["attention_mask"],
                mm_encoder_outputs=exp_kwargs["mm_encoder_outputs"],
            )

        rep = probe.verify(
            exp_ids,
            attention_mask=exp_kwargs["attention_mask"],
            manifest=expanded_manifest,
            verify_mrope=False,
        )
        return Llava1DAdapterResult(
            scenario=scenario,
            transformers_version=str(transformers.__version__),
            torch_version=str(torch.__version__),
            report=rep,
        )

    if scenario == "multi_image_swap_bug":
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
        ids_np, attn_np = build_multimodal_sequence(manifest)

        with probe_vlm_forward(model, manifest, hidden_size=hidden_size) as probe, torch.no_grad():
            per_img = probe.sentinel_image_embeds_list(dtype=model_dtype)
            # Swap image 0 and image 1 before passing into real LLaVA forward
            swapped = [per_img[1], per_img[0]]
            mm_out = {
                "image": modeling_outputs.BaseModelOutputWithPooling(
                    last_hidden_state=torch.cat(swapped, dim=0),
                    pooler_output=tuple(swapped),
                )
            }
            model(
                input_ids=torch.from_numpy(ids_np),
                attention_mask=torch.from_numpy(attn_np),
                mm_encoder_outputs=mm_out,
            )

        rep = probe.verify(ids_np, attention_mask=attn_np, verify_mrope=False)
        return Llava1DAdapterResult(
            scenario=scenario,
            transformers_version=str(transformers.__version__),
            torch_version=str(torch.__version__),
            report=rep,
        )

    if scenario == "unscattered_skip_bug":
        manifest = MultimodalManifest(
            samples=[
                SampleManifest(
                    sample_id=0,
                    images=[
                        ImageGridSpec(image_id=0, grid_t=1, grid_h=2, grid_w=2, spatial_merge_size=1),
                    ],
                )
            ],
            spatial_merge_size=1,
        )
        ids_np, attn_np = build_multimodal_sequence(manifest)

        # Forward WITHOUT passing pixel_values or mm_encoder_outputs -> visual placeholder tokens
        # stay untouched as raw text embeddings! probe_vlm_forward captures pre-scatter text_embeds
        # automatically so pixbind proves UNSAFE (VISUAL_SLOT_UNSCATTERED)!
        with probe_vlm_forward(model, manifest, hidden_size=hidden_size) as probe, torch.no_grad():
            model(
                input_ids=torch.from_numpy(ids_np),
                attention_mask=torch.from_numpy(attn_np),
            )

        rep = probe.verify(ids_np, attention_mask=attn_np, verify_mrope=False)
        return Llava1DAdapterResult(
            scenario=scenario,
            transformers_version=str(transformers.__version__),
            torch_version=str(torch.__version__),
            report=rep,
        )

    raise ValueError(f"Unknown LLaVA scenario: {scenario}")  # pragma: no cover
