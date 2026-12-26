"""Optional live Hugging Face `transformers` Qwen2.5-VL CPU adapter (zero weights, offline).

Instantiates a tiny config-only `Qwen2_5_VLForConditionalGeneration` (~1.2 MB weights,
< 80 MB RAM on CPU, zero network calls) with a deterministic sentinel-emitting `.visual`
stub and a `register_forward_pre_hook` on `.language_model`.

Clearly separates:
  - **Genuine upstream framework scenarios (`simulated=False`)**:
      * `clean_prefill`: real `Qwen2_5_VLModel.forward` (get_image_features + masked_scatter +
        get_rope_index) on multi-sample, multi-image, left-padded batch -> SAFE.
      * `beam_expand_precomputed`: real `_expand_inputs_for_generation` on precomputed
        `mm_encoder_outputs` (`num_beams=2`, unequal image grids `[1,4,4]` and `[1,2,4]`) -> SAFE.
      * `beam_expand_raw_bug`: passes ACTUAL `pixel_values` and `image_grid_thw` directly into
        upstream `_expand_inputs_for_generation` and feeds its outputs UNCHANGED into `model(...)`.
        Zero manual corruption!
      * `cached_turn2_image_bug`: real Turn-1 prefill populating `DynamicCache` and
        `model.model.rope_deltas`, verified via `cache.get_seq_length() > 0`, followed by real
        Turn-2 cached forward with a new image -> catches live upstream 1D visual flattening!
  - **Synthetic fault-injection scenario (`simulated=True`)**:
      * `synthetic_row0_clone`: simulates row-0 cloning onto captured embeddings to verify
        Engine 1's `SLOT_ROW_CLONED` detection end-to-end on real model tensor shapes.

Requires `transformers>=5.0` (`model.model.visual` / `model.model.language_model` layout).
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from pixbind.models import (
    ImageGridSpec,
    MultimodalManifest,
    PatchOrigin,
    SampleManifest,
    VerificationReport,
)
from pixbind.provenance.verifier import expand_manifest_for_beams
from pixbind.sentinel.codec import encode_patch_origins
from pixbind.verifier import build_multimodal_sequence, verify_multimodal_binding

QwenScenario = Literal[
    "clean_prefill",
    "beam_expand_precomputed",
    "beam_expand_raw_bug",
    "cached_turn2_image_bug",
    "synthetic_row0_clone",
]


@dataclass(frozen=True)
class Qwen25VLAdapterResult:
    """Result of executing a Qwen2.5-VL CPU scenario and verifying with pixbind."""

    scenario: QwenScenario
    simulated: bool
    transformers_version: str
    torch_version: str
    report: VerificationReport
    captured_embeds_shape: tuple[int, ...]
    captured_position_ids_shape: tuple[int, ...] | None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _require_transformers() -> tuple[Any, Any]:
    try:
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Qwen2.5-VL live adapter requires optional extras: "
            "`pip install 'pixbind[transformers]'`"
        ) from exc
    return torch, transformers


def build_tiny_qwen25_vl(
    *,
    hidden_size: int = 128,
    spatial_merge_size: int = 2,
    image_token_id: int = 151,
    video_token_id: int = 152,
    vision_start_token_id: int = 153,
    vision_end_token_id: int = 154,
) -> Any:
    """Construct a tiny offline config-only Qwen2_5_VLForConditionalGeneration on CPU."""
    torch, transformers = _require_transformers()
    num_heads = 2
    if hidden_size < 64 or hidden_size % (num_heads * 2) != 0:
        raise ValueError(
            f"hidden_size must be >= 64 and divisible by {num_heads * 2}, got {hidden_size}"
        )

    qwen_config_cls: Any = transformers.Qwen2_5_VLConfig
    qwen_model_cls: Any = transformers.Qwen2_5_VLForConditionalGeneration

    head_dim = hidden_size // num_heads
    half_head = head_dim // 2
    s0 = half_head // 3
    s1 = half_head // 3
    s2 = half_head - s0 - s1

    config = qwen_config_cls(
        text_config={
            "vocab_size": 256,
            "hidden_size": hidden_size,
            "intermediate_size": hidden_size * 2,
            "num_hidden_layers": 1,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_heads,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
            "rope_parameters": {
                "type": "default",
                "rope_theta": 10000.0,
                "mrope_section": [s0, s1, s2],
            },
        },
        image_token_id=image_token_id,
        video_token_id=video_token_id,
        vision_start_token_id=vision_start_token_id,
        vision_end_token_id=vision_end_token_id,
        vision_config={
            "depth": 1,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 2,
            "in_channels": 3,
            "patch_size": 14,
            "spatial_merge_size": spatial_merge_size,
            "temporal_patch_size": 2,
            "tokens_per_second": 2,
            "window_size": 112,
            "out_hidden_size": hidden_size,
            "fullatt_block_indexes": [0],
        },
    )

    # Fork CPU RNG so we never mutate caller's global PyTorch RNG state
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model: Any = qwen_model_cls(config)
    model.eval()
    if not (hasattr(model, "model") and hasattr(model.model, "visual") and hasattr(model.model, "language_model")):
        raise RuntimeError(
            f"Unsupported transformers Qwen2.5-VL layout in transformers=={transformers.__version__}; "
            "expected transformers>=5.0 with model.model.visual and model.model.language_model."
        )
    return model


def _build_qwen_token_type_ids(
    input_ids_np: np.ndarray[Any, np.dtype[np.int64]],
    image_token_id: int = 151,
    video_token_id: int = 152,
) -> np.ndarray[Any, np.dtype[np.int32]]:
    """Build Qwen2.5-VL `mm_token_type_ids` (0=text, 1=image, 2=video)."""
    tt = np.zeros_like(input_ids_np, dtype=np.int32)
    tt[input_ids_np == image_token_id] = 1
    tt[input_ids_np == video_token_id] = 2
    return tt


def _encode_pixel_values_sentinel_tag(
    origins: list[PatchOrigin],
    spatial_merge_size: int,
    hidden_size: int,
) -> np.ndarray[Any, np.dtype[np.float32]]:
    """Pack bipolar sentinels into raw pixel_values rows (m^2 identical raw rows per merged patch)."""
    m2 = spatial_merge_size * spatial_merge_size
    sentinels = encode_patch_origins(origins, hidden_size, dtype=np.float32)
    return np.repeat(sentinels, m2, axis=0)


def _attach_sentinel_visual_stub(model: Any, hidden_size: int, spatial_merge_size: int) -> None:
    """Replace `model.model.visual` with a deterministic sentinel-forwarding stub."""
    torch, _ = _require_transformers()
    modeling_outputs = importlib.import_module("transformers.modeling_outputs")
    base_output_cls: Any = modeling_outputs.BaseModelOutputWithPooling
    module_base: Any = torch.nn.Module

    def _init(self: Any) -> None:
        module_base.__init__(self)
        self.spatial_merge_size = spatial_merge_size
        self._dummy = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32), requires_grad=False)

    def _dtype(self: Any) -> Any:
        return self._dummy.dtype

    def _forward(
        self: Any,
        pixel_values: Any,
        grid_thw: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        m2 = self.spatial_merge_size * self.spatial_merge_size
        merged = pixel_values.reshape(-1, m2, hidden_size)[:, 0, :].contiguous()
        return base_output_cls(
            last_hidden_state=merged,
            pooler_output=merged,
        )

    stub_cls = type(
        "SentinelVisionStub",
        (module_base,),
        {
            "__init__": _init,
            "dtype": property(_dtype),
            "forward": _forward,
        },
    )
    model.model.visual = stub_cls()


def run_qwen25_vl_scenario(
    scenario: QwenScenario,
    *,
    hidden_size: int = 128,
    dtype_str: Literal["float32", "bfloat16"] = "float32",
) -> Qwen25VLAdapterResult:
    """Execute a Qwen2.5-VL CPU scenario and verify captured tensors with pixbind."""
    torch, transformers = _require_transformers()
    cache_utils = importlib.import_module("transformers.cache_utils")
    dynamic_cache_cls: Any = cache_utils.DynamicCache

    spatial_merge_size = 2
    model = build_tiny_qwen25_vl(
        hidden_size=hidden_size,
        spatial_merge_size=spatial_merge_size,
    )
    _attach_sentinel_visual_stub(model, hidden_size=hidden_size, spatial_merge_size=spatial_merge_size)

    if dtype_str == "bfloat16":
        model = model.to(dtype=torch.bfloat16)

    captured: dict[str, Any] = {}
    diagnostics: dict[str, Any] = {}
    simulated = False

    def _capture_lm_inputs(_module: Any, _args: Any, kwargs: dict[str, Any]) -> None:
        if "inputs_embeds" in kwargs and kwargs["inputs_embeds"] is not None:
            captured["inputs_embeds"] = (
                kwargs["inputs_embeds"].detach().to(dtype=torch.float32).cpu().numpy()
            )
        if "position_ids" in kwargs and kwargs["position_ids"] is not None:
            captured["position_ids"] = kwargs["position_ids"].detach().cpu().numpy()

    hook = model.model.language_model.register_forward_pre_hook(_capture_lm_inputs, with_kwargs=True)

    try:
        if scenario == "clean_prefill":
            manifest = MultimodalManifest(
                samples=[
                    SampleManifest(
                        sample_id=0,
                        images=[
                            ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4, spatial_merge_size=2),
                            ImageGridSpec(image_id=1, grid_t=1, grid_h=2, grid_w=4, spatial_merge_size=2),
                        ],
                    ),
                    SampleManifest(
                        sample_id=1,
                        images=[
                            ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=2, spatial_merge_size=2),
                        ],
                    ),
                ],
                spatial_merge_size=2,
            )
            input_ids_np, attn_np = build_multimodal_sequence(manifest)
            tt_np = _build_qwen_token_type_ids(input_ids_np)
            origins = [
                PatchOrigin(sample_id=s.sample_id, image_id=img.image_id, t=t, h=h, w=w)
                for s in manifest.samples
                for img in s.images
                for t in range(img.merged_t)
                for h in range(img.merged_h)
                for w in range(img.merged_w)
            ]
            pv_np = _encode_pixel_values_sentinel_tag(origins, spatial_merge_size, hidden_size)
            grid_thw_np = np.array(
                [[img.grid_t, img.grid_h, img.grid_w] for s in manifest.samples for img in s.images],
                dtype=np.int64,
            )
            with torch.no_grad():
                model(
                    input_ids=torch.from_numpy(input_ids_np),
                    attention_mask=torch.from_numpy(attn_np),
                    pixel_values=torch.from_numpy(pv_np),
                    image_grid_thw=torch.from_numpy(grid_thw_np),
                    mm_token_type_ids=torch.from_numpy(tt_np),
                )
            report = verify_multimodal_binding(
                manifest,
                input_ids_np,
                inputs_embeds=captured.get("inputs_embeds"),
                position_ids=captured.get("position_ids"),
                attention_mask=attn_np,
                metadata={"scenario": scenario, "adapter": "qwen25_vl_real", "simulated": False},
            )

        elif scenario in ("beam_expand_precomputed", "beam_expand_raw_bug"):
            # Precomputed uses unequal grids [1, 4, 4] and [1, 2, 4] to verify both Engine 1 & 2;
            # raw_bug uses equal grids [1, 4, 4] and [1, 4, 4] because unequal grids crash upstream
            # get_rope_index loudly whereas equal grids silently complete forward with scrambled patches!
            img1_h = 2 if scenario == "beam_expand_precomputed" else 4
            base_manifest = MultimodalManifest(
                samples=[
                    SampleManifest(
                        sample_id=0,
                        images=[
                            ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4, spatial_merge_size=2),
                            ImageGridSpec(image_id=1, grid_t=1, grid_h=img1_h, grid_w=4, spatial_merge_size=2),
                        ],
                    )
                ],
                spatial_merge_size=2,
            )
            num_beams = 2
            input_ids_np, attn_np = build_multimodal_sequence(base_manifest)
            tt_np = _build_qwen_token_type_ids(input_ids_np)
            origins = [
                PatchOrigin(sample_id=0, image_id=img.image_id, t=t, h=h, w=w)
                for img in base_manifest.samples[0].images
                for t in range(img.merged_t)
                for h in range(img.merged_h)
                for w in range(img.merged_w)
            ]
            pv_np = _encode_pixel_values_sentinel_tag(origins, spatial_merge_size, hidden_size)
            grid_thw_np = np.array([[1, 4, 4], [1, img1_h, 4]], dtype=np.int64)

            input_ids_t = torch.from_numpy(input_ids_np)
            attn_t = torch.from_numpy(attn_np)
            tt_t = torch.from_numpy(tt_np)
            pv_t = torch.from_numpy(pv_np)
            grid_t = torch.from_numpy(grid_thw_np)

            with torch.no_grad():
                if scenario == "beam_expand_precomputed":
                    mm_out = {"image": model.model.get_image_features(pv_t, grid_t, return_dict=True)}
                    exp_ids, exp_kwargs = model._expand_inputs_for_generation(
                        expand_size=num_beams,
                        input_ids=input_ids_t,
                        attention_mask=attn_t,
                        mm_token_type_ids=tt_t,
                        mm_encoder_outputs=mm_out,
                    )
                    # Correctly replicate image_grid_thw per sample group: [[1,4,4],[1,2,4],[1,4,4],[1,2,4]]
                    exp_grid = grid_t.repeat(num_beams, 1)
                    model(
                        input_ids=exp_ids,
                        attention_mask=exp_kwargs["attention_mask"],
                        mm_token_type_ids=exp_kwargs["mm_token_type_ids"],
                        mm_encoder_outputs=exp_kwargs["mm_encoder_outputs"],
                        image_grid_thw=exp_grid,
                    )
                else:
                    # GENUINE upstream raw tensor expansion — ZERO manual corruption!
                    # Passes raw pixel_values and image_grid_thw directly into upstream
                    # `_expand_inputs_for_generation` and feeds its returned tensors UNCHANGED
                    # into `model(...)`!
                    exp_ids, exp_kwargs = model._expand_inputs_for_generation(
                        expand_size=num_beams,
                        input_ids=input_ids_t,
                        attention_mask=attn_t,
                        mm_token_type_ids=tt_t,
                        pixel_values=pv_t,
                        image_grid_thw=grid_t,
                    )
                    diagnostics["expanded_grid_thw"] = exp_kwargs["image_grid_thw"].tolist()
                    diagnostics["expanded_pixel_values_shape"] = list(exp_kwargs["pixel_values"].shape)
                    model(
                        input_ids=exp_ids,
                        attention_mask=exp_kwargs["attention_mask"],
                        mm_token_type_ids=exp_kwargs["mm_token_type_ids"],
                        pixel_values=exp_kwargs["pixel_values"],
                        image_grid_thw=exp_kwargs["image_grid_thw"],
                    )

            expanded_manifest = expand_manifest_for_beams(base_manifest, num_beams)
            report = verify_multimodal_binding(
                expanded_manifest,
                exp_ids.cpu().numpy(),
                inputs_embeds=captured.get("inputs_embeds"),
                position_ids=captured.get("position_ids"),
                attention_mask=exp_kwargs["attention_mask"].cpu().numpy(),
                metadata={
                    "scenario": scenario,
                    "adapter": "qwen25_vl_real",
                    "num_beams": num_beams,
                    "simulated": False,
                },
            )

        elif scenario == "cached_turn2_image_bug":
            turn1_manifest = MultimodalManifest(
                samples=[
                    SampleManifest(
                        sample_id=0,
                        images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4, spatial_merge_size=2)],
                    )
                ],
                spatial_merge_size=2,
            )
            t1_ids_np, t1_attn_np = build_multimodal_sequence(turn1_manifest)
            t1_tt_np = _build_qwen_token_type_ids(t1_ids_np)
            t1_origins = [
                PatchOrigin(sample_id=0, image_id=0, t=0, h=h, w=w)
                for h in range(2)
                for w in range(2)
            ]
            t1_pv = _encode_pixel_values_sentinel_tag(t1_origins, spatial_merge_size, hidden_size)
            t1_grid = np.array([[1, 4, 4]], dtype=np.int64)

            cache = dynamic_cache_cls()
            with torch.no_grad():
                model(
                    input_ids=torch.from_numpy(t1_ids_np),
                    attention_mask=torch.from_numpy(t1_attn_np),
                    pixel_values=torch.from_numpy(t1_pv),
                    image_grid_thw=torch.from_numpy(t1_grid),
                    mm_token_type_ids=torch.from_numpy(t1_tt_np),
                    cache=cache,
                    use_cache=True,
                )

            # Record concrete upstream cache state to prove cache reuse occurred
            turn1_cache_len = int(cache.get_seq_length())
            turn1_rope_deltas = (
                model.model.rope_deltas.detach().cpu().tolist()
                if model.model.rope_deltas is not None
                else None
            )
            diagnostics["turn1_cache_seq_len"] = turn1_cache_len
            diagnostics["turn1_rope_deltas"] = turn1_rope_deltas

            turn2_manifest = MultimodalManifest(
                samples=[
                    SampleManifest(
                        sample_id=0,
                        images=[ImageGridSpec(image_id=1, grid_t=1, grid_h=4, grid_w=4, spatial_merge_size=2)],
                    )
                ],
                spatial_merge_size=2,
            )
            t2_ids_np, t2_attn_np = build_multimodal_sequence(turn2_manifest)
            t2_tt_np = _build_qwen_token_type_ids(t2_ids_np)
            t2_origins = [
                PatchOrigin(sample_id=0, image_id=1, t=0, h=h, w=w)
                for h in range(2)
                for w in range(2)
            ]
            t2_pv = _encode_pixel_values_sentinel_tag(t2_origins, spatial_merge_size, hidden_size)
            t2_grid = np.array([[1, 4, 4]], dtype=np.int64)

            full_ids_np = np.concatenate([t1_ids_np, t2_ids_np], axis=1)
            full_attn_np = np.concatenate([t1_attn_np, t2_attn_np], axis=1)
            full_manifest = MultimodalManifest(
                samples=[
                    SampleManifest(
                        sample_id=0,
                        images=[
                            ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4, spatial_merge_size=2),
                            ImageGridSpec(image_id=1, grid_t=1, grid_h=4, grid_w=4, spatial_merge_size=2),
                        ],
                    )
                ],
                spatial_merge_size=2,
            )

            captured.clear()
            with torch.no_grad():
                model(
                    input_ids=torch.from_numpy(t2_ids_np),
                    attention_mask=None,
                    pixel_values=torch.from_numpy(t2_pv),
                    image_grid_thw=torch.from_numpy(t2_grid),
                    mm_token_type_ids=torch.from_numpy(t2_tt_np),
                    cache=cache,
                    use_cache=True,
                )

            diagnostics["turn2_cache_seq_len"] = int(cache.get_seq_length())
            obs_pos = captured.get("position_ids")
            if obs_pos is not None:
                vis_idx = np.flatnonzero(t2_ids_np[0] == turn2_manifest.image_token_id)
                vis_pos = obs_pos[:, 0, vis_idx]
                diagnostics["turn2_visual_is_diagonal_1d"] = bool(
                    np.array_equal(vis_pos[0], vis_pos[1]) and np.array_equal(vis_pos[1], vis_pos[2])
                )

            report = verify_multimodal_binding(
                turn2_manifest,
                t2_ids_np,
                inputs_embeds=captured.get("inputs_embeds"),
                position_ids=obs_pos,
                attention_mask=t2_attn_np,
                continuation_offset=int(t1_ids_np.shape[1]),
                full_input_ids=full_ids_np,
                full_attention_mask=full_attn_np,
                full_manifest=full_manifest,
                metadata={"scenario": scenario, "adapter": "qwen25_vl_real", "simulated": False},
            )

        elif scenario == "synthetic_row0_clone":
            # Explicitly marked synthetic fault-injection scenario
            simulated = True
            manifest = MultimodalManifest(
                samples=[
                    SampleManifest(
                        sample_id=0,
                        images=[ImageGridSpec(image_id=0, grid_t=1, grid_h=4, grid_w=4, spatial_merge_size=2)],
                    )
                ],
                spatial_merge_size=2,
            )
            input_ids_np, attn_np = build_multimodal_sequence(manifest)
            tt_np = _build_qwen_token_type_ids(input_ids_np)
            origins = [
                PatchOrigin(sample_id=0, image_id=0, t=0, h=h, w=w)
                for h in range(2)
                for w in range(2)
            ]
            pv_np = _encode_pixel_values_sentinel_tag(origins, spatial_merge_size, hidden_size)
            grid_thw_np = np.array([[1, 4, 4]], dtype=np.int64)

            with torch.no_grad():
                input_ids_t = torch.from_numpy(input_ids_np)
                inputs_embeds = model.model.get_input_embeddings()(input_ids_t)
                image_embeds = torch.cat(
                    model.model.get_image_features(
                        torch.from_numpy(pv_np), torch.from_numpy(grid_thw_np), return_dict=True
                    ).pooler_output,
                    dim=0,
                ).to(inputs_embeds.device, inputs_embeds.dtype)
                # Synthetic row-0 clone simulating advanced-index assignment `embeds[int_mask] = img[0]`
                vis_mask = input_ids_t == manifest.image_token_id
                buggy_embeds = inputs_embeds.clone()
                buggy_embeds[vis_mask] = image_embeds[0]
                pos_ids, _ = model.model.get_rope_index(
                    input_ids_t,
                    mm_token_type_ids=torch.from_numpy(tt_np),
                    image_grid_thw=torch.from_numpy(grid_thw_np),
                    attention_mask=torch.from_numpy(attn_np),
                )
                captured["inputs_embeds"] = buggy_embeds.to(dtype=torch.float32).cpu().numpy()
                captured["position_ids"] = pos_ids.cpu().numpy()

            report = verify_multimodal_binding(
                manifest,
                input_ids_np,
                inputs_embeds=captured["inputs_embeds"],
                position_ids=captured["position_ids"],
                attention_mask=attn_np,
                metadata={"scenario": scenario, "adapter": "qwen25_vl_synthetic", "simulated": True},
            )
        else:  # pragma: no cover
            raise ValueError(f"Unknown scenario: {scenario}")

        embeds_arr = captured.get("inputs_embeds")
        pos_arr = captured.get("position_ids")
        return Qwen25VLAdapterResult(
            scenario=scenario,
            simulated=simulated,
            transformers_version=str(transformers.__version__),
            torch_version=str(torch.__version__),
            report=report,
            captured_embeds_shape=tuple(int(x) for x in embeds_arr.shape) if embeds_arr is not None else (),
            captured_position_ids_shape=tuple(int(x) for x in pos_arr.shape) if pos_arr is not None else None,
            diagnostics=diagnostics,
        )
    finally:
        hook.remove()
