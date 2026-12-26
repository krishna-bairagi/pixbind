"""Universal drop-in PyTorch VLM instrumentation probe (`probe_vlm_forward`).

Allows any VLM engineer to wrap an existing PyTorch / Hugging Face multimodal model
(Qwen2/2.5-VL, LLaVA, Gemma 3, SmolVLM, or custom VLM) in 3 lines of code:

    with probe_vlm_forward(model, manifest) as probe:
        model(input_ids=..., mm_encoder_outputs=probe.sentinel_encoder_outputs(), ...)
    report = probe.verify(input_ids, attention_mask=attention_mask)

Captures:
  - Pre-scatter `text_embeds` (hooked automatically on `get_input_embeddings()`) so
    untouched unscattered visual slots are caught as `UNSAFE (VISUAL_SLOT_UNSCATTERED)`!
  - Post-scatter `inputs_embeds` AND `position_ids` (hooked automatically on `language_model`).
  - Always removes all PyTorch forward hooks cleanly in `finally`.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pixbind.models import MultimodalManifest, VerificationReport
from pixbind.provenance.verifier import build_sentinel_stream
from pixbind.sentinel.codec import DEFAULT_MAGNITUDE_RTOL
from pixbind.verifier import verify_multimodal_binding


def _resolve_language_model(model: Any) -> Any:
    """Locate the inner language model module on standard HF/custom VLM layouts."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "language_model"):
        return model.language_model
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    raise ValueError(
        "Could not locate language_model module automatically; pass `language_model=...` explicitly."
    )


def _resolve_input_embeddings(model: Any) -> Any | None:
    """Locate the token embedding layer to capture pre-scatter `text_embeds`."""
    if hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        if emb is not None:
            return emb
    if hasattr(model, "model") and hasattr(model.model, "get_input_embeddings"):
        emb = model.model.get_input_embeddings()
        if emb is not None:
            return emb
    return None


@dataclass
class VLMForwardProbe:
    """Live PyTorch forward capture & verification handle."""

    model: Any
    manifest: MultimodalManifest
    hidden_size: int
    captured_inputs_embeds: NDArray[np.float32] | None = None
    captured_text_embeds: NDArray[np.float32] | None = None
    captured_position_ids: NDArray[np.int64] | None = None
    forward_calls: int = 0
    _metadata: dict[str, str | int | float | bool] = field(default_factory=dict)

    def sentinel_image_embeds_list(self, *, dtype: Any = None, device: Any = None) -> list[Any]:
        """Build per-image sentinel tensors matching `mm_encoder_outputs['image'].pooler_output`."""
        torch = importlib.import_module("torch")
        flat_np = build_sentinel_stream(self.manifest, self.hidden_size, dtype=np.float32)
        out: list[Any] = []
        offset = 0
        for sample in self.manifest.samples:
            for img in sample.images:
                n = img.merged_token_count
                t = torch.from_numpy(flat_np[offset : offset + n].copy())
                if dtype is not None:
                    t = t.to(dtype=dtype)
                if device is not None:
                    t = t.to(device=device)
                out.append(t)
                offset += n
        return out

    def sentinel_encoder_outputs(
        self, *, modality_key: str = "image", dtype: Any = None, device: Any = None
    ) -> dict[str, Any]:
        """Build a transformers `mm_encoder_outputs` dict populated with bipolar CRC-8 sentinels."""
        modeling_outputs = importlib.import_module("transformers.modeling_outputs")
        base_out_cls: Any = modeling_outputs.BaseModelOutputWithPooling
        per_image = self.sentinel_image_embeds_list(dtype=dtype, device=device)
        torch = importlib.import_module("torch")
        concat = torch.cat(per_image, dim=0) if per_image else torch.empty((0, self.hidden_size))
        return {
            modality_key: base_out_cls(
                last_hidden_state=concat,
                pooler_output=tuple(per_image),
            )
        }

    def verify(
        self,
        input_ids: Any,
        *,
        attention_mask: Any | None = None,
        manifest: MultimodalManifest | None = None,
        verify_mrope: bool = True,
        continuation_offset: int | None = None,
        full_input_ids: Any | None = None,
        full_attention_mask: Any | None = None,
        full_manifest: MultimodalManifest | None = None,
        magnitude_rtol: float = DEFAULT_MAGNITUDE_RTOL,
    ) -> VerificationReport:
        """Verify the captured forward tensors against the manifest."""
        if self.captured_inputs_embeds is None and self.captured_position_ids is None:
            raise RuntimeError(
                "VLMForwardProbe captured no tensors — ensure the model forward pass ran inside the `with` block."
            )

        def _to_np(x: Any) -> NDArray[Any] | None:
            if x is None:
                return None
            if hasattr(x, "detach"):
                return np.asarray(x.detach().cpu().numpy())
            return np.asarray(x)

        ids_np = _to_np(input_ids)
        assert ids_np is not None
        attn_np = _to_np(attention_mask)
        full_ids_np = _to_np(full_input_ids)
        full_attn_np = _to_np(full_attention_mask)

        target_manifest = manifest if manifest is not None else self.manifest
        pos_ids = self.captured_position_ids if verify_mrope else None

        # Only pass captured_text_embeds if its shape matches captured_inputs_embeds
        text_baseline = (
            self.captured_text_embeds
            if (
                self.captured_text_embeds is not None
                and self.captured_inputs_embeds is not None
                and self.captured_text_embeds.shape == self.captured_inputs_embeds.shape
            )
            else None
        )

        return verify_multimodal_binding(
            target_manifest,
            ids_np,
            inputs_embeds=self.captured_inputs_embeds,
            text_embeds=text_baseline,
            position_ids=pos_ids,
            attention_mask=attn_np,
            continuation_offset=continuation_offset,
            full_input_ids=full_ids_np,
            full_attention_mask=full_attn_np,
            full_manifest=full_manifest,
            magnitude_rtol=magnitude_rtol,
            metadata={"probe_forward_calls": self.forward_calls, **self._metadata},
        )


@contextmanager
def probe_vlm_forward(
    model: Any,
    manifest: MultimodalManifest,
    *,
    hidden_size: int | None = None,
    language_model: Any | None = None,
    embedding_layer: Any | None = None,
) -> Iterator[VLMForwardProbe]:
    """Context manager attaching non-invasive forward hooks to any PyTorch/HF VLM."""
    torch = importlib.import_module("torch")
    lm = language_model if language_model is not None else _resolve_language_model(model)
    emb_mod = embedding_layer if embedding_layer is not None else _resolve_input_embeddings(model)

    resolved_hidden = hidden_size
    if resolved_hidden is None:
        cfg = getattr(model, "config", None)
        text_cfg = getattr(cfg, "text_config", cfg)
        resolved_hidden = int(getattr(text_cfg, "hidden_size", 0))
    if resolved_hidden <= 0:
        raise ValueError("Could not infer hidden_size from model.config; pass hidden_size=...")

    probe = VLMForwardProbe(model=model, manifest=manifest, hidden_size=resolved_hidden)
    handles: list[Any] = []

    def _own_copy(tensor: Any, target_dtype: Any) -> NDArray[Any]:
        # Always copy so in-place scatter (e.g. `inputs_embeds[mask] = vis`) on CPU float32
        # can NEVER alias or mutate `captured_text_embeds`!
        return np.array(
            tensor.detach().to(device="cpu", dtype=target_dtype, copy=True).numpy(),
            copy=True,
        )

    def _emb_post_hook(_mod: Any, _args: Any, output: Any) -> None:
        if output is not None and hasattr(output, "detach"):
            probe.captured_text_embeds = _own_copy(output, torch.float32)

    def _lm_pre_hook(_mod: Any, _args: Any, kwargs: dict[str, Any]) -> None:
        probe.forward_calls += 1
        ie = kwargs.get("inputs_embeds")
        if ie is not None and hasattr(ie, "detach"):
            probe.captured_inputs_embeds = _own_copy(ie, torch.float32)
        pi = kwargs.get("position_ids")
        if pi is not None and hasattr(pi, "detach"):
            probe.captured_position_ids = _own_copy(pi, torch.int64)

    if emb_mod is not None:
        handles.append(emb_mod.register_forward_hook(_emb_post_hook))
    handles.append(lm.register_forward_pre_hook(_lm_pre_hook, with_kwargs=True))

    try:
        yield probe
    finally:
        for h in handles:
            h.remove()
