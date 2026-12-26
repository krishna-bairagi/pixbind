# pixbind Design & Formal Invariants

## 1. Threat Model & Problem Statement

Vision-Language Model (VLM) inference and training stacks execute non-trivial multimodal tensor glue between the vision encoder and the language model:

1. Dynamic resolution patch grids `(T, H, W)` downsampled by `spatial_merge_size` (`H_llm = H // m`, `W_llm = W // m`).
2. Packed ragged visual streams scattered into `(B, S, D)` language token embeddings via placeholder masks.
3. Multi-image beam search expansion (`B -> B * num_beams`).
4. 3D Multimodal Rotary Position Embeddings (`position_ids` of shape `(3, B, S)`) across heterogeneous left-padded batches and KV-cached multi-turn continuations (`rope_deltas`).

Failures in this glue rarely crash with shape errors. Instead, they silently substitute the wrong image, clone patch 0, transpose `(h, w)`, or flatten 2D/3D visual lattices into 1D text diagonals.

`pixbind` separates verification into two mathematically orthogonal engines with strict three-valued epistemic semantics (`SAFE`, `UNSAFE`, `UNKNOWN`).

---

## 2. Engine 1: Bipolar CRC-8 Visual-Slot Provenance

### Sentinel Encoding (`D >= 64`)

Each merged visual patch coordinate `(sample_id, image_id, t, h, w)` with each field in `[0, 255]` is packed into 8 bytes:

- Bytes `[0..1]`: 16-bit framing magic `0xA55A`
- Bytes `[2..6]`: `sample_id, image_id, t, h, w`
- Byte `[7]`: CRC-8 (`poly=0x07`, `init=0x00`, SMBus) over bytes `[0..6]`

Each bit `b_k` is mapped to bipolar `{-1.0, +1.0}` across channels `[0..63]`, with deterministic alternating parity `(+1, -1, +1, -1, ...)` on channels `[64..D-1]`.

### Numerical & Epistemic Properties

- **Exactness in FP32, FP16, and BF16:** `±1.0` has exact zero-mantissa representation in all IEEE 754 binary floating-point formats and `bfloat16`.
- **Positive scalar scale invariance:** Multiplying by `c > 0` (e.g., `sqrt(D)` in Gemma 3 / LLaVA) preserves every sign bit and uniform channel magnitude `|v_i| = c`.
- **Overflow-safe integrity validation:** Scale is estimated by normalizing by `max(|v|)` before taking the median, explicitly rejecting zero channels, non-finite values, or non-uniform magnitudes (`rel_dev > magnitude_rtol`).
- **Fail-closed abstention (`UNKNOWN`):** Unmodeled linear projections, LayerNorm, or `D < 64` yield `UNKNOWN` (`UNMODELED_EMBEDDING_MIXING` / `INSUFFICIENT_SENTINEL_DIM`), never a false `UNSAFE`. Structural violations (`VISUAL_COUNT_MISMATCH`, `VISUAL_MODALITY_MISMATCH`, `VISUAL_BLOCK_SPLIT`) execute independently and always take precedence (`UNSAFE > UNKNOWN > SAFE`).
- **Optional pre-scatter baseline (`text_embeds`):** When supplied, untouched visual slots matching `text_embeds[b, pos]` are classified as `UNSAFE (VISUAL_SLOT_UNSCATTERED)`.

---

## 3. Engine 2: Exact $\mathbb{Z}^3$ 4-Axiom 3D M-RoPE Prover

All coordinate deltas and shift checks use exact Python arbitrary-precision integers (never `int64` wraparound modulo $2^{64}$).

1. **Axiom 1 — Grid Lattice Isomorphism:**
   For each visual block `(T_llm, H_llm, W_llm)` at anchor `p0`:
   - Still images (`modality == IMAGE`): `T(t) = p0 + t`.
   - Videos (`modality == VIDEO`): `T(t) = p0 + int(t * second_per_grid_t * tokens_per_second)` matching upstream `Qwen2_5_VLModel.get_vision_position_ids`. Videos with `T > 1` lacking temporal scaling metadata abstain per row (`UNKNOWN: UNSUPPORTED_VIDEO_TEMPORAL_SCALE`) without suppressing provable `UNSAFE` violations on other rows.
   - Spatial axes: `H(h) = p0 + h`, `W(w) = p0 + w` in row-major `(t, h, w)` order.
2. **Axiom 2 — Post-Vision Text Step Continuity:**
   Active text tokens lie on `t == h == w` and step to `max(p_visual) + 1` immediately after a visual block.
3. **Axiom 3 — Shift-Invariant Pairwise Displacement:**
   Each row anchors on its modal displacement in $\mathbb{Z}^3$, giving 0% false positives under uniform additive RoPE shifts while accurately pinpointing even single-token corruptions at index 0.
4. **Axiom 4 — Cached Continuation Parity:**
   Continuation verification validates exact batch alignment, `input_ids == full_input_ids[:, start:start+S]`, `attention_mask == full_attention_mask[:, start:start+S]`, manifest consistency, and exact absolute $\mathbb{Z}^3$ parity against full prefill.

---

## 4. Manifest Identity Invariants

Cross-sample and multi-image swaps are mathematically observable only when logical identities are distinct. `MultimodalManifest` enforces at construction time:

- Mutually distinct `image_token_id`, `video_token_id`, and `pad_token_id`.
- Unique `image_id` within every `SampleManifest`.
- Unique `sample_id` across independent logical samples (duplicate `sample_id` is permitted only for validated beam replicas sharing a non-None `beam_group_id`, identical `images`, and distinct `beam_index` values).
