# pixbind

**Prove your Vision-Language Model actually sees the right image in the right place.**

`pixbind` is a deterministic, zero-GPU, zero-weights **visual-feature provenance & 3D M-RoPE lattice verifier** for Vision-Language Models (Qwen2/2.5-VL, LLaVA, Gemma 3, SmolVLM, vLLM, SGLang, and custom multimodal serving/training pipelines).

[![CI](https://github.com/krishna-bairagi/pixbind/actions/workflows/ci.yml/badge.svg)](https://github.com/krishna-bairagi/pixbind/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)

---

## Why `pixbind` Exists

Modern VLMs stitch vision patches into LLM token streams using fragile tensor glue: ragged `masked_scatter`, multi-image beam expansion, `spatial_merge_size` slicing, left-padding offsets, and cached 3D M-RoPE `rope_deltas`. When that glue breaks, **tensor shapes still match, no exception is raised, and the model silently hallucinates on the wrong image or flattened 1D patch positions**:

- **Multi-image beam scrambling (`huggingface/transformers#49274`):** Expanding a 2-image prompt `[A, B]` with `num_beams=2` via per-image `repeat_interleave` silently turns `[A, B]` into `[A, A]` for beam 0 and `[B, B]` for beam 1 — identical shapes and global feature multisets.
- **Spatial merge slicing mismatch (`vllm-project/vllm#23371`):** Using raw `grid_thw.prod(-1)` without dividing by `spatial_merge_size**2` shifts visual token boundaries and M-RoPE coordinates by 4×.
- **Cached Turn-2 image flattening (`Qwen2_5_VLModel.compute_3d_position_ids`):** In `transformers==5.27.1`, when a cached Turn-2 forward (`cache_length > 0`) introduces a new image while `self.rope_deltas is not None`, `compute_3d_position_ids` falls into the 1D text continuation branch and silently flattens the Turn-2 image's 2D lattice onto the 1D diagonal `t == h == w` (caught live on CPU in `tests/test_qwen25_vl_live.py` and statically by `pixbind lint` rule `PB003` at line 1153 of `modeling_qwen2_5_vl.py`).

`pixbind` turns silent multimodal binding bugs into **exact slot-level counterexamples in milliseconds on CPU**.

---

## Architecture: Two Decoupled Formal Engines + Static Linter + `ddmin`

1. **Engine 1 — Universal Visual-Slot Provenance (`pixbind.provenance`)**
   - Works on **any** VLM (1D-RoPE LLaVA/Gemma 3/SmolVLM and 3D M-RoPE Qwen2/2.5-VL).
   - Encodes every merged patch's exact `(sample_id, image_id, t, h, w)` into a **64-channel bipolar `{-1.0, +1.0}` framing-magic (`0xA55A`) + CRC-8 (`poly=0x07`) + alternating parity sentinel**.
   - **100% bit-exact in FP32, FP16, and BF16** (unlike naive scalar IDs, which collide heavily in BF16's 7-bit mantissa) and **invariant to positive scalar `embed_scale`** (such as `sqrt(D)` in Gemma 3 / LLaVA).
   - **Three-valued epistemic soundness (`SAFE` / `UNSAFE` / `UNKNOWN`):** Linear projector mixing, LayerNorm distortion, or `D < 64` fails closed to `UNKNOWN` instead of emitting false-positive bugs.
   - Detects `BEAM_IMAGE_GROUP_CORRUPTED`, `SLOT_ROW_CLONED`, `CROSS_SAMPLE_BLEED`, `MULTI_IMAGE_SWAP`, `SPATIAL_GRID_TRANSPOSED`, `PATCH_ORDER_MISMATCH`, `VISUAL_COUNT_MISMATCH`, `VISUAL_MODALITY_MISMATCH`, `VISUAL_BLOCK_SPLIT`, `VISUAL_SLOT_UNSCATTERED`, and `VISUAL_TEXT_BLEED`.

2. **Engine 2 — Exact $\mathbb{Z}^3$ 4-Axiom 3D M-RoPE Lattice Prover (`pixbind.mrope`)**
   - Uses arbitrary-precision Python integer arithmetic in $\mathbb{Z}^3$ (immune to `int64` wraparound / `uint64` overflow).
   - Checks all 4 axioms:
     1. Exact `(t, h, w)` visual lattice isomorphism with `spatial_merge_size` and exact `Qwen2.5-VL` per-frame video temporal truncation `trunc(t * second_per_grid_t * tokens_per_second)`.
     2. Post-vision text step continuity (`max(p_visual) + 1`).
     3. Per-row modal-anchor shift-invariant pairwise displacement (0% FPR on uniform additive RoPE shifts, pinpointing single-token corruption even at index 0).
     4. Cached `rope_deltas` continuation parity against full-prefill reference (with strict slice, mask, and manifest consistency validation).
   - Fails closed to `UNKNOWN` on 1D RoPE `(B, S)` tensors (`NON_3D_POSITION_IDS`), unscaled `T > 1` video grids (`UNSUPPORTED_VIDEO_TEMPORAL_SCALE`), or all-masked empty sequences (`EMPTY_ACTIVE_SEQUENCE`).

3. **Static Non-Executing AST Multimodal Glue Linter (`pixbind lint`)**
   - Zero code execution; safe on untrusted repositories.
   - Rules: `PB000` (parse/encoding error), `PB001` (flow-sensitive non-bool mask in `masked_scatter` or subscript assignment `embeds[int_mask] = ...`), `PB002` (direct `repeat_interleave` on packed multimodal tensors), `PB003` (unguarded cached `self.rope_deltas` continuation), `PB004` (`grid_thw.prod()` missing `spatial_merge_size`).

4. **Fixpoint Zeller `ddmin` Minimizer & Standalone Witness (`pixbind minimize`)**
   - Jointly 1-minimal reduction over samples and images preserving all target `PixBindCause` failure signatures.
   - Emits a standalone, zero-`pixbind`, pure-NumPy Python script that survives `python -O`.

5. **Live Offline `Qwen2_5_VLForConditionalGeneration` CPU Adapter (`pixbind.adapters.qwen25_vl_adapter`)**
   - Optional extra (`pip install 'pixbind[transformers]'`). Base runtime wheel requires only `numpy`, `pydantic`, `rich`, `typer` — **zero PyTorch or Transformers required**.

---

## Quickstart

```bash
pip install pixbind
```

Run the built-in `< 100 ms` zero-GPU demo:

```bash
pixbind demo
```

Run the 25-case `PixBindBench` verification suite:

```bash
pixbind bench
```

Verify a captured multimodal trace (`.json` manifest + `.npz` tensors):

```bash
pixbind verify manifest.json trace.npz \
  --full-manifest full_manifest.json \
  --html-out report.html \
  --sarif-out report.sarif
```

Statically lint a VLM codebase (zero execution):

```bash
pixbind lint path/to/vlm_repo --sarif-out lint.sarif
```

### Strict CLI Exit Codes (`2 > 1 > 3 > 0`)

| Exit Code | Meaning |
|---:|---|
| `0` | `SAFE` (verified clean) |
| `1` | `UNSAFE` (concrete binding/M-RoPE violation or lint error) |
| `2` | Operational / input / schema / I/O error |
| `3` | `UNKNOWN` (epistemic abstention — e.g. `D < 64`, linear mixing, 1D RoPE) |

---

## Measured Verification Results

Measured locally on Python 3.13 (`numpy==2.5.5`, `torch==2.16.0`, `transformers==5.27.1`, `HF_HUB_OFFLINE=1`, CPU-only):

| Check | Result |
|---|---|
| `PixBindBench` (25 cases, exact cause-set equality) | **25/25 PASS** (~11 ms total) |
| Confusion Matrix | **TP=14, FP=0, TN=7, FN=0, UNKNOWN=4/4** (`unknown_false_unsafe=0`, `unknown_false_safe=0`) |
| `pytest` (unit + Hypothesis properties + 14 adversarial `gstack /review` regressions + 5 live `Qwen2.5-VL` CPU tests) | **32/32 PASS** (~3.9 s) |
| `mypy --strict src` | **0 errors** across 23 files |
| `ruff check src tests` | **0 issues** |
| Live `transformers==5.27.1` `Qwen2_5_VLForConditionalGeneration` CPU checks | `clean_prefill` (FP32 & BF16) = `SAFE`; `beam_expand_precomputed` = `SAFE`; `beam_expand_raw_bug` (unchanged upstream `_expand_inputs_for_generation`) = `UNSAFE`; `cached_turn2_image_bug` (verified `DynamicCache` + 1D visual flattening) = `UNSAFE (MROPE_STALE_ROPE_DELTAS)` |

---

## Documentation

- [Architecture & Formal Invariants](docs/DESIGN.md)
- [Changelog](CHANGELOG.md)
- [Contributing](CONTRIBUTING.md)
- [Security Policy](SECURITY.md)

## License

Apache License 2.0 — see [LICENSE](LICENSE).
