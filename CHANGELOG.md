# Changelog

All notable changes to `pixbind` will be documented in this file.

## [0.2.0] - 2026-12-26

### Added
- **Vectorized Chunked Sentinel Decoder (`decode_patch_origins_batch`, `crc8_smbus_batch`):** Fast 16-bit magic pre-filter + bounded-RAM chunked Stage 2 verifying 32,768+ token contexts on CPU with 100% scalar parity.
- **Universal Drop-In PyTorch Probe (`pixbind.adapters.torch_probe.probe_vlm_forward`):** 3-line context manager automatically capturing copy-safe pre-scatter `text_embeds`, post-scatter `inputs_embeds`, and `position_ids` on any PyTorch/HF VLM.
- **Live 1D-RoPE LLaVA CPU Adapter (`pixbind.adapters.llava_1d_adapter`):** Offline `LlavaForConditionalGeneration` verification proving Engine 1 universality and Engine 2 `UNKNOWN (NON_3D_POSITION_IDS)` abstention.
- **Real Captured-Trace `ddmin` (`minimize_captured_trace` & `pixbind minimize --tensors`):** Minimizes real failing `.npz` captures preserving logical beam groups and emits standalone zero-`pixbind` NumPy reproducers verifying both provenance and full 3D M-RoPE lattices under `python -O`.
- **Static AST Linter Rules `PB005` & `PB006`:** Scope-guarded detection of `position_ids.repeat_interleave(..., dim=0/None)` on 3D M-RoPE tensors and unguarded `attention_mask.cumsum()`.
- **200-Case Upstream Differential Oracle & `examples/`:** Proves 0/200 disagreements against real `transformers==5.27.1` `Qwen2_5_VLModel.get_rope_index`, plus `pixbind.testing.assert_multimodal_binding` and runnable examples.

## [0.1.0] - 2026-12-26

### Added
- **Engine 1 (`pixbind.provenance`):** Bipolar `{-1, +1}` 64-bit framing-magic (`0xA55A`) + CRC-8 (`poly=0x07`) + uniform-magnitude parity sentinel codec (FP32/FP16/BF16 bit-exact, positive `embed_scale` invariant, overflow-safe), strict IMAGE vs VIDEO modality separation, optional pre-scatter `text_embeds` baseline (`VISUAL_SLOT_UNSCATTERED`), and row-level provenance root-cause classifier.
- **Engine 2 (`pixbind.mrope`):** Exact arbitrary-precision $\mathbb{Z}^3$ 4-axiom 3D M-RoPE lattice prover with per-frame `Qwen2.5-VL` video temporal scaling (`trunc(t * second_per_grid_t * tokens_per_second)`), per-row modal-anchor shift invariance, and full-context cached `rope_deltas` continuation parity.
- **Live Adapter (`pixbind.adapters.qwen25_vl_adapter`):** Optional zero-weights offline `Qwen2_5_VLForConditionalGeneration` CPU adapter verifying real upstream prefill, beam expansion, and cached Turn-2 continuation.
- **Static AST Linter (`pixbind.lint`):** Non-executing flow-sensitive rules `PB000`-`PB004`.
- **Minimizer (`pixbind.minimizer`):** Fixpoint jointly 1-minimal Zeller `ddmin` + standalone zero-`pixbind` `python -O`-safe witness scripts.
- **CLI & Reporting (`pixbind.cli`, `pixbind.report`):** `demo`, `verify` (with `--full-manifest`), `lint`, `minimize`, `bench`, strict exit precedence `2 > 1 > 3 > 0`, Rich terminal, XSS-safe HTML, and SARIF 2.1.0 output.
- **Benchmark (`pixbind.bench`):** 25-case `PixBindBench` with exact cause-set equality and confusion-matrix accounting.
