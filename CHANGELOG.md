# Changelog

All notable changes to `pixbind` will be documented in this file.

## [0.1.0] - 2026-12-26

### Added
- **Engine 1 (`pixbind.provenance`):** Bipolar `{-1, +1}` 64-bit framing-magic (`0xA55A`) + CRC-8 (`poly=0x07`) + uniform-magnitude parity sentinel codec (FP32/FP16/BF16 bit-exact, positive `embed_scale` invariant, overflow-safe), strict IMAGE vs VIDEO modality separation, optional pre-scatter `text_embeds` baseline (`VISUAL_SLOT_UNSCATTERED`), and row-level provenance root-cause classifier.
- **Engine 2 (`pixbind.mrope`):** Exact arbitrary-precision $\mathbb{Z}^3$ 4-axiom 3D M-RoPE lattice prover with per-frame `Qwen2.5-VL` video temporal scaling (`trunc(t * second_per_grid_t * tokens_per_second)`), per-row modal-anchor shift invariance, and full-context cached `rope_deltas` continuation parity.
- **Live Adapter (`pixbind.adapters.qwen25_vl_adapter`):** Optional zero-weights offline `Qwen2_5_VLForConditionalGeneration` CPU adapter verifying real upstream prefill, beam expansion, and cached Turn-2 continuation.
- **Static AST Linter (`pixbind.lint`):** Non-executing flow-sensitive rules `PB000`-`PB004`.
- **Minimizer (`pixbind.minimizer`):** Fixpoint jointly 1-minimal Zeller `ddmin` + standalone zero-`pixbind` `python -O`-safe witness scripts.
- **CLI & Reporting (`pixbind.cli`, `pixbind.report`):** `demo`, `verify` (with `--full-manifest`), `lint`, `minimize`, `bench`, strict exit precedence `2 > 1 > 3 > 0`, Rich terminal, XSS-safe HTML, and SARIF 2.1.0 output.
- **Benchmark (`pixbind.bench`):** 25-case `PixBindBench` with exact cause-set equality and confusion-matrix accounting.
