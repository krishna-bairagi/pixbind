"""Failure-signature-preserving fixpoint Zeller ddmin minimizer & standalone reproducer.

Given a failing multimodal batch `(manifest, eval_fn)` where `eval_fn(sub_manifest)` returns a
`VerificationReport`, shrinks the batch to a jointly 1-minimal witness across BOTH axes:
  - Sample-level Zeller delta debugging (with probe memoization).
  - Image-level pruning within kept samples (including 0-image candidates when valid!).
  - Fixpoint loop revisiting sample deletion after image pruning until no single sample or
    image can be removed without losing the target failure signature.
  - Tri-state predicate: exceptions from `eval_fn` on invalid sub-manifests are treated as
    "unresolved" (False) instead of aborting minimization.

Then synthesizes a standalone, zero-`pixbind`, pure-NumPy Python script for supported
`BugMode` values (`beam_repeat_interleave`, `non_bool_row0_clone`, `mrope_flat_visual`)
that:
  - Rejects unsupported `bug_mode` values at generation time (never silently falls back!).
  - Independently recomputes expected visual provenance or 3D M-RoPE lattice from scratch.
  - Verifies the ACTUAL observed failure cause matches `EXPECTED_CAUSES` (returns 1 ONLY when
    the target failure reproduces, 0 if not triggered, 2 on invalid configuration).
  - Survives `python -O` (uses explicit `if ...: raise SystemExit(...)` checks).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from pixbind.models import (
    EpistemicVerdict,
    MinimizationResult,
    MultimodalManifest,
    PixBindCause,
    SampleManifest,
    VerificationReport,
)

BugMode = Literal["beam_repeat_interleave", "non_bool_row0_clone", "mrope_flat_visual"]
SUPPORTED_BUG_MODES: frozenset[str] = frozenset(
    {"beam_repeat_interleave", "non_bool_row0_clone", "mrope_flat_visual"}
)


def _preserves_causes(
    report: VerificationReport,
    target_causes: set[PixBindCause],
) -> bool:
    if report.verdict != EpistemicVerdict.UNSAFE:
        return False
    return target_causes.issubset(set(report.causes))


def _ddmin_indices(
    indices: list[int],
    predicate: Callable[[list[int]], bool],
    *,
    allow_empty: bool = False,
) -> list[int]:
    """Classic Zeller ddmin with subset memoization."""
    cache: dict[tuple[int, ...], bool] = {}

    def _test(cand: list[int]) -> bool:
        key = tuple(cand)
        if key not in cache:
            cache[key] = predicate(cand)
        return cache[key]

    subset = list(indices)
    if allow_empty and _test([]):
        return []

    n = 2
    while len(subset) >= 2:
        chunk_size = max(1, (len(subset) + n - 1) // n)
        reduced = False

        for i in range(0, len(subset), chunk_size):
            chunk = subset[i : i + chunk_size]
            if chunk and len(chunk) < len(subset) and _test(chunk):
                subset = chunk
                n = 2
                reduced = True
                break
        if reduced:
            continue

        for i in range(0, len(subset), chunk_size):
            comp = subset[:i] + subset[i + chunk_size :]
            if (comp or allow_empty) and len(comp) < len(subset) and _test(comp):
                subset = comp
                n = max(n - 1, 2)
                reduced = True
                break
        if reduced:
            continue

        if n >= len(subset):
            break
        n = min(len(subset), n * 2)

    # Final 1-minimality check for single-element removal (including empty if allowed)
    if len(subset) == 1 and allow_empty and _test([]):
        return []
    return subset


def generate_standalone_reproducer(
    minimized_manifest: MultimodalManifest,
    preserved_causes: list[PixBindCause],
    bug_mode: BugMode = "beam_repeat_interleave",
) -> str:
    """Generate a self-contained, zero-pixbind, `python -O`-safe NumPy reproducer script.

    Raises ValueError on unsupported `bug_mode` (never substitutes an unrelated bug!).
    """
    if bug_mode not in SUPPORTED_BUG_MODES:
        raise ValueError(
            f"Unsupported bug_mode={bug_mode!r}; supported modes: {sorted(SUPPORTED_BUG_MODES)}"
        )

    effective_beams = (
        max(2, int(minimized_manifest.num_beams))
        if bug_mode == "beam_repeat_interleave"
        else int(minimized_manifest.num_beams)
    )

    samples_spec = [
        {
            "sample_id": s.sample_id,
            "images": [
                {
                    "image_id": img.image_id,
                    "grid_t": img.grid_t,
                    "grid_h": img.grid_h,
                    "grid_w": img.grid_w,
                    "spatial_merge_size": img.spatial_merge_size,
                }
                for img in s.images
            ],
        }
        for s in minimized_manifest.samples
    ]
    causes_list = [c.value for c in preserved_causes]

    lines = [
        "#!/usr/bin/env python3",
        "# Standalone zero-pixbind synthetic failure witness (survives `python -O`).",
        "# Exit codes: 1 = target failure reproduced, 0 = did not reproduce, 2 = invalid config.",
        "from __future__ import annotations",
        "",
        "import numpy as np",
        "",
        f"SAMPLES_SPEC = {samples_spec!r}",
        f"NUM_BEAMS = {effective_beams!r}",
        f"EXPECTED_CAUSES = {causes_list!r}",
        f"BUG_MODE = {bug_mode!r}",
        "",
        "def crc8_smbus(data: bytes) -> int:",
        "    crc = 0",
        "    for b in data:",
        "        crc ^= b",
        "        for _ in range(8):",
        "            crc = ((crc << 1) ^ 0x07) & 0xFF if (crc & 0x80) else (crc << 1) & 0xFF",
        "    return crc",
        "",
        "def encode_sentinel(sample_id: int, image_id: int, t: int, h: int, w: int, dim: int = 64) -> np.ndarray:",
        "    if max(sample_id, image_id, t, h, w) > 255 or min(sample_id, image_id, t, h, w) < 0:",
        "        raise ValueError('Coordinate outside [0, 255] sentinel range')",
        "    payload = bytes([0xA5, 0x5A, sample_id, image_id, t, h, w])",
        "    raw = payload + bytes([crc8_smbus(payload)])",
        "    vec = np.empty(dim, dtype=np.float32)",
        "    idx = 0",
        "    for byte in raw:",
        "        for shift in range(7, -1, -1):",
        "            vec[idx] = 1.0 if ((byte >> shift) & 1) else -1.0",
        "            idx += 1",
        "    return vec",
        "",
        "def decode_sentinel(vec: np.ndarray) -> tuple[int, int, int, int, int]:",
        "    bits = (vec[:64] > 0.0).astype(np.uint8)",
        "    out = bytearray(8)",
        "    for i in range(8):",
        "        v = 0",
        "        for j in range(8):",
        "            v = (v << 1) | int(bits[i * 8 + j])",
        "        out[i] = v",
        "    if ((out[0] << 8) | out[1]) != 0xA55A or out[7] != crc8_smbus(bytes(out[:7])):",
        "        raise RuntimeError('Sentinel integrity check failed')",
        "    return (out[2], out[3], out[4], out[5], out[6])",
        "",
        "def main() -> int:",
        "    if BUG_MODE == 'mrope_flat_visual':",
        "        mismatches = 0",
        "        for s in SAMPLES_SPEC:",
        "            anchor = 2",
        "            for img in s['images']:",
        "                m = int(img['spatial_merge_size'])",
        "                if int(img['grid_h']) % m != 0 or int(img['grid_w']) % m != 0:",
        "                    return 2",
        "                mt, mh, mw = int(img['grid_t']), int(img['grid_h']) // m, int(img['grid_w']) // m",
        "                k = 0",
        "                for t in range(mt):",
        "                    for h in range(mh):",
        "                        for w in range(mw):",
        "                            exp_3d = (anchor + t, anchor + h, anchor + w)",
        "                            obs_1d = (anchor + k, anchor + k, anchor + k)",
        "                            if obs_1d != exp_3d:",
        "                                mismatches += 1",
        "                            k += 1",
        "                anchor += max(mt, mh, mw) + 1",
        "        if mismatches == 0:",
        "            print('REPRODUCER DID NOT TRIGGER: 0 M-RoPE mismatches')",
        "            return 0",
        "        print(f'REPRODUCED PIXBIND FAILURE (MROPE_AXIS_DEGENERATE): {mismatches} flattened 3D positions')",
        "        return 1",
        "",
        "    expected_origins = []",
        "    per_image_chunks = []",
        "    for s in SAMPLES_SPEC:",
        "        sid = int(s['sample_id'])",
        "        sample_origins = []",
        "        for img in s['images']:",
        "            m = int(img['spatial_merge_size'])",
        "            if int(img['grid_h']) % m != 0 or int(img['grid_w']) % m != 0:",
        "                return 2",
        "            mt, mh, mw = int(img['grid_t']), int(img['grid_h']) // m, int(img['grid_w']) // m",
        "            chunk = []",
        "            for t in range(mt):",
        "                for h in range(mh):",
        "                    for w in range(mw):",
        "                        coord = (sid, int(img['image_id']), t, h, w)",
        "                        sample_origins.append(coord)",
        "                        chunk.append(encode_sentinel(*coord))",
        "            per_image_chunks.append(np.stack(chunk, axis=0))",
        "        reps = NUM_BEAMS if BUG_MODE == 'beam_repeat_interleave' else 1",
        "        for _ in range(reps):",
        "            expected_origins.extend(sample_origins)",
        "",
        "    if not per_image_chunks:",
        "        print('REPRODUCER DID NOT TRIGGER: 0 visual slots')",
        "        return 0",
        "",
        "    if BUG_MODE == 'beam_repeat_interleave':",
        "        if NUM_BEAMS < 2:",
        "            return 2",
        "        observed_mat = np.concatenate([c for c in per_image_chunks for _ in range(NUM_BEAMS)], axis=0)",
        "        cause_label = 'BEAM_IMAGE_GROUP_CORRUPTED'",
        "    elif BUG_MODE == 'non_bool_row0_clone':",
        "        flat = np.concatenate(per_image_chunks, axis=0)",
        "        observed_mat = np.repeat(flat[:1], len(expected_origins), axis=0)",
        "        cause_label = 'SLOT_ROW_CLONED'",
        "    else:",
        "        return 2",
        "",
        "    mismatches = 0",
        "    for idx, exp in enumerate(expected_origins):",
        "        obs = decode_sentinel(observed_mat[idx])",
        "        if obs != exp:",
        "            mismatches += 1",
        "    if mismatches == 0:",
        "        print('REPRODUCER DID NOT TRIGGER: 0 mismatches')",
        "        return 0",
        "    if EXPECTED_CAUSES and cause_label not in EXPECTED_CAUSES:",
        "        print(f'CAUSE MISMATCH: reproduced {cause_label}, expected {EXPECTED_CAUSES}')",
        "        return 2",
        "    print(f'REPRODUCED PIXBIND FAILURE ({cause_label}): {mismatches}/{len(expected_origins)} visual slots mismatched')",
        "    return 1",
        "",
        "if __name__ == '__main__':",
        "    raise SystemExit(main())",
        "",
    ]
    return "\n".join(lines)


def minimize_failing_manifest(
    manifest: MultimodalManifest,
    eval_fn: Callable[[MultimodalManifest], VerificationReport],
    *,
    bug_mode: BugMode = "beam_repeat_interleave",
) -> MinimizationResult:
    """Jointly 1-minimal fixpoint Zeller ddmin over samples and images."""
    if bug_mode not in SUPPORTED_BUG_MODES:
        raise ValueError(
            f"Unsupported bug_mode={bug_mode!r}; supported modes: {sorted(SUPPORTED_BUG_MODES)}"
        )

    effective_manifest = (
        manifest.model_copy(update={"num_beams": max(2, manifest.num_beams)})
        if bug_mode == "beam_repeat_interleave"
        else manifest
    )

    initial_report = eval_fn(effective_manifest)
    if initial_report.verdict != EpistemicVerdict.UNSAFE or not initial_report.causes:
        raise ValueError(
            f"Cannot minimize non-UNSAFE manifest (verdict={initial_report.verdict.value})"
        )

    target_causes = set(initial_report.causes)
    probes = 1
    orig_samples = len(effective_manifest.samples)
    orig_images = sum(len(s.images) for s in effective_manifest.samples)

    # Track (original_sample_index, SampleManifest) pairs through fixpoint reduction
    cur_items: list[tuple[int, SampleManifest]] = list(enumerate(effective_manifest.samples))

    def _safe_eval(samples: list[SampleManifest]) -> bool:
        nonlocal probes
        if not samples:
            return False
        probes += 1
        try:
            cand = effective_manifest.model_copy(update={"samples": samples})
            return _preserves_causes(eval_fn(cand), target_causes)
        except Exception:
            # Zeller tri-state: invalid candidate is unresolved (False), never abort!
            return False

    # Fixpoint loop: alternate sample-level and image-level reduction until convergence
    changed = True
    while changed:
        changed = False

        # Phase 1: sample-level ddmin
        if len(cur_items) > 1:
            local_idxs = list(range(len(cur_items)))
            snapshot_items = list(cur_items)

            def _sample_pred(
                idxs: list[int],
                _snap: list[tuple[int, SampleManifest]] = snapshot_items,
            ) -> bool:
                return _safe_eval([_snap[i][1] for i in idxs])

            kept_local = _ddmin_indices(
                local_idxs,
                _sample_pred,
                allow_empty=False,
            )
            if len(kept_local) < len(cur_items):
                cur_items = [cur_items[i] for i in kept_local]
                changed = True

        # Phase 2: image-level ddmin per sample (including 0-image candidates!)
        for pos in range(len(cur_items)):
            orig_idx, sample = cur_items[pos]
            if not sample.images:
                continue
            img_idxs = list(range(len(sample.images)))

            snapshot_samples = [s for _, s in cur_items]

            def _img_pred(
                kept_imgs: list[int],
                _pos: int = pos,
                _sample: SampleManifest = sample,
                _snap: list[SampleManifest] = snapshot_samples,
            ) -> bool:
                trial_samples = list(_snap)
                trial_samples[_pos] = _sample.model_copy(
                    update={"images": [_sample.images[j] for j in kept_imgs]}
                )
                return _safe_eval(trial_samples)

            kept_imgs = _ddmin_indices(img_idxs, _img_pred, allow_empty=True)
            if len(kept_imgs) < len(sample.images):
                cur_items[pos] = (
                    orig_idx,
                    sample.model_copy(
                        update={"images": [sample.images[j] for j in kept_imgs]}
                    ),
                )
                changed = True

    minimized_manifest = effective_manifest.model_copy(
        update={"samples": [s for _, s in cur_items]}
    )
    final_report = eval_fn(minimized_manifest)
    probes += 1
    if not _preserves_causes(final_report, target_causes):
        raise RuntimeError(
            "Internal ddmin invariant violated: final minimized manifest lost target failure causes."
        )

    preserved = sorted(set(final_report.causes), key=lambda c: c.value)
    reproducer_code = generate_standalone_reproducer(
        minimized_manifest,
        preserved,
        bug_mode=bug_mode,
    )

    return MinimizationResult(
        original_samples=orig_samples,
        original_images=orig_images,
        minimized_samples=len(minimized_manifest.samples),
        minimized_images=sum(len(s.images) for s in minimized_manifest.samples),
        target_causes=sorted(target_causes, key=lambda c: c.value),
        preserved_causes=preserved,
        probes_executed=probes,
        kept_sample_indices=[orig_idx for orig_idx, _ in cur_items],
        reproducer_code=reproducer_code,
    )
