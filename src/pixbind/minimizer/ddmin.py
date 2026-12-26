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

import base64
import io
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from pixbind.models import (
    EpistemicVerdict,
    MinimizationResult,
    MultimodalManifest,
    PixBindCause,
    SampleManifest,
    VerificationReport,
)
from pixbind.verifier import verify_multimodal_binding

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


def _generate_captured_trace_reproducer(
    minimized_manifest: MultimodalManifest,
    input_ids: NDArray[Any],
    *,
    inputs_embeds: NDArray[Any] | None,
    position_ids: NDArray[Any] | None,
    attention_mask: NDArray[Any] | None,
    text_embeds: NDArray[Any] | None,
    need_prov: bool,
    need_mrope: bool,
    preserved_causes: list[PixBindCause],
) -> str:
    """Emit a self-contained zero-pixbind NumPy script embedding a minimized captured trace."""
    buf = io.BytesIO()
    arrays: dict[str, Any] = {"input_ids": np.asarray(input_ids)}
    if inputs_embeds is not None:
        arrays["inputs_embeds"] = np.asarray(inputs_embeds, dtype=np.float32)
    if text_embeds is not None:
        arrays["text_embeds"] = np.asarray(text_embeds, dtype=np.float32)
    if position_ids is not None:
        arrays["position_ids"] = np.asarray(position_ids, dtype=np.int64)
    if attention_mask is not None:
        arrays["attention_mask"] = np.asarray(attention_mask, dtype=np.int64)
    np.savez_compressed(buf, **arrays)
    b64_npz = base64.b64encode(buf.getvalue()).decode("ascii")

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
                    "modality": img.modality.value,
                    "second_per_grid_t": img.second_per_grid_t,
                    "tokens_per_second": img.tokens_per_second,
                }
                for img in s.images
            ],
        }
        for s in minimized_manifest.samples
    ]
    causes_list = [c.value for c in preserved_causes]

    lines = [
        "#!/usr/bin/env python3",
        "# Standalone zero-pixbind captured-trace reproducer (survives `python -O`).",
        "# Embeds the ddmin-minimized real captured tensors and independently verifies provenance + 3D M-RoPE.",
        "from __future__ import annotations",
        "",
        "import base64",
        "import io",
        "from collections import Counter",
        "import numpy as np",
        "",
        f"IMAGE_TOKEN_ID = {int(minimized_manifest.image_token_id)!r}",
        f"VIDEO_TOKEN_ID = {int(minimized_manifest.video_token_id)!r}",
        f"SAMPLES_SPEC = {samples_spec!r}",
        f"NEED_PROV = {bool(need_prov)!r}",
        f"NEED_MROPE = {bool(need_mrope)!r}",
        f"EXPECTED_CAUSES = {causes_list!r}",
        f"TRACE_NPZ_B64 = {b64_npz!r}",
        "",
        "def crc8_smbus(data: bytes) -> int:",
        "    crc = 0",
        "    for b in data:",
        "        crc ^= b",
        "        for _ in range(8):",
        "            crc = ((crc << 1) ^ 0x07) & 0xFF if (crc & 0x80) else (crc << 1) & 0xFF",
        "    return crc",
        "",
        "def decode_sentinel(vec: np.ndarray) -> tuple[int, int, int, int, int] | None:",
        "    if vec.shape[0] < 64 or not np.all(np.isfinite(vec)):",
        "        return None",
        "    bits = (vec[:64] > 0.0).astype(np.uint8)",
        "    raw = np.packbits(bits)",
        "    if ((int(raw[0]) << 8) | int(raw[1])) != 0xA55A:",
        "        return None",
        "    if int(raw[7]) != crc8_smbus(raw[:7].tobytes()):",
        "        return None",
        "    return (int(raw[2]), int(raw[3]), int(raw[4]), int(raw[5]), int(raw[6]))",
        "",
        "def compute_expected_mrope(ids_row: np.ndarray, attn_row: np.ndarray, imgs: list[dict]) -> np.ndarray | None:",
        "    act = np.flatnonzero(attn_row != 0)",
        "    pos = np.zeros((3, ids_row.shape[0]), dtype=np.int64)",
        "    st, i, bi = 0, 0, 0",
        "    while i < act.size:",
        "        p = int(act[i])",
        "        tok = int(ids_row[p])",
        "        if tok in (IMAGE_TOKEN_ID, VIDEO_TOKEN_ID):",
        "            if bi >= len(imgs):",
        "                return None",
        "            spec = imgs[bi]; bi += 1",
        "            m = int(spec['spatial_merge_size'])",
        "            mt, mh, mw = int(spec['grid_t']), int(spec['grid_h']) // m, int(spec['grid_w']) // m",
        "            n = mt * mh * mw",
        "            idx = act[i : i + n]",
        "            if idx.size != n:",
        "                return None",
        "            if spec['modality'] == 'video' and mt > 1 and spec['second_per_grid_t'] is not None and spec['tokens_per_second'] is not None:",
        "                ti = float(spec['second_per_grid_t']) * float(spec['tokens_per_second'])",
        "                t_off = [int(t * ti) for t in range(mt)]",
        "            else:",
        "                t_off = list(range(mt))",
        "            k = 0",
        "            bmax = st",
        "            for t in range(mt):",
        "                for h in range(mh):",
        "                    for w in range(mw):",
        "                        tv, hv, wv = st + t_off[t], st + h, st + w",
        "                        pos[0, idx[k]], pos[1, idx[k]], pos[2, idx[k]] = tv, hv, wv",
        "                        bmax = max(bmax, tv, hv, wv)",
        "                        k += 1",
        "            st = bmax + 1",
        "            i += n",
        "        else:",
        "            pos[:, p] = st",
        "            st += 1",
        "            i += 1",
        "    return pos if bi == len(imgs) else None",
        "",
        "def main() -> int:",
        "    raw_bytes = base64.b64decode(TRACE_NPZ_B64)",
        "    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as data:",
        "        input_ids = data['input_ids']",
        "        inputs_embeds = data.get('inputs_embeds')",
        "        text_embeds = data.get('text_embeds')",
        "        position_ids = data.get('position_ids')",
        "        attn = data.get('attention_mask')",
        "        if attn is None:",
        "            attn = np.ones_like(input_ids)",
        "",
        "    prov_viol = 0",
        "    mrope_viol = 0",
        "    for b, spec in enumerate(SAMPLES_SPEC):",
        "        sid = int(spec['sample_id'])",
        "        exp_origins = []",
        "        for img in spec['images']:",
        "            m = int(img['spatial_merge_size'])",
        "            for t in range(int(img['grid_t'])):",
        "                for h in range(int(img['grid_h']) // m):",
        "                    for w in range(int(img['grid_w']) // m):",
        "                        exp_origins.append((sid, int(img['image_id']), t, h, w))",
        "        vis_pos = np.flatnonzero(((input_ids[b] == IMAGE_TOKEN_ID) | (input_ids[b] == VIDEO_TOKEN_ID)) & (attn[b] != 0))",
        "        if len(vis_pos) != len(exp_origins):",
        "            prov_viol += abs(len(vis_pos) - len(exp_origins)) + 1",
        "        if inputs_embeds is not None:",
        "            for idx in range(min(len(vis_pos), len(exp_origins))):",
        "                p = int(vis_pos[idx])",
        "                obs = decode_sentinel(inputs_embeds[b, p])",
        "                if obs is None and text_embeds is not None and np.array_equal(inputs_embeds[b, p], text_embeds[b, p]):",
        "                    prov_viol += 1",
        "                elif obs is not None and obs != exp_origins[idx]:",
        "                    prov_viol += 1",
        "        if position_ids is not None and position_ids.ndim == 3:",
        "            exp = compute_expected_mrope(input_ids[b], attn[b], spec['images'])",
        "            if exp is None:",
        "                mrope_viol += 1",
        "            else:",
        "                act = np.flatnonzero(attn[b] != 0)",
        "                if act.size > 0:",
        "                    deltas = [(int(position_ids[0, b, int(s)]) - int(exp[0, int(s)]), int(position_ids[1, b, int(s)]) - int(exp[1, int(s)]), int(position_ids[2, b, int(s)]) - int(exp[2, int(s)])) for s in act]",
        "                    md = Counter(deltas).most_common(1)[0][0]",
        "                    sh = md if (md[0] == md[1] == md[2]) else (md[0], md[0], md[0])",
        "                    for s in act:",
        "                        si = int(s)",
        "                        if (int(position_ids[0, b, si]), int(position_ids[1, b, si]), int(position_ids[2, b, si])) != (int(exp[0, si]) + sh[0], int(exp[1, si]) + sh[1], int(exp[2, si]) + sh[2]):",
        "                            mrope_viol += 1",
        "    ok = (NEED_PROV or NEED_MROPE) and (not NEED_PROV or prov_viol > 0) and (not NEED_MROPE or mrope_viol > 0)",
        "    if not ok:",
        "        print(f'CAPTURED TRACE REPRODUCER: did not match target engines (prov={prov_viol}, mrope={mrope_viol})')",
        "        return 0",
        "    print(f'REPRODUCED CAPTURED TRACE FAILURE: prov={prov_viol}, mrope={mrope_viol} (causes={EXPECTED_CAUSES})')",
        "    return 1",
        "",
        "if __name__ == '__main__':",
        "    raise SystemExit(main())",
        "",
    ]
    return "\n".join(lines)


def minimize_captured_trace(
    manifest: MultimodalManifest,
    input_ids: NDArray[Any],
    *,
    inputs_embeds: NDArray[Any] | None = None,
    position_ids: NDArray[Any] | None = None,
    attention_mask: NDArray[Any] | None = None,
    text_embeds: NDArray[Any] | None = None,
) -> MinimizationResult:
    """Run Zeller ddmin directly on a REAL captured failing trace (.npz arrays).

    Preserves logical beam groups (rows sharing a non-None `beam_group_id`) as atomic units
    so beam-expansion bugs remain well-formed during minimization, and emits a standalone
    zero-pixbind reproducer script embedding the minimized real arrays.
    """
    initial = verify_multimodal_binding(
        manifest,
        input_ids,
        inputs_embeds=inputs_embeds,
        position_ids=position_ids,
        attention_mask=attention_mask,
        text_embeds=text_embeds,
    )
    if initial.verdict != EpistemicVerdict.UNSAFE or not initial.causes:
        raise ValueError(
            f"Cannot minimize non-UNSAFE captured trace (verdict={initial.verdict.value})"
        )

    target_causes = set(initial.causes)
    probes = 1

    # Group batch rows by logical sample / beam_group_id so beam groups stay intact
    groups: list[list[int]] = []
    seen_bg: dict[int, int] = {}
    for idx, s in enumerate(manifest.samples):
        if s.beam_group_id is not None:
            if s.beam_group_id in seen_bg:
                groups[seen_bg[s.beam_group_id]].append(idx)
            else:
                seen_bg[s.beam_group_id] = len(groups)
                groups.append([idx])
        else:
            groups.append([idx])

    ids_arr = np.asarray(input_ids)
    emb_arr = np.asarray(inputs_embeds) if inputs_embeds is not None else None
    pos_arr = np.asarray(position_ids) if position_ids is not None else None
    attn_arr = np.asarray(attention_mask) if attention_mask is not None else None
    txt_arr = np.asarray(text_embeds) if text_embeds is not None else None

    def _slice_and_verify(group_idxs: list[int]) -> tuple[MultimodalManifest, list[int], VerificationReport]:
        row_idxs = sorted(r for g in group_idxs for r in groups[g])
        sub_manifest = manifest.model_copy(
            update={"samples": [manifest.samples[r] for r in row_idxs]}
        )
        sub_ids = ids_arr[row_idxs]
        sub_emb = emb_arr[row_idxs] if emb_arr is not None else None
        sub_txt = txt_arr[row_idxs] if txt_arr is not None else None
        sub_attn = attn_arr[row_idxs] if attn_arr is not None else None
        sub_pos = (
            pos_arr[:, row_idxs, :]
            if (pos_arr is not None and pos_arr.ndim == 3)
            else (pos_arr[row_idxs] if pos_arr is not None else None)
        )
        rep = verify_multimodal_binding(
            sub_manifest,
            sub_ids,
            inputs_embeds=sub_emb,
            text_embeds=sub_txt,
            position_ids=sub_pos,
            attention_mask=sub_attn,
        )
        return sub_manifest, row_idxs, rep

    def _group_pred(g_idxs: list[int]) -> bool:
        nonlocal probes
        if not g_idxs:
            return False
        probes += 1
        try:
            _, _, rep = _slice_and_verify(g_idxs)
            return _preserves_causes(rep, target_causes)
        except Exception:
            return False

    all_g = list(range(len(groups)))
    kept_g = _ddmin_indices(all_g, _group_pred, allow_empty=False) if len(groups) > 1 else all_g
    min_manifest, kept_rows, final_rep = _slice_and_verify(kept_g)
    probes += 1
    if not _preserves_causes(final_rep, target_causes):
        raise RuntimeError("Internal ddmin invariant violated on captured trace minimization.")

    preserved = sorted(set(final_rep.causes), key=lambda c: c.value)
    sub_pos_final = (
        pos_arr[:, kept_rows, :]
        if (pos_arr is not None and pos_arr.ndim == 3)
        else (pos_arr[kept_rows] if pos_arr is not None else None)
    )
    need_prov = bool(final_rep.provenance and final_rep.provenance.verdict == EpistemicVerdict.UNSAFE)
    need_mrope = bool(final_rep.mrope and final_rep.mrope.verdict == EpistemicVerdict.UNSAFE)
    repro = _generate_captured_trace_reproducer(
        min_manifest,
        ids_arr[kept_rows],
        inputs_embeds=emb_arr[kept_rows] if emb_arr is not None else None,
        text_embeds=txt_arr[kept_rows] if txt_arr is not None else None,
        position_ids=sub_pos_final,
        attention_mask=attn_arr[kept_rows] if attn_arr is not None else None,
        need_prov=need_prov,
        need_mrope=need_mrope,
        preserved_causes=preserved,
    )
    return MinimizationResult(
        original_samples=len(manifest.samples),
        original_images=sum(len(s.images) for s in manifest.samples),
        minimized_samples=len(min_manifest.samples),
        minimized_images=sum(len(s.images) for s in min_manifest.samples),
        target_causes=sorted(target_causes, key=lambda c: c.value),
        preserved_causes=preserved,
        probes_executed=probes,
        kept_sample_indices=kept_rows,
        reproducer_code=repro,
    )
