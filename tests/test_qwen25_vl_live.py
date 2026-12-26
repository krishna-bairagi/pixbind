"""Live upstream Hugging Face `transformers` Qwen2.5-VL CPU oracle tests (zero weights, offline)."""

from __future__ import annotations

import os

import pytest

from pixbind.models import EpistemicVerdict, PixBindCause

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def test_live_qwen25_vl_clean_prefill_fp32_and_bf16() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from pixbind.adapters.qwen25_vl_adapter import run_qwen25_vl_scenario

    for dtype_str in ("float32", "bfloat16"):
        res = run_qwen25_vl_scenario("clean_prefill", dtype_str=dtype_str)  # type: ignore[arg-type]
        assert not res.simulated
        assert res.report.verdict == EpistemicVerdict.SAFE, (
            f"clean_prefill ({dtype_str}) unexpectedly failed: {res.report.summary}"
        )
        assert res.report.provenance is not None
        assert res.report.provenance.verdict == EpistemicVerdict.SAFE
        assert res.report.mrope is not None
        assert res.report.mrope.verdict == EpistemicVerdict.SAFE


def test_live_qwen25_vl_beam_expand_precomputed_safe() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from pixbind.adapters.qwen25_vl_adapter import run_qwen25_vl_scenario

    res = run_qwen25_vl_scenario("beam_expand_precomputed")
    assert not res.simulated
    assert res.report.verdict == EpistemicVerdict.SAFE, res.report.summary


def test_live_qwen25_vl_beam_expand_raw_upstream_unchanged() -> None:
    """Passes ACTUAL raw pixel_values + image_grid_thw into upstream _expand_inputs_for_generation."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from pixbind.adapters.qwen25_vl_adapter import run_qwen25_vl_scenario

    res = run_qwen25_vl_scenario("beam_expand_raw_bug")
    assert not res.simulated
    # Verify upstream _expand_inputs_for_generation actually received & expanded raw tensors!
    assert "expanded_grid_thw" in res.diagnostics
    assert "expanded_pixel_values_shape" in res.diagnostics
    assert res.report.verdict == EpistemicVerdict.UNSAFE
    assert len(res.report.causes) >= 1


def test_live_qwen25_vl_cached_turn2_image_stale_rope_deltas_caught() -> None:
    """Proves real DynamicCache population + rope_deltas reuse flattening Turn-2 visual lattice."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from pixbind.adapters.qwen25_vl_adapter import run_qwen25_vl_scenario

    res = run_qwen25_vl_scenario("cached_turn2_image_bug")
    assert not res.simulated
    # Prove cache was genuinely populated in Turn 1 and extended in Turn 2!
    assert res.diagnostics["turn1_cache_seq_len"] > 0
    assert res.diagnostics["turn2_cache_seq_len"] > res.diagnostics["turn1_cache_seq_len"]
    assert res.diagnostics["turn1_rope_deltas"] is not None
    assert res.diagnostics["turn2_visual_is_diagonal_1d"] is True
    assert res.report.verdict == EpistemicVerdict.UNSAFE
    assert PixBindCause.MROPE_STALE_ROPE_DELTAS in res.report.causes


def test_synthetic_row0_clone_fault_injection_caught() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from pixbind.adapters.qwen25_vl_adapter import run_qwen25_vl_scenario

    res = run_qwen25_vl_scenario("synthetic_row0_clone")
    assert res.simulated is True
    assert res.report.verdict == EpistemicVerdict.UNSAFE
    assert PixBindCause.SLOT_ROW_CLONED in res.report.causes
