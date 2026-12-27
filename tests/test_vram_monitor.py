# tests/test_vram_monitor.py
"""Unit tests for VRAM telemetry aggregation (no GPU / nvidia-smi required)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_vmm.engine.vram_monitor import VRAMRecorder, VRAMSnapshot, vram_snapshot


def _snap(used, total=6144, label=""):
    return VRAMSnapshot(
        timestamp=0.0, used_mb=used, total_mb=total,
        free_mb=total - used, gpu_util_pct=0, label=label,
    )


def test_snapshot_used_pct():
    assert _snap(3072, 6144).used_pct == 50.0
    assert _snap(0, 0).used_pct == 0.0  # guard against div-by-zero


def test_recorder_peak_min_delta():
    rec = VRAMRecorder()
    rec.samples.extend([_snap(1000), _snap(1500), _snap(1200)])
    assert rec.peak_usage() == 1500
    assert rec.min_usage() == 1000
    assert rec.delta_range() == 500


def test_recorder_empty_defaults():
    rec = VRAMRecorder()
    assert rec.peak_usage() == 0
    assert rec.min_usage() == 0
    assert rec.delta_range() == 0


def test_marks_included_in_aggregates():
    rec = VRAMRecorder()
    rec.samples.append(_snap(1000))
    rec._marks.append(_snap(2000, label="after branch"))
    assert rec.peak_usage() == 2000
    summary = rec.summary_table()
    assert summary == [
        {"label": "after branch", "used_mb": 2000, "total_mb": 6144,
         "used_pct": "32.6%", "gpu_util": "0%"}
    ]


def test_snapshot_returns_none_without_nvidia_smi(monkeypatch):
    # Force the subprocess call to behave as if nvidia-smi is missing.
    import agentic_vmm.engine.vram_monitor as vm

    def boom(*a, **k):
        raise FileNotFoundError("nvidia-smi not found")

    monkeypatch.setattr(vm.subprocess, "run", boom)
    assert vram_snapshot("x") is None
