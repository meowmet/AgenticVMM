# tests/test_kv_ops.py
"""
Unit tests for the defensive KV-sequence wrappers.

kv_ops imports the compiled ``llama_cpp`` bindings at module load, so these
tests are skipped automatically when llama-cpp-python is not installed
(e.g. CPU-only CI without the C library). The C call itself is monkeypatched,
so a GGUF model and GPU are NOT required when llama_cpp is present.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

pytest.importorskip("llama_cpp", reason="llama-cpp-python not installed")

from agentic_vmm.engine import kv_ops  # noqa: E402
from agentic_vmm.engine.kv_ops import KVSequenceError, seq_copy  # noqa: E402


class FakeEngine:
    def __init__(self, n_seq_max=4, mem=object()):
        self._n = n_seq_max
        self.mem = mem

    def n_seq_max(self):
        return self._n


def test_n_seq_max_one_is_rejected():
    with pytest.raises(KVSequenceError):
        seq_copy(FakeEngine(n_seq_max=1), 0, 1)


@pytest.mark.parametrize("src,dst", [(-1, 1), (0, 4), (0, 99), (4, 0)])
def test_out_of_range_rejected(src, dst):
    with pytest.raises(KVSequenceError):
        seq_copy(FakeEngine(n_seq_max=4), src, dst)


def test_same_src_dst_rejected():
    with pytest.raises(KVSequenceError):
        seq_copy(FakeEngine(), 1, 1)


def test_missing_mem_rejected():
    with pytest.raises(KVSequenceError):
        seq_copy(FakeEngine(mem=None), 0, 1)


def test_valid_copy_invokes_c_layer_once(monkeypatch):
    calls = []
    monkeypatch.setattr(
        kv_ops.llama_cpp_lib,
        "llama_memory_seq_cp",
        lambda mem, s, d, p0, p1: calls.append((s, d, p0, p1)),
    )
    seq_copy(FakeEngine(n_seq_max=4), src_seq_id=0, dst_seq_id=2)
    assert calls == [(0, 2, -1, -1)]
