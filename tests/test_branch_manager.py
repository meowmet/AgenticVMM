# tests/test_branch_manager.py
"""
Unit tests for BranchManager's seq-id allocation, dropping and LRU eviction.

BranchManager -> kv_ops -> llama_cpp at import time, so these tests skip when
llama-cpp-python is not installed. The C-level seq_copy / seq_rm calls are
monkeypatched to no-ops, so no model or GPU is needed when llama_cpp exists.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

pytest.importorskip("llama_cpp", reason="llama-cpp-python not installed")

from agentic_vmm.branch import manager as mgr  # noqa: E402
from agentic_vmm.branch.manager import BranchManager, BranchManagerError  # noqa: E402


class FakeEngine:
    def __init__(self, n_seq_max=3):
        self._n = n_seq_max

    def n_seq_max(self):
        return self._n


@pytest.fixture
def manager(monkeypatch):
    # Neutralize the C-layer so allocation/bookkeeping can be tested in isolation.
    monkeypatch.setattr(mgr, "seq_copy", lambda *a, **k: None)
    monkeypatch.setattr(mgr, "seq_rm", lambda *a, **k: None)
    return BranchManager(FakeEngine(n_seq_max=3))


def test_init_reserves_root_seq_zero(manager):
    status = manager.slot_status()
    assert status["used_seq_ids"] == [0]
    assert status["free_seq_ids"] == [1, 2]
    assert manager.active_node().seq_id == 0


def test_create_branch_allocates_fresh_seq(manager):
    root_id = manager.active_node_id
    b1 = manager.create_branch(root_id)
    assert b1.seq_id == 1
    assert manager.active_node_id == b1.node_id
    assert manager.slot_status()["free_seq_ids"] == [2]


def test_slots_exhausted_without_free_pinned(manager):
    root_id = manager.active_node_id
    manager.create_branch(root_id)  # seq 1
    manager.create_branch(root_id)  # seq 2 -> pool empty
    manager.pin(manager.active_node_id)
    # active + pinned leave nothing to evict
    manager.checkout(root_id)
    manager.pin(manager.tree.children_of(root_id)[0].node_id)
    with pytest.raises(BranchManagerError):
        manager.create_branch(root_id)


def test_drop_frees_the_seq_id(manager):
    root_id = manager.active_node_id
    b1 = manager.create_branch(root_id)
    manager.checkout(root_id)  # can't drop active node
    manager.drop(b1.node_id)
    assert 1 in manager.slot_status()["free_seq_ids"]


def test_cannot_drop_root_or_active(manager):
    root_id = manager.active_node_id
    with pytest.raises(BranchManagerError):
        manager.drop(root_id)  # root
    b1 = manager.create_branch(root_id)
    with pytest.raises(BranchManagerError):
        manager.drop(b1.node_id)  # currently active


def test_unpin_root_rejected(manager):
    with pytest.raises(BranchManagerError):
        manager.unpin(manager.active_node_id)  # root is seq 0


def test_lru_eviction_reuses_slot(manager):
    root_id = manager.active_node_id
    b1 = manager.create_branch(root_id)  # seq 1, newest access
    b2 = manager.create_branch(root_id)  # seq 2, pool now empty
    # make b1 the least-recently-used, keep b2 active
    manager.checkout(b1.node_id)
    manager.checkout(b2.node_id)
    # pool empty -> next create must evict the LRU passive branch (b1)
    b3 = manager.create_branch(root_id)
    assert b3.seq_id in (1, 2)
    assert b1.node_id not in manager.tree
