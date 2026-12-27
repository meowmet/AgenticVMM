# tests/test_branch_node.py
"""Unit tests for BranchNode (pure data, no llama.cpp dependency)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_vmm.branch.node import BranchNode


def test_new_nodes_get_unique_ids():
    a = BranchNode(seq_id=0)
    b = BranchNode(seq_id=0)
    assert a.node_id != b.node_id
    assert len(a.node_id) == 36  # uuid4 string form


def test_root_detection():
    root = BranchNode(seq_id=0, parent_id=None)
    child = BranchNode(seq_id=1, parent_id=root.node_id)
    assert root.is_root() is True
    assert child.is_root() is False


def test_turn_text_renders_user_and_assistant():
    node = BranchNode(seq_id=0, prompt_text="hi", generated_text="hello")
    assert node.turn_text() == "User: hi\nAssistant: hello"


def test_turn_text_empty_node_is_blank():
    assert BranchNode(seq_id=0).turn_text() == ""


def test_turn_text_prompt_only():
    assert BranchNode(seq_id=0, prompt_text="q").turn_text() == "User: q"


def test_defaults():
    node = BranchNode(seq_id=3)
    assert node.kv_pos == 0
    assert node.is_pinned is False
    assert node.metadata == {}
    assert node.last_accessed_at > 0


def test_repr_is_short_and_safe_for_root():
    node = BranchNode(seq_id=7, parent_id=None)
    r = repr(node)
    assert "seq_id=7" in r
    assert "parent=None" in r
