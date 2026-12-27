# tests/test_branch_tree.py
"""Unit tests for BranchTree (pure bookkeeping, no llama.cpp dependency)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_vmm.branch.node import BranchNode
from agentic_vmm.branch.tree import BranchTree, BranchTreeError


def _tree_with_root():
    tree = BranchTree()
    root = BranchNode(seq_id=0, parent_id=None, prompt_text="root")
    tree.add_node(root)
    return tree, root


def test_empty_tree():
    tree = BranchTree()
    assert tree.is_empty() is True
    assert len(tree) == 0
    assert tree.render_ascii() == "(empty tree)"
    with pytest.raises(BranchTreeError):
        tree.root()


def test_add_root_and_children():
    tree, root = _tree_with_root()
    c1 = tree.add_node(BranchNode(seq_id=1, parent_id=root.node_id))
    c2 = tree.add_node(BranchNode(seq_id=2, parent_id=root.node_id))
    assert tree.root().node_id == root.node_id
    assert len(tree) == 3
    kids = tree.children_of(root.node_id)
    assert [k.node_id for k in kids] == [c1.node_id, c2.node_id]  # insertion order


def test_second_root_rejected():
    tree, _ = _tree_with_root()
    with pytest.raises(BranchTreeError):
        tree.add_node(BranchNode(seq_id=9, parent_id=None))


def test_unknown_parent_rejected():
    tree, _ = _tree_with_root()
    with pytest.raises(BranchTreeError):
        tree.add_node(BranchNode(seq_id=1, parent_id="does-not-exist"))


def test_duplicate_node_id_rejected():
    tree, root = _tree_with_root()
    dup = BranchNode(seq_id=1, parent_id=root.node_id)
    tree.add_node(dup)
    with pytest.raises(BranchTreeError):
        tree.add_node(dup)


def test_get_history_root_first():
    tree, root = _tree_with_root()
    a = tree.add_node(BranchNode(seq_id=1, parent_id=root.node_id, prompt_text="a"))
    b = tree.add_node(BranchNode(seq_id=1, parent_id=a.node_id, prompt_text="b"))
    history = tree.get_history(b.node_id)
    assert [n.node_id for n in history] == [root.node_id, a.node_id, b.node_id]


def test_remove_subtree_removes_descendants_and_unlinks_parent():
    tree, root = _tree_with_root()
    a = tree.add_node(BranchNode(seq_id=1, parent_id=root.node_id))
    b = tree.add_node(BranchNode(seq_id=2, parent_id=a.node_id))
    c = tree.add_node(BranchNode(seq_id=3, parent_id=a.node_id))
    sibling = tree.add_node(BranchNode(seq_id=4, parent_id=root.node_id))

    removed = tree.remove_subtree(a.node_id)
    removed_ids = {n.node_id for n in removed}
    assert removed_ids == {a.node_id, b.node_id, c.node_id}
    assert a.node_id not in tree
    assert b.node_id not in tree
    # sibling survives and root's child list no longer references a
    assert sibling.node_id in tree
    assert [k.node_id for k in tree.children_of(root.node_id)] == [sibling.node_id]
    assert len(tree) == 2


def test_remove_root_empties_tree():
    tree, root = _tree_with_root()
    tree.add_node(BranchNode(seq_id=1, parent_id=root.node_id))
    tree.remove_subtree(root.node_id)
    assert tree.is_empty() is True


def test_contains_and_iter():
    tree, root = _tree_with_root()
    a = tree.add_node(BranchNode(seq_id=1, parent_id=root.node_id))
    assert root.node_id in tree
    assert a.node_id in tree
    assert {n.node_id for n in tree} == {root.node_id, a.node_id}


def test_render_ascii_marks_head_and_shows_branch_glyph():
    tree, root = _tree_with_root()
    a = tree.add_node(BranchNode(seq_id=1, parent_id=root.node_id, prompt_text="left"))
    tree.add_node(BranchNode(seq_id=2, parent_id=root.node_id, prompt_text="right"))
    out = tree.render_ascii(active_node_id=a.node_id)
    assert "[HEAD]" in out
    assert root.node_id[:8] in out
    # root has two children -> fork glyph
    assert "┬" in out


def test_unknown_lookups_raise():
    tree, _ = _tree_with_root()
    for call in (
        lambda: tree.get("x"),
        lambda: tree.children_of("x"),
        lambda: tree.get_history("x"),
        lambda: tree.remove_subtree("x"),
    ):
        with pytest.raises(BranchTreeError):
            call()
