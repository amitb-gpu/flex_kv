"""Unit tests for RadixTree prefix caching."""

import pytest
from flex_kv.memory.radix_tree import RadixTree


def test_radix_tree_basic_match():
    tree = RadixTree(block_size=16)

    prompt_a = list(range(32))
    blocks_a = [10, 11]
    tree.insert(prompt_a, blocks_a)

    matched_blocks, remaining = tree.match_prefix(prompt_a)
    assert matched_blocks == [10, 11]
    assert remaining == []

    prompt_b = list(range(48))
    matched_blocks, remaining = tree.match_prefix(prompt_b)
    assert matched_blocks == [10, 11]
    assert remaining == list(range(32, 48))


def test_radix_tree_no_match():
    tree = RadixTree(block_size=16)

    prompt_a = list(range(16))
    tree.insert(prompt_a, [5])

    prompt_c = [999] + list(range(15))
    matched_blocks, remaining = tree.match_prefix(prompt_c)
    assert matched_blocks == []
    assert remaining == prompt_c
