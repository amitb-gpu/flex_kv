"""Radix Tree implementation for Prompt Prefix Caching."""

import time
from typing import List, Dict, Tuple, Optional


class RadixNode:
    """Node in the Radix Tree representing a cached sequence of token blocks."""

    def __init__(self, tokens: List[int], block_ids: List[int]):
        self.tokens = list(tokens)
        self.block_ids = list(block_ids)
        self.children: Dict[int, RadixNode] = {}
        self.last_accessed = time.time()

    def is_leaf(self) -> bool:
        return len(self.children) == 0


class RadixTree:
    """Radix Tree for matching and caching reusable prompt prefixes across requests."""

    def __init__(self, block_size: int = 16):
        self.block_size = block_size
        self.root = RadixNode(tokens=[], block_ids=[])

    def match_prefix(self, tokens: List[int]) -> Tuple[List[int], List[int]]:
        curr = self.root
        curr.last_accessed = time.time()

        matched_blocks: List[int] = []
        idx = 0
        n = len(tokens)

        while idx < n:
            first_token = tokens[idx]
            if first_token not in curr.children:
                break

            child = curr.children[first_token]
            node_tokens = child.tokens
            match_len = 0

            while (
                idx + match_len < n
                and match_len < len(node_tokens)
                and tokens[idx + match_len] == node_tokens[match_len]
            ):
                match_len += 1

            if match_len == len(node_tokens):
                child.last_accessed = time.time()
                matched_blocks.extend(child.block_ids)
                idx += match_len
                curr = child
            else:
                break

        remaining_tokens = tokens[idx:]
        return matched_blocks, remaining_tokens

    def insert(self, tokens: List[int], block_ids: List[int]) -> None:
        if not tokens or not block_ids:
            return

        curr = self.root
        curr.last_accessed = time.time()

        num_full_blocks = min(len(tokens) // self.block_size, len(block_ids))
        idx = 0

        for b_idx in range(num_full_blocks):
            block_tokens = tokens[idx : idx + self.block_size]
            phys_id = block_ids[b_idx]
            first_token = block_tokens[0]

            if first_token in curr.children:
                child = curr.children[first_token]
                if child.tokens == block_tokens:
                    child.last_accessed = time.time()
                    curr = child
                else:
                    new_child = RadixNode(tokens=block_tokens, block_ids=[phys_id])
                    curr.children[first_token] = new_child
                    curr = new_child
            else:
                new_child = RadixNode(tokens=block_tokens, block_ids=[phys_id])
                curr.children[first_token] = new_child
                curr = new_child

            idx += self.block_size
