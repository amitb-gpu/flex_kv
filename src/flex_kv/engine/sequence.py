"""Sequence state and logical block table management."""

from enum import Enum
from typing import List, Dict, Optional


class SequenceStatus(Enum):
    WAITING = "WAITING"
    RUNNING = "RUNNING"
    FINISHED = "FINISHED"


class Sequence:
    """Represents an active request and its logical KV cache state."""

    def __init__(
        self,
        seq_id: int,
        prompt_token_ids: List[int],
        max_tokens: int = 128,
        block_size: int = 16,
    ):
        self.seq_id = seq_id
        self.prompt_token_ids = list(prompt_token_ids)
        self.output_token_ids: List[int] = []
        self.max_tokens = max_tokens
        self.block_size = block_size

        self.logical_block_table: List[int] = []
        self.block_tiers: Dict[int, str] = {}
        self.status = SequenceStatus.WAITING

    @property
    def total_tokens(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def num_blocks(self) -> int:
        return (self.total_tokens + self.block_size - 1) // self.block_size

    def append_token(self, token_id: int) -> None:
        self.output_token_ids.append(token_id)
        if len(self.output_token_ids) >= self.max_tokens:
            self.status = SequenceStatus.FINISHED

    def add_block(self, physical_block_id: int, tier: str = "hot") -> None:
        self.logical_block_table.append(physical_block_id)
        logical_idx = len(self.logical_block_table) - 1
        self.block_tiers[logical_idx] = tier

    def mark_block_cold(self, logical_idx: int, cold_physical_id: int) -> None:
        self.logical_block_table[logical_idx] = cold_physical_id
        self.block_tiers[logical_idx] = "cold"

    def is_finished(self) -> bool:
        return self.status == SequenceStatus.FINISHED
