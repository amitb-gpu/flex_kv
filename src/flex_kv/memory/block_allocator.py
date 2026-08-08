"""Physical Block Allocator for Paged KV Cache."""

from typing import List, Dict
from collections import deque


class BlockAllocator:
    """Tracks physical memory blocks for non-contiguous VRAM allocation.

    Attributes:
        num_blocks (int): Total physical blocks available in the pool.
        block_size (int): Number of tokens contained in a single block.
        free_blocks (deque): Queue of unallocated block IDs.
        ref_counts (Dict[int, int]): Map of block_id -> active reference count.
    """

    def __init__(self, num_blocks: int, block_size: int = 16):
        if num_blocks <= 0:
            raise ValueError("num_blocks must be greater than 0")
        if block_size <= 0:
            raise ValueError("block_size must be greater than 0")

        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks: deque[int] = deque(range(num_blocks))
        self.ref_counts: Dict[int, int] = {}

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    @property
    def num_allocated_blocks(self) -> int:
        return self.num_blocks - self.num_free_blocks

    def allocate(self) -> int:
        """Allocates a single free physical block.

        Returns:
            int: The allocated block ID.
        Raises:
            MemoryError: If no free blocks remain.
        """
        if not self.free_blocks:
            raise MemoryError("Out of KV Cache memory: no free blocks available.")
        
        block_id = self.free_blocks.popleft()
        self.ref_counts[block_id] = 1
        return block_id

    def allocate_batch(self, count: int) -> List[int]:
        """Allocates multiple free physical blocks at once."""
        if count > self.num_free_blocks:
            raise MemoryError(
                f"Cannot allocate {count} blocks. Only {self.num_free_blocks} available."
            )
        return [self.allocate() for _ in range(count)]

    def ref_block(self, block_id: int) -> None:
        """Increments the reference count for a block (e.g., prefix caching or CoW)."""
        if block_id not in self.ref_counts:
            raise ValueError(f"Block ID {block_id} is not currently allocated.")
        self.ref_counts[block_id] += 1

    def free(self, block_id: int) -> bool:
        """Decrements block reference count and frees it when ref count reaches 0.

        Returns:
            bool: True if the physical block was returned to the free pool, False otherwise.
        """
        if block_id not in self.ref_counts:
            raise ValueError(f"Block ID {block_id} is not currently allocated.")

        self.ref_counts[block_id] -= 1
        if self.ref_counts[block_id] == 0:
            del self.ref_counts[block_id]
            self.free_blocks.append(block_id)
            return True
        return False

    def free_batch(self, block_ids: List[int]) -> None:
        """Frees a list of physical blocks."""
        for block_id in block_ids:
            self.free(block_id)

    def get_ref_count(self, block_id: int) -> int:
        return self.ref_counts.get(block_id, 0)
