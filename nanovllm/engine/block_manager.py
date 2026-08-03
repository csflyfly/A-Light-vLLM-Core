from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence

from nanovllm.utils.logger import init_logger
log = init_logger(__name__)

class Block:

    def __init__(self, block_id):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        log.debug("block 大小：%r", block_size)
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        # hash -> block_id，存储已经分配了的 block 和其 hash 映射
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        # 如果命中了 prefix
        if prefix != -1:
            # 将命中的 prefix 转化为8为整数，小端存储喂给哈希器
            # 这样做实现了前缀哈希，是 prefix caching 的基础
            h.update(prefix.to_bytes(8, "little"))
        # 把 token 列表喂给哈希器
        h.update(np.array(token_ids).tobytes())
        # 返回哈希值
        return h.intdigest()

    def _allocate_block(self) -> int:
        # 从空闲队列左端去一个 block
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        # 确认没有被使用过
        assert block.ref_count == 0
        # 清理旧缓存
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    # 返回 num_cached_blocks 已经缓存了的 block 数目
    def can_allocate(self, seq: Sequence) -> int:
        h = -1
        num_cached_blocks = 0
        num_new_blocks = seq.num_blocks
        for i in range(seq.num_blocks - 1):
            # 取出第 i 块 block 对应的 token_ids
            token_ids = seq.block(i)
            # 获取这块 token_ids 对应的 hash 值
            h = self.compute_hash(token_ids, h)
            # 如果在 hash_to_block_id 中能够找到这段 token_ids 的 hash 映射，说明前缀命中
            block_id = self.hash_to_block_id.get(h, -1)
            # 如果前缀命中或者对应 block 存放的 token_ids 与现在的 token_ids 不相等，则跳出循环
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break
            # 前缀没命中，分配 block
            num_cached_blocks += 1
            if block_id in self.used_block_ids:
                num_new_blocks -= 1
        # 判断空闲的 block 数目是否小于新 block 数，如果小于则不能再分配 block 了
        if len(self.free_block_ids) < num_new_blocks:
            return -1
        return num_cached_blocks

    def can_allocate_fresh(self, seq: Sequence) -> int:
        """Check allocation without reusing prefix-cache blocks."""
        return 0 if len(self.free_block_ids) >= seq.num_blocks else -1

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        assert not seq.block_table
        h = -1
        # 对于已经命中前缀的 block
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            # 第 i 个 block 对应的哈希值
            h = self.compute_hash(token_ids, h)
            # block_id
            block_id = self.hash_to_block_id[h]
            # 取出第 block_id 个 block
            block = self.blocks[block_id]
            # 如果 block 已经被使用过，ref++
            if block_id in self.used_block_ids:
                block.ref_count += 1
            else:
                block.ref_count = 1
                # 从空闲的 block 中分配第 block_id 个 block到 used_block中
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            # 往这个 Sequence 中的页表中添加这个 block
            seq.block_table.append(block_id)
        # 对于没有命中前缀缓存的 block，进行实际分配
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())
        seq.num_cached_tokens = num_cached_blocks * self.block_size

    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        return self.can_append_tokens(seq, 1)

    def may_append(self, seq: Sequence):
        self.may_append_tokens(seq, 1)

    def _num_append_blocks(self, seq: Sequence, num_tokens: int) -> int:
        required_tokens = seq.num_cached_tokens + num_tokens
        required_blocks = (required_tokens + self.block_size - 1) // self.block_size
        return max(0, required_blocks - len(seq.block_table))

    def can_append_tokens(self, seq: Sequence, num_tokens: int) -> bool:
        return len(self.free_block_ids) >= self._num_append_blocks(seq, num_tokens)

    def may_append_tokens(self, seq: Sequence, num_tokens: int):
        for _ in range(self._num_append_blocks(seq, num_tokens)):
            seq.block_table.append(self._allocate_block())

    def trim_to_cached_tokens(self, seq: Sequence):
        required_blocks = (
            seq.num_cached_tokens + self.block_size - 1
        ) // self.block_size
        while len(seq.block_table) > required_blocks:
            block_id = seq.block_table.pop()
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)

    def hash_blocks(self, seq: Sequence):
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end: return
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id
