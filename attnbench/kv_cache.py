"""Explicit cache ownership makes exhaustion, release and fragmentation inspectable."""

import torch


class ContiguousKVCache:
    def __init__(self, heads, max_len, head_dim, dtype=torch.float16, device="cpu"):
        if min(heads, max_len, head_dim) < 1:
            raise ValueError("Cache dimensions must be positive")
        self.k = torch.empty(heads, max_len, head_dim, dtype=dtype, device=device)
        self.v = torch.empty_like(self.k)
        self.length = 0

    def append(self, k, v):
        expected = (self.k.shape[0], self.k.shape[2])
        if self.length >= self.k.shape[1]:
            raise OverflowError("Contiguous cache is full")
        _validate_token(k, v, expected, self.k)
        self.k[:, self.length].copy_(k)
        self.v[:, self.length].copy_(v)
        self.length += 1
        return self.view()

    def view(self):
        return self.k[:, :self.length], self.v[:, :self.length]


def _validate_token(k, v, shape, pool):
    if k.shape != shape or v.shape != shape:
        raise ValueError("A token must have shape [KV heads, head dimension]")
    if any(t.dtype != pool.dtype or t.device != pool.device for t in (k, v)):
        raise ValueError("A token must match the pool dtype and device")


class PagedKVCache:
    def __init__(self, num_blocks, block_size, heads, head_dim,
                 dtype=torch.float16, device="cpu"):
        if min(num_blocks, block_size, heads, head_dim) < 1:
            raise ValueError("Pool dimensions must be positive")
        self.block_size = block_size
        self.k_pool = torch.empty(num_blocks, heads, block_size, head_dim,
                                  dtype=dtype, device=device)
        self.v_pool = torch.empty_like(self.k_pool)
        self.free = list(range(num_blocks - 1, -1, -1))
        self.block_table = {}
        self.lengths = {}

    def append(self, seq_id, k, v):
        _validate_token(k, v, (self.k_pool.shape[1], self.k_pool.shape[3]), self.k_pool)
        length = self.lengths.get(seq_id, 0)
        if length % self.block_size == 0:
            if not self.free:
                # Fail before touching ownership tables or sequence length.
                raise MemoryError("Paged cache has no free blocks")
            self.block_table.setdefault(seq_id, []).append(self.free.pop())
        block = self.block_table[seq_id][-1]
        self.k_pool[block, :, length % self.block_size].copy_(k)
        self.v_pool[block, :, length % self.block_size].copy_(v)
        self.lengths[seq_id] = length + 1

    def gather(self, seq_id):
        if seq_id not in self.lengths:
            raise KeyError(seq_id)
        indices = torch.tensor(self.block_table[seq_id], device=self.k_pool.device)
        h, d = self.k_pool.shape[1], self.k_pool.shape[3]
        length = self.lengths[seq_id]
        # This materializes a contiguous copy for SDPA, not a paged-attention kernel.
        return tuple(pool[indices].permute(1, 0, 2, 3).reshape(h, -1, d)[:, :length]
                     for pool in (self.k_pool, self.v_pool))

    def release(self, seq_id):
        if seq_id not in self.lengths:
            raise KeyError(seq_id)
        self.free.extend(self.block_table.pop(seq_id))
        del self.lengths[seq_id]

    def stats(self):
        return {
            "live_tokens": sum(self.lengths.values()),
            "owned_blocks": sum(map(len, self.block_table.values())),
            "free_blocks": len(self.free),
            "reserved_pool_bytes": 2 * self.k_pool.numel() * self.k_pool.element_size(),
        }
