import torch
from torch import nn
import torch.nn.functional as F
import triton
import triton.language as tl

from nanovllm.layers.vllm_flash_attention import (
    vllm_flash_attn_varlen_func,
)
from nanovllm.utils.context import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1: return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def _tree_attention(self, q, k_cache, v_cache, context):
        if context.block_tables is None or context.block_tables.size(0) != 1:
            raise ValueError("EAGLE tree attention currently requires batch size 1")
        mask = context.tree_attn_mask
        key_len = mask.size(1)
        logical = torch.arange(key_len, device=q.device)
        block_size = k_cache.size(1)
        block_ids = context.block_tables[0, logical // block_size].long()
        offsets = logical % block_size
        keys = k_cache[block_ids, offsets]
        values = v_cache[block_ids, offsets]
        output = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            keys.transpose(0, 1).unsqueeze(0),
            values.transpose(0, 1).unsqueeze(0),
            attn_mask=mask[None, None],
            dropout_p=0.0,
            is_causal=False,
            scale=self.scale,
            enable_gqa=self.num_heads != self.num_kv_heads,
        )
        return output.squeeze(0).transpose(0, 1)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if context.tree_attn_mask is not None:
            o = self._tree_attention(q, k_cache, v_cache, context)
        else:
            paged = context.block_tables is not None
            if context.cu_seqlens_q is None:
                raise ValueError("FlashAttention requires cu_seqlens_q")
            if paged and context.seq_lens is None:
                raise ValueError("Paged FlashAttention requires seq_lens")
            if not paged and context.cu_seqlens_k is None:
                raise ValueError("Non-paged FlashAttention requires cu_seqlens_k")
            if context.max_seqlen_q <= 0 or context.max_seqlen_k <= 0:
                raise ValueError("FlashAttention sequence bounds must be positive")
            o = vllm_flash_attn_varlen_func(
                q=q,
                k=k_cache if paged else k,
                v=v_cache if paged else v,
                cu_seqlens_q=context.cu_seqlens_q,
                cu_seqlens_k=None if paged else context.cu_seqlens_k,
                seqused_k=context.seq_lens if paged else None,
                max_seqlen_q=context.max_seqlen_q,
                max_seqlen_k=context.max_seqlen_k,
                softmax_scale=self.scale,
                causal=True,
                block_table=context.block_tables,
                fa_version=2,
            )
        return o
