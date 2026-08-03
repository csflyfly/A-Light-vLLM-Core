from dataclasses import dataclass
import torch


@dataclass(slots=True)
class Context:
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    seq_lens: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None
    logits_indices: torch.Tensor | None = None
    tree_attn_mask: torch.Tensor | None = None

_CONTEXT = Context()


def get_context():
    return _CONTEXT


def set_context(
    is_prefill,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    max_seqlen_q=0,
    max_seqlen_k=0,
    slot_mapping=None,
    context_lens=None,
    block_tables=None,
    logits_indices=None,
    tree_attn_mask=None,
    seq_lens=None,
):
    global _CONTEXT
    if seq_lens is None:
        seq_lens = context_lens
    elif context_lens is not None and context_lens is not seq_lens:
        raise ValueError("context_lens and seq_lens cannot disagree")
    _CONTEXT = Context(
        is_prefill=is_prefill,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seq_lens=seq_lens,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        slot_mapping=slot_mapping,
        context_lens=seq_lens,
        block_tables=block_tables,
        logits_indices=logits_indices,
        tree_attn_mask=tree_attn_mask,
    )


def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
