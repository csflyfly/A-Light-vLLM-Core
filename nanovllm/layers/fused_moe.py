import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _count_experts_kernel(
    expert_ids_ptr,
    counts_ptr,
    num_pairs,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < num_pairs
    expert_ids = tl.load(expert_ids_ptr + offsets, mask=mask, other=0)
    tl.atomic_add(counts_ptr + expert_ids, 1, mask=mask)


@triton.jit
def _expert_offsets_kernel(
    counts_ptr,
    offsets_ptr,
    write_offsets_ptr,
    num_experts: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    experts = tl.arange(0, BLOCK_E)
    mask = experts < num_experts
    counts = tl.load(counts_ptr + experts, mask=mask, other=0)
    padded = ((counts + BLOCK_M - 1) // BLOCK_M) * BLOCK_M
    ends = tl.cumsum(padded, axis=0)
    starts = ends - padded
    tl.store(offsets_ptr + experts, starts, mask=mask)
    tl.store(write_offsets_ptr + experts, starts, mask=mask)


@triton.jit
def _assign_pairs_kernel(
    expert_ids_ptr,
    write_offsets_ptr,
    sorted_pair_ids_ptr,
    num_pairs,
    BLOCK: tl.constexpr,
):
    pair_ids = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = pair_ids < num_pairs
    expert_ids = tl.load(expert_ids_ptr + pair_ids, mask=mask, other=0)
    positions = tl.atomic_add(
        write_offsets_ptr + expert_ids,
        1,
        mask=mask,
    )
    tl.store(sorted_pair_ids_ptr + positions, pair_ids, mask=mask)


@triton.jit
def _assign_expert_blocks_kernel(
    counts_ptr,
    offsets_ptr,
    block_expert_ids_ptr,
    max_blocks_per_expert,
    BLOCK_M: tl.constexpr,
):
    expert_id = tl.program_id(0)
    local_block = tl.program_id(1)
    count = tl.load(counts_ptr + expert_id)
    num_blocks = (count + BLOCK_M - 1) // BLOCK_M
    if local_block < num_blocks:
        first_block = tl.load(offsets_ptr + expert_id) // BLOCK_M
        tl.store(block_expert_ids_ptr + first_block + local_block, expert_id)


@triton.jit
def _grouped_expert_gemm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    sorted_pair_ids_ptr,
    block_expert_ids_ptr,
    topk_weights_ptr,
    num_pairs,
    N: tl.constexpr,
    K: tl.constexpr,
    TOP_K: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    INPUT_IS_PAIR: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    block_id = tl.program_id(0)
    n_block = tl.program_id(1)
    expert_id = tl.load(block_expert_ids_ptr + block_id)
    if expert_id < 0:
        return

    pair_offsets = block_id * BLOCK_M + tl.arange(0, BLOCK_M)
    pair_ids = tl.load(sorted_pair_ids_ptr + pair_offsets)
    pair_mask = pair_ids < num_pairs
    input_rows = pair_ids if INPUT_IS_PAIR else pair_ids // TOP_K
    n_offsets = n_block * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offsets < N
    k_offsets = tl.arange(0, BLOCK_K)

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_K):
        current_k = k_start + k_offsets
        a = tl.load(
            a_ptr
            + input_rows[:, None] * stride_am
            + current_k[None, :] * stride_ak,
            mask=pair_mask[:, None] & (current_k[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            b_ptr
            + expert_id * stride_be
            + n_offsets[:, None] * stride_bn
            + current_k[None, :] * stride_bk,
            mask=n_mask[:, None] & (current_k[None, :] < K),
            other=0.0,
        )
        accumulator += tl.dot(a, tl.trans(b))

    if MUL_ROUTED_WEIGHT:
        routed_weights = tl.load(
            topk_weights_ptr + pair_ids,
            mask=pair_mask,
            other=0.0,
        )
        accumulator *= routed_weights[:, None]

    tl.store(
        c_ptr
        + pair_ids[:, None] * stride_cm
        + n_offsets[None, :] * stride_cn,
        accumulator,
        mask=pair_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _silu_and_mul_kernel(
    input_ptr,
    output_ptr,
    num_pairs,
    intermediate_size: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pair_id = tl.program_id(0)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = (pair_id < num_pairs) & (offsets < intermediate_size)
    gate = tl.load(
        input_ptr + pair_id * (2 * intermediate_size) + offsets,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    up = tl.load(
        input_ptr
        + pair_id * (2 * intermediate_size)
        + intermediate_size
        + offsets,
        mask=mask,
        other=0.0,
    )
    output = gate * tl.sigmoid(gate) * up
    tl.store(
        output_ptr + pair_id * intermediate_size + offsets,
        output,
        mask=mask,
    )


@triton.jit
def _reduce_topk_kernel(
    pair_outputs_ptr,
    output_ptr,
    num_tokens,
    hidden_size: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token_id = tl.program_id(0)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = (token_id < num_tokens) & (offsets < hidden_size)
    accumulator = tl.zeros((BLOCK,), dtype=tl.float32)
    for topk_id in range(TOP_K):
        pair_id = token_id * TOP_K + topk_id
        values = tl.load(
            pair_outputs_ptr + pair_id * hidden_size + offsets,
            mask=mask,
            other=0.0,
        )
        accumulator += values
    tl.store(
        output_ptr + token_id * hidden_size + offsets,
        accumulator,
        mask=mask,
    )


class FusedMoEWorkspace:

    def __init__(
        self,
        max_tokens: int,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        block_size: int = 16,
    ):
        self.max_tokens = max_tokens
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size_per_partition
        self.block_size = block_size
        self._device = None
        self._dtype = None

    def ensure(self, device: torch.device, dtype: torch.dtype):
        if self._device == device and self._dtype == dtype:
            return
        max_pairs = self.max_tokens * self.top_k
        max_sorted = max_pairs + self.num_experts * (self.block_size - 1)
        max_blocks = triton.cdiv(max_sorted, self.block_size)
        self.counts = torch.empty(
            self.num_experts, dtype=torch.int32, device=device
        )
        self.offsets = torch.empty_like(self.counts)
        self.write_offsets = torch.empty_like(self.counts)
        self.sorted_pair_ids = torch.empty(
            max_sorted, dtype=torch.int32, device=device
        )
        self.block_expert_ids = torch.empty(
            max_blocks, dtype=torch.int32, device=device
        )
        self.w13_output = torch.empty(
            max_pairs,
            2 * self.intermediate_size,
            dtype=dtype,
            device=device,
        )
        self.activation_output = torch.empty(
            max_pairs,
            self.intermediate_size,
            dtype=dtype,
            device=device,
        )
        self.w2_output = torch.empty(
            max_pairs,
            self.hidden_size,
            dtype=dtype,
            device=device,
        )
        self._device = device
        self._dtype = dtype

    def align(self, topk_ids: torch.Tensor):
        num_pairs = topk_ids.numel()
        if num_pairs > self.max_tokens * self.top_k:
            raise ValueError(
                f"MoE workspace supports at most {self.max_tokens} tokens, "
                f"got {num_pairs // self.top_k}"
            )
        max_sorted = num_pairs + self.num_experts * (self.block_size - 1)
        max_blocks = triton.cdiv(max_sorted, self.block_size)
        max_blocks_per_expert = triton.cdiv(num_pairs, self.block_size)

        self.counts.zero_()
        self.sorted_pair_ids[:max_sorted].fill_(num_pairs)
        self.block_expert_ids[:max_blocks].fill_(-1)
        flat_ids = topk_ids.reshape(-1)
        _count_experts_kernel[(triton.cdiv(num_pairs, 256),)](
            flat_ids,
            self.counts,
            num_pairs,
            BLOCK=256,
        )
        _expert_offsets_kernel[(1,)](
            self.counts,
            self.offsets,
            self.write_offsets,
            num_experts=self.num_experts,
            BLOCK_M=self.block_size,
            BLOCK_E=triton.next_power_of_2(self.num_experts),
        )
        _assign_pairs_kernel[(triton.cdiv(num_pairs, 256),)](
            flat_ids,
            self.write_offsets,
            self.sorted_pair_ids,
            num_pairs,
            BLOCK=256,
        )
        _assign_expert_blocks_kernel[
            (self.num_experts, max_blocks_per_expert)
        ](
            self.counts,
            self.offsets,
            self.block_expert_ids,
            max_blocks_per_expert,
            BLOCK_M=self.block_size,
        )
        return (
            self.sorted_pair_ids[:max_sorted],
            self.block_expert_ids[:max_blocks],
            max_blocks,
        )


class FusedExperts(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        workspace: FusedMoEWorkspace,
    ):
        super().__init__()
        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        if intermediate_size % self.tp_size:
            raise ValueError(
                f"moe_intermediate_size={intermediate_size} must be "
                f"divisible by tensor_parallel_size={self.tp_size}"
            )
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.intermediate_size_per_partition = intermediate_size // self.tp_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.workspace = workspace
        self.w13_weight = nn.Parameter(
            torch.empty(
                num_experts,
                2 * self.intermediate_size_per_partition,
                hidden_size,
            )
        )
        self.w2_weight = nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                self.intermediate_size_per_partition,
            )
        )

    def load_expert_weight(
        self,
        expert_id: int,
        shard_id: str,
        loaded_weight: torch.Tensor,
    ):
        local_size = self.intermediate_size_per_partition
        if shard_id in {"gate", "up"}:
            shard = loaded_weight.narrow(
                0, self.tp_rank * local_size, local_size
            )
            offset = 0 if shard_id == "gate" else local_size
            self.w13_weight.data[expert_id, offset:offset + local_size].copy_(
                shard
            )
            return
        if shard_id == "down":
            shard = loaded_weight.narrow(
                1, self.tp_rank * local_size, local_size
            )
            self.w2_weight.data[expert_id].copy_(shard)
            return
        raise ValueError(f"Unknown expert weight shard: {shard_id}")

    def _grouped_gemm(
        self,
        inputs: torch.Tensor,
        weights: torch.Tensor,
        output: torch.Tensor,
        sorted_pair_ids: torch.Tensor,
        block_expert_ids: torch.Tensor,
        max_blocks: int,
        num_pairs: int,
        input_is_pair: bool,
        topk_weights: torch.Tensor | None = None,
    ):
        output_size = weights.size(1)
        input_size = weights.size(2)
        block_n = 32 if output_size <= 2048 else 64
        _grouped_expert_gemm_kernel[(max_blocks, triton.cdiv(output_size, block_n))](
            inputs,
            weights,
            output,
            sorted_pair_ids,
            block_expert_ids,
            topk_weights if topk_weights is not None else inputs,
            num_pairs,
            N=output_size,
            K=input_size,
            TOP_K=self.top_k,
            stride_am=inputs.stride(0),
            stride_ak=inputs.stride(1),
            stride_be=weights.stride(0),
            stride_bn=weights.stride(1),
            stride_bk=weights.stride(2),
            stride_cm=output.stride(0),
            stride_cn=output.stride(1),
            INPUT_IS_PAIR=input_is_pair,
            MUL_ROUTED_WEIGHT=topk_weights is not None,
            BLOCK_M=self.workspace.block_size,
            BLOCK_N=block_n,
            BLOCK_K=32,
            num_warps=4,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        if not hidden_states.is_cuda:
            raise RuntimeError("FusedExperts requires CUDA")
        hidden_states = hidden_states.contiguous()
        num_tokens = hidden_states.size(0)
        num_pairs = num_tokens * self.top_k
        self.workspace.ensure(hidden_states.device, hidden_states.dtype)
        sorted_ids, block_experts, max_blocks = self.workspace.align(topk_ids)

        w13_output = self.workspace.w13_output[:num_pairs]
        activation_output = self.workspace.activation_output[:num_pairs]
        w2_output = self.workspace.w2_output[:num_pairs]
        self._grouped_gemm(
            hidden_states,
            self.w13_weight,
            w13_output,
            sorted_ids,
            block_experts,
            max_blocks,
            num_pairs,
            input_is_pair=False,
        )
        _silu_and_mul_kernel[
            (
                num_pairs,
                triton.cdiv(self.intermediate_size_per_partition, 128),
            )
        ](
            w13_output,
            activation_output,
            num_pairs,
            intermediate_size=self.intermediate_size_per_partition,
            BLOCK=128,
        )
        self._grouped_gemm(
            activation_output,
            self.w2_weight,
            w2_output,
            sorted_ids,
            block_experts,
            max_blocks,
            num_pairs,
            input_is_pair=True,
            topk_weights=topk_weights.reshape(-1),
        )
        output = torch.empty_like(hidden_states)
        _reduce_topk_kernel[
            (num_tokens, triton.cdiv(self.hidden_size, 128))
        ](
            w2_output,
            output,
            num_tokens,
            hidden_size=self.hidden_size,
            TOP_K=self.top_k,
            BLOCK=128,
        )
        return output


class MoEGate(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        scoring_func: str = "softmax",
        norm_topk_prob: bool = False,
    ):
        super().__init__()
        self.top_k = top_k
        self.scoring_func = scoring_func
        self.norm_topk_prob = norm_topk_prob
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_size))

    def forward(self, hidden_states: torch.Tensor):
        logits = F.linear(hidden_states, self.weight)
        if self.scoring_func != "softmax":
            raise NotImplementedError(
                f"Unsupported MoE scoring function: {self.scoring_func}"
            )
        scores = logits.softmax(dim=-1)
        topk_weights, topk_ids = torch.topk(
            scores,
            k=self.top_k,
            dim=-1,
            sorted=False,
        )
        if self.top_k > 1 and self.norm_topk_prob:
            topk_weights = topk_weights / topk_weights.sum(
                dim=-1, keepdim=True
            ).clamp_min(1e-20)
        return topk_ids, topk_weights
