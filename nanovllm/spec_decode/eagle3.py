import copy
import json
import os
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn

from nanovllm.engine.batch_buffers import Eagle3BatchBuffers
from nanovllm.engine.cudagraph import (
    CUDAGraphDispatcher,
    GraphKey,
    GraphPhase,
)
from nanovllm.layers.attention import Attention
from nanovllm.layers.embed_head import ParallelLMHead
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import (
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.models.llama import LlamaForCausalLM, LlamaMLP
from nanovllm.spec_decode.config import SpeculativeConfig
from nanovllm.spec_decode.tree import (
    DraftTree,
    build_tree_layout,
    draft_tree_attention_mask,
)
from nanovllm.utils.context import reset_context, set_context
from nanovllm.utils.loader import default_weight_loader, iter_model_weights


@dataclass(frozen=True, slots=True)
class Eagle3InputRow:
    input_ids: torch.Tensor
    positions: torch.Tensor
    hidden_states: torch.Tensor
    pending: tuple[int, torch.Tensor] | None


@dataclass(frozen=True, slots=True)
class Eagle3InputBatch:
    input_ids: torch.Tensor
    positions: torch.Tensor
    hidden_states: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    seq_lens: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int
    slot_mapping: torch.Tensor
    block_tables: torch.Tensor
    active_indices: tuple[int, ...]
    sample_indices: torch.Tensor
    last_positions: tuple[int, ...]


def shift_eagle3_inputs(
    target_input_ids: torch.Tensor,
    target_positions: torch.Tensor,
    target_hidden_states: torch.Tensor,
    next_token_id: torch.Tensor,
    pending: tuple[int, torch.Tensor] | None = None,
    finalize: bool = True,
) -> Eagle3InputRow:
    """Pair token t+1 with the target hidden states produced at token t."""
    num_tokens = target_input_ids.numel()
    if num_tokens == 0:
        raise ValueError("EAGLE-3 input row must contain at least one token")
    if target_positions.numel() != num_tokens:
        raise ValueError("EAGLE-3 token and position counts must match")
    if target_hidden_states.size(0) != num_tokens:
        raise ValueError("EAGLE-3 token and hidden-state counts must match")

    input_parts = []
    position_parts = []
    hidden_parts = []
    if pending is not None:
        pending_position, pending_hidden = pending
        if pending_position + 1 != int(target_positions[0]):
            raise RuntimeError("EAGLE-3 chunked-prefill state is not contiguous")
        input_parts.append(target_input_ids[:1])
        position_parts.append(target_positions.new_tensor([pending_position]))
        hidden_parts.append(pending_hidden.unsqueeze(0))

    if num_tokens > 1:
        input_parts.append(target_input_ids[1:])
        position_parts.append(target_positions[:-1])
        hidden_parts.append(target_hidden_states[:-1])

    next_pending = None
    if finalize:
        input_parts.append(
            next_token_id.reshape(1).to(
                device=target_input_ids.device,
                dtype=target_input_ids.dtype,
            )
        )
        position_parts.append(target_positions[-1:])
        hidden_parts.append(target_hidden_states[-1:])
    else:
        next_pending = (
            int(target_positions[-1]),
            target_hidden_states[-1].detach().clone(),
        )

    if not input_parts:
        return Eagle3InputRow(
            target_input_ids[:0],
            target_positions[:0],
            target_hidden_states[:0],
            next_pending,
        )
    return Eagle3InputRow(
        torch.cat(input_parts),
        torch.cat(position_parts),
        torch.cat(hidden_parts),
        next_pending,
    )


def load_eagle3_config(path: str, target_config, max_model_len: int):
    config_path = os.path.join(path, "config.json")
    if not os.path.isfile(config_path):
        raise ValueError(f"EAGLE-3 checkpoint is missing config.json: {path}")
    with open(config_path, encoding="utf-8") as file:
        raw = json.load(file)

    config = copy.deepcopy(target_config)
    for name, value in raw.items():
        if name not in {"model_type", "architectures"}:
            setattr(config, name, value)
    config.num_hidden_layers = int(raw.get("num_hidden_layers", 1))
    config.draft_vocab_size = int(raw.get("draft_vocab_size", config.vocab_size))

    # The published EAGLE-3 checkpoint uses its own unscaled RoPE. Extend its
    # cache to the engine context length without inheriting Llama-3.1 RoPE.
    config.max_position_embeddings = max(
        int(raw.get("max_position_embeddings", 2048)),
        max_model_len,
    )
    config.rope_theta = float(raw.get("rope_theta", 10000.0))
    config.rope_scaling = raw.get("rope_scaling")
    return config


class Eagle3Attention(nn.Module):

    def __init__(self, config):
        super().__init__()
        tp_size = dist.get_world_size()
        total_num_heads = config.num_attention_heads
        total_num_kv_heads = config.num_key_value_heads
        if total_num_heads % tp_size or total_num_kv_heads % tp_size:
            raise ValueError("EAGLE-3 attention heads must be divisible by TP size")
        self.num_heads = total_num_heads // tp_size
        self.num_kv_heads = total_num_kv_heads // tp_size
        self.head_dim = getattr(
            config,
            "head_dim",
            config.hidden_size // total_num_heads,
        )
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size * 2,
            self.head_dim,
            total_num_heads,
            total_num_kv_heads,
            bias=False,
        )
        self.o_proj = RowParallelLinear(
            total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
        )
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=config.max_position_embeddings,
            base=config.rope_theta,
            rope_scaling=config.rope_scaling,
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            self.num_kv_heads,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split(
            [self.q_size, self.kv_size, self.kv_size],
            dim=-1,
        )
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        q, k = self.rotary_emb(positions, q, k)
        output = self.attn(q, k, v)
        return self.o_proj(output.flatten(1, -1))


class Eagle3DraftLayer(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.self_attn = Eagle3Attention(config)
        self.mlp = LlamaMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            mlp_bias=False,
        )
        self.hidden_norm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.input_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )

    def forward(
        self,
        input_embeds: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        attention_input = torch.cat(
            (
                self.input_layernorm(input_embeds),
                self.hidden_norm(hidden_states),
            ),
            dim=-1,
        )
        hidden_states = self.self_attn(positions, attention_input)
        hidden_states, residual = self.post_attention_layernorm(
            hidden_states,
            residual,
        )
        hidden_states = self.mlp(hidden_states)
        return hidden_states + residual


class Eagle3DraftModel(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(self, config, target_model):
        super().__init__()
        if not isinstance(target_model, LlamaForCausalLM):
            raise ValueError("EAGLE-3 currently supports only Llama target models")
        if config.num_hidden_layers != 1:
            raise ValueError("This EAGLE-3 adapter currently supports one draft layer")

        self.config = config
        self.fc = ReplicatedLinear(config.hidden_size * 3, config.hidden_size)
        self.layers = nn.ModuleList([Eagle3DraftLayer(config)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = ParallelLMHead(
            config.draft_vocab_size,
            config.hidden_size,
        )
        self.register_buffer(
            "d2t",
            torch.empty(config.draft_vocab_size, dtype=torch.int64),
        )
        self.register_buffer(
            "t2d",
            torch.empty(config.vocab_size, dtype=torch.bool),
        )
        object.__setattr__(self, "embed_tokens", target_model.model.embed_tokens)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        input_embeds = self.embed_tokens(input_ids)
        if hidden_states.size(-1) == self.config.hidden_size * 3:
            hidden_states = self.fc(hidden_states)
        elif hidden_states.size(-1) != self.config.hidden_size:
            raise ValueError(
                "EAGLE-3 hidden states must have width H or 3H, got "
                f"{hidden_states.size(-1)}"
            )
        return self.layers[0](input_embeds, positions, hidden_states)


class Eagle3Proposer(nn.Module):
    """EAGLE-3-only proposer with its own draft model and KV cache."""

    def __init__(
        self,
        config: SpeculativeConfig,
        target_config,
        target_model,
        block_size: int,
        max_model_len: int,
        max_num_seqs: int = 1,
        enforce_eager: bool = False,
    ):
        super().__init__()
        self.spec_config = config
        self.config = load_eagle3_config(
            config.model,
            target_config,
            max_model_len,
        )
        if self.config.hidden_size != target_config.hidden_size:
            raise ValueError("EAGLE-3 and target hidden_size must match")
        if self.config.vocab_size != target_config.vocab_size:
            raise ValueError("EAGLE-3 and target vocab_size must match")
        self.block_size = block_size
        self.max_model_len = max_model_len
        self.max_num_seqs = max_num_seqs
        self.enforce_eager = enforce_eager
        self.model = Eagle3DraftModel(self.config, target_model)
        self.lm_head = self.model.lm_head
        self.load_checkpoint(config.model)
        self.kv_cache = None
        self.pending_prefill_rows: dict[int, tuple[int, torch.Tensor]] = {}
        self.target_hidden_state_layer_ids = (
            target_model.model.enable_eagle3_aux_hidden_states()
        )
        self.cudagraph_dispatcher = None
        self.cudagraph_buffers = None
        self.cudagraphs: dict[GraphKey, torch.cuda.CUDAGraph] = {}
        self.graph_pool = None

    @property
    def num_layers(self) -> int:
        return len(self.model.layers)

    def block_bytes(self, dtype: torch.dtype) -> int:
        tp_size = dist.get_world_size()
        num_kv_heads = self.config.num_key_value_heads // tp_size
        head_dim = getattr(
            self.config,
            "head_dim",
            self.config.hidden_size // self.config.num_attention_heads,
        )
        return (
            2
            * self.num_layers
            * self.block_size
            * num_kv_heads
            * head_dim
            * dtype.itemsize
        )

    def allocate_kv_cache(self, num_blocks: int):
        tp_size = dist.get_world_size()
        num_kv_heads = self.config.num_key_value_heads // tp_size
        head_dim = getattr(
            self.config,
            "head_dim",
            self.config.hidden_size // self.config.num_attention_heads,
        )
        parameter = next(self.model.parameters())
        self.kv_cache = torch.empty(
            2,
            self.num_layers,
            num_blocks,
            self.block_size,
            num_kv_heads,
            head_dim,
            dtype=parameter.dtype,
            device=parameter.device,
        )
        for layer_id, layer in enumerate(self.model.layers):
            layer.self_attn.attn.k_cache = self.kv_cache[0, layer_id]
            layer.self_attn.attn.v_cache = self.kv_cache[1, layer_id]

    def initialize_cudagraph_runtime(
        self,
        dispatcher: CUDAGraphDispatcher,
        max_num_blocks: int,
    ):
        parameter = next(self.model.parameters())
        self.cudagraph_dispatcher = dispatcher
        self.cudagraph_buffers = Eagle3BatchBuffers(
            max_num_seqs=dispatcher.capture_sizes[-1],
            max_speculative_tokens=self.spec_config.num_speculative_tokens,
            max_num_blocks=max_num_blocks,
            hidden_size=self.config.hidden_size,
            dtype=parameter.dtype,
            device=parameter.device,
        )

    @torch.inference_mode()
    def capture_cudagraphs(self, graph_pool):
        if self.enforce_eager or self.cudagraph_buffers is None:
            return
        self.graph_pool = graph_pool
        keys = [
            self.cudagraph_dispatcher.make_key(
                GraphPhase.DRAFT_DECODE,
                padded_num_seqs=batch_size,
                query_len=1,
            )
            for batch_size in self.cudagraph_dispatcher.capture_sizes
        ]
        keys.extend(
            self.cudagraph_dispatcher.make_key(
                GraphPhase.DRAFT_FIRST_PASS,
                padded_num_seqs=1,
                query_len=num_tokens,
                padded_num_tokens=num_tokens,
            )
            for num_tokens in range(
                1, self.spec_config.num_speculative_tokens + 2
            )
        )
        for key in sorted(
            keys,
            key=lambda graph_key: graph_key.padded_num_tokens,
            reverse=True,
        ):
            if key.phase == GraphPhase.DRAFT_DECODE:
                self._capture_decode_graph(key)
            else:
                self._capture_first_pass_graph(key)

    def _capture_decode_graph(self, key: GraphKey):
        buffers = self.cudagraph_buffers
        buffers.prepare_decode_capture(key.padded_num_seqs)
        set_context(
            False,
            cu_seqlens_q=buffers.decode_cu_seqlens_q[
                : key.padded_num_seqs + 1
            ],
            seq_lens=buffers.decode_context_lens[: key.padded_num_seqs],
            max_seqlen_q=1,
            max_seqlen_k=self.max_model_len,
            slot_mapping=buffers.decode_slots[: key.padded_num_seqs],
            block_tables=buffers.block_tables[: key.padded_num_seqs],
        )
        for _ in range(2):
            output = self.model(
                buffers.decode_input_ids[: key.padded_num_seqs],
                buffers.decode_positions[: key.padded_num_seqs],
                buffers.decode_hidden_inputs[: key.padded_num_seqs],
            )
            buffers.decode_outputs[: key.padded_num_seqs].copy_(output)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, self.graph_pool):
            output = self.model(
                buffers.decode_input_ids[: key.padded_num_seqs],
                buffers.decode_positions[: key.padded_num_seqs],
                buffers.decode_hidden_inputs[: key.padded_num_seqs],
            )
            buffers.decode_outputs[: key.padded_num_seqs].copy_(output)
        if self.graph_pool is None:
            self.graph_pool = graph.pool()
        self.cudagraphs[key] = graph
        self.cudagraph_dispatcher.register(key)
        torch.cuda.synchronize()
        reset_context()

    def _capture_first_pass_graph(self, key: GraphKey):
        buffers = self.cudagraph_buffers
        num_tokens = key.padded_num_tokens
        buffers.prepare_first_pass_capture(num_tokens)
        set_context(
            True,
            cu_seqlens_q=buffers.first_cu_q,
            cu_seqlens_k=buffers.first_cu_k,
            seq_lens=buffers.first_seq_lens,
            max_seqlen_q=num_tokens,
            max_seqlen_k=self.max_model_len,
            slot_mapping=buffers.first_slots[:num_tokens],
            block_tables=buffers.block_tables[:1],
        )
        for _ in range(2):
            output = self.model(
                buffers.first_input_ids[:num_tokens],
                buffers.first_positions[:num_tokens],
                buffers.first_hidden_inputs[:num_tokens],
            )
            buffers.first_outputs[:num_tokens].copy_(output)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, self.graph_pool):
            output = self.model(
                buffers.first_input_ids[:num_tokens],
                buffers.first_positions[:num_tokens],
                buffers.first_hidden_inputs[:num_tokens],
            )
            buffers.first_outputs[:num_tokens].copy_(output)
        if self.graph_pool is None:
            self.graph_pool = graph.pool()
        self.cudagraphs[key] = graph
        self.cudagraph_dispatcher.register(key)
        torch.cuda.synchronize()
        reset_context()

    def load_checkpoint(self, path: str):
        params = dict(self.model.named_parameters())
        buffers = {
            name: value
            for name, value in self.model.named_buffers()
            if name in {"d2t", "t2d"}
        }
        loaded = set()
        weights = list(iter_model_weights(path))
        if not weights:
            raise ValueError(f"No EAGLE-3 checkpoint weights found in {path}")

        for raw_name, loaded_weight in weights:
            name = raw_name
            for prefix in ("draft_model.", "model."):
                if name.startswith(prefix):
                    name = name[len(prefix):]
            if name.startswith("midlayer."):
                name = "layers.0." + name[len("midlayer."):]

            if name in buffers:
                buffers[name].copy_(loaded_weight)
                loaded.add(name)
                continue

            for weight_name, (
                packed_name,
                shard_id,
            ) in self.model.packed_modules_mapping.items():
                if weight_name not in name:
                    continue
                param_name = name.replace(weight_name, packed_name)
                if param_name not in params:
                    break
                params[param_name].weight_loader(
                    params[param_name],
                    loaded_weight,
                    shard_id,
                )
                loaded.add(param_name)
                break
            else:
                if name not in params:
                    continue
                loader = getattr(
                    params[name],
                    "weight_loader",
                    default_weight_loader,
                )
                loader(params[name], loaded_weight)
                loaded.add(name)

        required = set(params) | set(buffers)
        missing = required - loaded
        if missing:
            raise ValueError(
                "EAGLE-3 checkpoint is incompatible; missing weights: "
                + ", ".join(sorted(missing)[:8])
            )

    def _block_tables(self, seqs, seq_indices):
        max_blocks = max(len(seqs[index].block_table) for index in seq_indices)
        tables = [
            seqs[index].block_table
            + [-1] * (max_blocks - len(seqs[index].block_table))
            for index in seq_indices
        ]
        return torch.tensor(
            tables,
            dtype=torch.int32,
            device=next(self.model.parameters()).device,
        )

    def _prepare_first_pass(
        self,
        seqs,
        target_input_ids: torch.Tensor,
        target_positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        next_token_ids: torch.Tensor,
        query_lens: list[int],
        selected_offsets: list[int],
    ) -> Eagle3InputBatch | None:
        if not (
            len(seqs)
            == len(query_lens)
            == len(selected_offsets)
            == next_token_ids.numel()
        ):
            raise ValueError("EAGLE-3 batch metadata sizes must match")
        num_target_tokens = sum(query_lens)
        if (
            target_input_ids.numel() != num_target_tokens
            or target_positions.numel() != num_target_tokens
            or target_hidden_states.size(0) != num_target_tokens
        ):
            raise ValueError("EAGLE-3 target tensors do not match query lengths")

        active_indices = tuple(
            index
            for index, seq in enumerate(seqs)
            if seq.allow_model_speculation
        )
        active_index_set = set(active_indices)
        query_starts = [0]
        for query_len in query_lens:
            query_starts.append(query_starts[-1] + query_len)

        input_rows = []
        position_rows = []
        hidden_rows = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        seq_lens = []
        slot_mapping = []
        processed_indices = []
        sample_indices = []
        last_positions = []

        for index, seq in enumerate(seqs):
            selected = selected_offsets[index]
            if not 0 <= selected < query_lens[index]:
                raise ValueError("EAGLE-3 selected offset is outside its query")
            start = query_starts[index]
            end = start + selected + 1
            current_ids = target_input_ids[start:end]
            current_positions = target_positions[start:end]
            current_hidden = target_hidden_states[start:end]

            first_position = int(current_positions[0])
            if first_position == 0:
                self.pending_prefill_rows.pop(seq.seq_id, None)
            pending = self.pending_prefill_rows.pop(seq.seq_id, None)
            if pending is None and seq.is_prefill and first_position > 0:
                raise RuntimeError(
                    "EAGLE-3 is missing a chunked-prefill boundary row"
                )

            prefill_is_complete = (
                seq.num_cached_tokens + seq.num_scheduled_tokens
                == seq.num_tokens
            )
            finalize = (
                index in active_index_set
                or not seq.is_prefill
                or prefill_is_complete
            )
            row = shift_eagle3_inputs(
                current_ids,
                current_positions,
                current_hidden,
                next_token_ids[index],
                pending,
                finalize,
            )
            if row.pending is not None:
                self.pending_prefill_rows[seq.seq_id] = row.pending
            if row.input_ids.numel() == 0:
                continue

            processed_indices.append(index)
            input_rows.append(row.input_ids)
            position_rows.append(row.positions)
            hidden_rows.append(row.hidden_states)
            row_len = row.input_ids.numel()
            sequence_len = int(row.positions[-1]) + 1
            cu_seqlens_q.append(cu_seqlens_q[-1] + row_len)
            cu_seqlens_k.append(cu_seqlens_k[-1] + sequence_len)
            seq_lens.append(sequence_len)
            if index in active_index_set:
                sample_indices.append(cu_seqlens_q[-1] - 1)
                last_positions.append(sequence_len - 1)
            for position in row.positions.tolist():
                block_id = seq.block_table[position // self.block_size]
                slot_mapping.append(
                    block_id * self.block_size + position % self.block_size
                )

        if not processed_indices:
            return None
        if len(sample_indices) != len(active_indices):
            raise RuntimeError(
                "EAGLE-3 failed to prepare one sample row per active request"
            )

        device = target_input_ids.device
        query_lengths = [
            cu_seqlens_q[index + 1] - cu_seqlens_q[index]
            for index in range(len(processed_indices))
        ]
        key_lengths = [
            cu_seqlens_k[index + 1] - cu_seqlens_k[index]
            for index in range(len(processed_indices))
        ]
        return Eagle3InputBatch(
            input_ids=torch.cat(input_rows),
            positions=torch.cat(position_rows),
            hidden_states=torch.cat(hidden_rows),
            cu_seqlens_q=torch.tensor(
                cu_seqlens_q, dtype=torch.int32, device=device
            ),
            cu_seqlens_k=torch.tensor(
                cu_seqlens_k, dtype=torch.int32, device=device
            ),
            seq_lens=torch.tensor(
                seq_lens, dtype=torch.int32, device=device
            ),
            max_seqlen_q=max(query_lengths),
            max_seqlen_k=max(key_lengths),
            slot_mapping=torch.tensor(
                slot_mapping, dtype=torch.int32, device=device
            ),
            block_tables=self._block_tables(seqs, processed_indices),
            active_indices=active_indices,
            sample_indices=torch.tensor(
                sample_indices, dtype=torch.int64, device=device
            ),
            last_positions=tuple(last_positions),
        )

    def _draft_logits(self, hidden_states: torch.Tensor):
        return self.lm_head.compute_logits(self.model.norm(hidden_states))

    def _map_to_target_vocab(self, draft_token_ids: torch.Tensor):
        return draft_token_ids + self.model.d2t[draft_token_ids]

    def _sample(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self._draft_logits(hidden_states)
        if dist.get_rank() == 0:
            token_ids = self._map_to_target_vocab(logits.argmax(dim=-1))
        else:
            token_ids = torch.empty(
                hidden_states.size(0),
                dtype=torch.int64,
                device=hidden_states.device,
            )
        if dist.get_world_size() > 1:
            dist.broadcast(token_ids, src=0)
        return token_ids

    def _topk(self, hidden_states: torch.Tensor, k: int) -> torch.Tensor:
        logits = self._draft_logits(hidden_states)
        if dist.get_rank() == 0:
            token_ids = self._map_to_target_vocab(
                logits.topk(k, dim=-1).indices
            )
        else:
            token_ids = torch.empty(
                (hidden_states.size(0), k),
                dtype=torch.int64,
                device=hidden_states.device,
            )
        if dist.get_world_size() > 1:
            dist.broadcast(token_ids, src=0)
        return token_ids

    def _tree_slot(self, seq, logical_position):
        block_id = seq.block_table[logical_position // self.block_size]
        return block_id * self.block_size + logical_position % self.block_size

    def _generate_tree(
        self,
        seqs,
        active_indices,
        root_states,
        last_positions,
    ):
        if len(active_indices) != 1:
            raise ValueError("EAGLE-3 tree drafting requires batch size 1")
        layout = build_tree_layout(self.spec_config.num_speculative_tokens)
        seq_index = active_indices[0]
        seq = seqs[seq_index]
        root_state = root_states[0]
        prefix_len = last_positions[0] + 1
        node_states = [None] * len(layout.paths)
        node_tokens = [0] * len(layout.paths)
        block_tables = self._block_tables(seqs, active_indices)
        max_depth = max(layout.depths)

        for depth in range(1, max_depth + 1):
            node_indices = [
                index
                for index, node_depth in enumerate(layout.depths)
                if node_depth == depth
            ]
            parent_states = torch.stack(
                [
                    root_state
                    if layout.parent_indices[index] < 0
                    else node_states[layout.parent_indices[index]]
                    for index in node_indices
                ]
            )
            max_k = max(
                layout.branch_ranks[index] for index in node_indices
            ) + 1
            topk = self._topk(parent_states, max_k)
            tokens = torch.stack(
                [
                    topk[row, layout.branch_ranks[index]]
                    for row, index in enumerate(node_indices)
                ]
            )
            for row, index in enumerate(node_indices):
                node_tokens[index] = int(tokens[row].item())
            if depth == max_depth:
                continue

            positions = torch.full(
                (len(node_indices),),
                last_positions[0] + depth,
                dtype=torch.int64,
                device=tokens.device,
            )
            slots = torch.tensor(
                [
                    self._tree_slot(seq, prefix_len + index)
                    for index in node_indices
                ],
                dtype=torch.int32,
                device=tokens.device,
            )
            mask = draft_tree_attention_mask(
                prefix_len, node_indices, layout.parent_indices
            ).to(tokens.device)
            set_context(
                True,
                slot_mapping=slots,
                block_tables=block_tables,
                tree_attn_mask=mask,
            )
            states = self.model(tokens, positions, parent_states)
            for row, index in enumerate(node_indices):
                node_states[index] = states[row]

        reset_context()
        trees = [None] * len(seqs)
        if dist.get_rank() == 0:
            trees[seq_index] = DraftTree(
                node_tokens,
                list(layout.parent_indices),
                list(layout.depths),
            )
            return trees
        return None

    def _generate_chain(
        self,
        seqs,
        batch: Eagle3InputBatch,
        state: torch.Tensor,
        drafts: list[list[int]],
    ) -> list[list[int]] | None:
        draft_steps = [self._sample(state)]

        for step in range(1, self.spec_config.num_speculative_tokens):
            state = self._run_decode_model(
                seqs,
                batch.active_indices,
                draft_steps[-1],
                state,
                batch.last_positions,
                step,
            )
            draft_steps.append(self._sample(state))

        reset_context()
        if dist.get_rank() != 0:
            return None
        active_drafts = torch.stack(draft_steps, dim=1).tolist()
        for index, token_list in zip(batch.active_indices, active_drafts):
            drafts[index] = token_list
        return drafts

    def _run_first_pass_model(self, batch: Eagle3InputBatch):
        can_use_runtime = (
            self.cudagraph_buffers is not None
            and batch.cu_seqlens_q.numel() == 2
            and batch.block_tables.size(0) == 1
            and batch.input_ids.numel()
            <= self.cudagraph_buffers.max_first_pass_tokens
        )
        if can_use_runtime:
            num_tokens = batch.input_ids.numel()
            decision = self.cudagraph_dispatcher.dispatch_exact(
                GraphPhase.DRAFT_FIRST_PASS,
                num_tokens=num_tokens,
                num_seqs=1,
                query_len=num_tokens,
            )
            self.cudagraph_buffers.prepare_first_pass(batch)
            set_context(
                True,
                cu_seqlens_q=self.cudagraph_buffers.first_cu_q,
                cu_seqlens_k=self.cudagraph_buffers.first_cu_k,
                seq_lens=self.cudagraph_buffers.first_seq_lens,
                max_seqlen_q=num_tokens,
                max_seqlen_k=self.max_model_len,
                slot_mapping=self.cudagraph_buffers.first_slots[:num_tokens],
                block_tables=self.cudagraph_buffers.block_tables[:1],
            )
            if decision.use_cudagraph:
                self.cudagraphs[decision.key].replay()
                return self.cudagraph_buffers.first_outputs[:num_tokens]
            return self.model(
                self.cudagraph_buffers.first_input_ids[:num_tokens],
                self.cudagraph_buffers.first_positions[:num_tokens],
                self.cudagraph_buffers.first_hidden_inputs[:num_tokens],
            )

        set_context(
            True,
            cu_seqlens_q=batch.cu_seqlens_q,
            cu_seqlens_k=batch.cu_seqlens_k,
            seq_lens=batch.seq_lens,
            max_seqlen_q=batch.max_seqlen_q,
            max_seqlen_k=batch.max_seqlen_k,
            slot_mapping=batch.slot_mapping,
            block_tables=batch.block_tables,
        )
        return self.model(
            batch.input_ids,
            batch.positions,
            batch.hidden_states,
        )

    def _run_decode_model(
        self,
        seqs,
        active_indices,
        token_ids,
        hidden_states,
        last_positions,
        step,
    ):
        if self.cudagraph_buffers is None:
            positions = torch.tensor(
                [position + step for position in last_positions],
                dtype=torch.int64,
                device=hidden_states.device,
            )
            slots = []
            for active_offset, index in enumerate(active_indices):
                position = last_positions[active_offset] + step
                seq = seqs[index]
                block_id = seq.block_table[position // self.block_size]
                slots.append(
                    block_id * self.block_size + position % self.block_size
                )
            slot_mapping = torch.tensor(
                slots, dtype=torch.int32, device=hidden_states.device
            )
            set_context(
                False,
                cu_seqlens_q=torch.arange(
                    positions.numel() + 1,
                    dtype=torch.int32,
                    device=positions.device,
                ),
                seq_lens=(positions + 1).to(torch.int32),
                max_seqlen_q=1,
                max_seqlen_k=max(last_positions) + step + 1,
                slot_mapping=slot_mapping,
                block_tables=self._block_tables(seqs, active_indices),
            )
            return self.model(token_ids, positions, hidden_states)

        decision = self.cudagraph_dispatcher.dispatch_uniform(
            GraphPhase.DRAFT_DECODE,
            num_seqs=len(active_indices),
            query_len=1,
        )
        buffers = self.cudagraph_buffers
        buffers.prepare_decode(
            seqs,
            active_indices,
            token_ids,
            hidden_states,
            last_positions,
            step,
            padded_num_seqs=decision.padded_num_seqs,
            block_size=self.block_size,
        )
        set_context(
            False,
            cu_seqlens_q=buffers.decode_cu_seqlens_q[
                : decision.padded_num_seqs + 1
            ],
            seq_lens=buffers.decode_context_lens[
                : decision.padded_num_seqs
            ],
            max_seqlen_q=1,
            max_seqlen_k=self.max_model_len,
            slot_mapping=buffers.decode_slots[: decision.padded_num_seqs],
            block_tables=buffers.block_tables[: decision.padded_num_seqs],
        )
        if decision.use_cudagraph:
            self.cudagraphs[decision.key].replay()
            return buffers.decode_outputs[: len(active_indices)]
        return self.model(
            buffers.decode_input_ids[: len(active_indices)],
            buffers.decode_positions[: len(active_indices)],
            buffers.decode_hidden_inputs[: len(active_indices)],
        )

    @torch.inference_mode()
    def propose(
        self,
        seqs,
        target_input_ids: torch.Tensor,
        target_positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        next_token_ids: torch.Tensor,
        query_lens: list[int],
        selected_offsets: list[int],
    ) -> list[list[int]] | None:
        drafts = [[] for _ in seqs]
        batch = self._prepare_first_pass(
            seqs,
            target_input_ids,
            target_positions,
            target_hidden_states,
            next_token_ids,
            query_lens,
            selected_offsets,
        )
        if batch is None:
            reset_context()
            return drafts if dist.get_rank() == 0 else None

        reset_context()
        hidden_states = self._run_first_pass_model(batch)
        if not batch.active_indices:
            reset_context()
            return drafts if dist.get_rank() == 0 else None

        state = hidden_states[batch.sample_indices]
        if self.spec_config.uses_tree:
            return self._generate_tree(
                seqs,
                list(batch.active_indices),
                state,
                list(batch.last_positions),
            )
        return self._generate_chain(seqs, batch, state, drafts)
