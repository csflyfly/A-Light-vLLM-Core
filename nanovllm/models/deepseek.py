import re

import torch
from torch import nn
import torch.distributed as dist
from transformers.configuration_utils import PretrainedConfig

from nanovllm.layers.embed_head import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from nanovllm.layers.fused_moe import (
    FusedExperts,
    FusedMoEWorkspace,
    MoEGate,
)
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from nanovllm.layers.activation import SiluAndMul
from nanovllm.models.llama import LlamaAttention


class DeepseekConfig(PretrainedConfig):
    model_type = "deepseek"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=102400,
        hidden_size=4096,
        intermediate_size=11008,
        moe_intermediate_size=1408,
        num_hidden_layers=30,
        num_attention_heads=32,
        num_key_value_heads=32,
        n_shared_experts=None,
        n_routed_experts=None,
        num_experts_per_tok=None,
        moe_layer_freq=1,
        first_k_dense_replace=0,
        norm_topk_prob=False,
        scoring_func="softmax",
        hidden_act="silu",
        max_position_embeddings=2048,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        rope_scaling=None,
        attention_bias=False,
        attention_dropout=0.0,
        tie_word_embeddings=False,
        bos_token_id=100000,
        eos_token_id=100001,
        pad_token_id=None,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.n_shared_experts = n_shared_experts
        self.n_routed_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_layer_freq = moe_layer_freq
        self.first_k_dense_replace = first_k_dense_replace
        self.norm_topk_prob = norm_topk_prob
        self.scoring_func = scoring_func
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


class DeepseekMLP(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        reduce_results: bool = True,
    ):
        super().__init__()
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported DeepSeek activation: {hidden_act}"
            )
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            reduce_results=reduce_results,
        )
        self.act_fn = SiluAndMul()

    def forward(self, hidden_states: torch.Tensor):
        return self.down_proj(self.act_fn(self.gate_up_proj(hidden_states)))


class DeepseekMoE(nn.Module):

    def __init__(
        self,
        config: DeepseekConfig,
        workspace: FusedMoEWorkspace,
        chunk_size: int,
    ):
        super().__init__()
        self.tp_size = dist.get_world_size()
        self.chunk_size = chunk_size
        self.gate = MoEGate(
            hidden_size=config.hidden_size,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            scoring_func=config.scoring_func,
            norm_topk_prob=config.norm_topk_prob,
        )
        self.experts = FusedExperts(
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            workspace=workspace,
        )
        self.shared_experts = None
        if config.n_shared_experts is not None:
            self.shared_experts = DeepseekMLP(
                hidden_size=config.hidden_size,
                intermediate_size=(
                    config.moe_intermediate_size
                    * config.n_shared_experts
                ),
                hidden_act=config.hidden_act,
                reduce_results=False,
            )

    def forward(self, hidden_states: torch.Tensor):
        original_shape = hidden_states.shape
        hidden_states = hidden_states.view(-1, original_shape[-1])
        routed_output = torch.empty_like(hidden_states)
        for start in range(0, hidden_states.size(0), self.chunk_size):
            end = min(start + self.chunk_size, hidden_states.size(0))
            chunk = hidden_states[start:end]
            topk_ids, topk_weights = self.gate(chunk)
            routed_output[start:end].copy_(
                self.experts(chunk, topk_ids, topk_weights)
            )

        if self.shared_experts is not None:
            routed_output.add_(self.shared_experts(hidden_states))
        if self.tp_size > 1:
            dist.all_reduce(routed_output)
        return routed_output.view(original_shape)


class DeepseekDecoderLayer(nn.Module):

    def __init__(
        self,
        config: DeepseekConfig,
        layer_idx: int,
        workspace: FusedMoEWorkspace,
        chunk_size: int,
    ):
        super().__init__()
        self.self_attn = LlamaAttention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            qkv_bias=config.attention_bias,
            o_bias=config.attention_bias,
            rope_theta=config.rope_theta,
            rope_scaling=config.rope_scaling,
        )
        is_moe_layer = (
            config.n_routed_experts is not None
            and layer_idx >= config.first_k_dense_replace
            and layer_idx % config.moe_layer_freq == 0
        )
        if is_moe_layer:
            self.mlp = DeepseekMoE(config, workspace, chunk_size)
        else:
            self.mlp = DeepseekMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
            )
        self.input_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ):
        if residual is None:
            hidden_states, residual = (
                self.input_layernorm(hidden_states),
                hidden_states,
            )
        else:
            hidden_states, residual = self.input_layernorm(
                hidden_states, residual
            )
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(
            hidden_states, residual
        )
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class DeepseekModel(nn.Module):

    def __init__(
        self,
        config: DeepseekConfig,
        max_num_batched_tokens: int,
        moe_chunk_size: int,
    ):
        super().__init__()
        tp_size = dist.get_world_size()
        if config.moe_intermediate_size % tp_size:
            raise ValueError(
                "DeepSeek MoE intermediate size must be divisible by TP size"
            )
        chunk_size = min(max_num_batched_tokens, moe_chunk_size)
        workspace = FusedMoEWorkspace(
            max_tokens=chunk_size,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size_per_partition=(
                config.moe_intermediate_size // tp_size
            ),
        )
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size
        )
        self.layers = nn.ModuleList(
            [
                DeepseekDecoderLayer(
                    config,
                    layer_idx,
                    workspace,
                    chunk_size,
                )
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ):
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(
                positions, hidden_states, residual
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class DeepseekForCausalLM(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }
    _expert_weight_pattern = re.compile(
        r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\."
        r"(gate_proj|up_proj|down_proj)\.weight$"
    )

    def __init__(
        self,
        config: DeepseekConfig,
        max_num_batched_tokens: int = 4096,
        moe_chunk_size: int = 1024,
    ):
        super().__init__()
        self.config = config
        self.model = DeepseekModel(
            config,
            max_num_batched_tokens=max_num_batched_tokens,
            moe_chunk_size=moe_chunk_size,
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size, config.hidden_size
        )
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ):
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states: torch.Tensor):
        return self.lm_head(hidden_states)

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        loaded_expert_weights = set()
        for weight_name, loaded_weight in weights:
            if weight_name.endswith("rotary_emb.inv_freq"):
                continue
            match = self._expert_weight_pattern.match(weight_name)
            if match:
                layer_idx = int(match.group(1))
                expert_id = int(match.group(2))
                shard_name = match.group(3).removesuffix("_proj")
                moe = self.model.layers[layer_idx].mlp
                if not isinstance(moe, DeepseekMoE):
                    raise ValueError(
                        f"Expert weight targets non-MoE layer: {weight_name}"
                    )
                moe.experts.load_expert_weight(
                    expert_id,
                    shard_name,
                    loaded_weight,
                )
                loaded_expert_weights.add(
                    (layer_idx, expert_id, shard_name)
                )
                continue

            for source_name, (packed_name, shard_id) in (
                self.packed_modules_mapping.items()
            ):
                if source_name not in weight_name:
                    continue
                param_name = weight_name.replace(
                    source_name, packed_name
                )
                param = params[param_name]
                param.weight_loader(param, loaded_weight, shard_id)
                break
            else:
                param = params[weight_name]
                weight_loader = getattr(param, "weight_loader", None)
                if weight_loader is None:
                    param.data.copy_(loaded_weight)
                else:
                    weight_loader(param, loaded_weight)

        expected_expert_weights = {
            (layer_idx, expert_id, shard_name)
            for layer_idx, layer in enumerate(self.model.layers)
            if isinstance(layer.mlp, DeepseekMoE)
            for expert_id in range(self.config.n_routed_experts)
            for shard_name in ("gate", "up", "down")
        }
        missing = expected_expert_weights - loaded_expert_weights
        if missing:
            sample = sorted(missing)[:5]
            raise ValueError(
                f"Missing {len(missing)} DeepSeek expert weights; "
                f"examples: {sample}"
            )
