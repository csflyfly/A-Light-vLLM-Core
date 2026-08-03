import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.batch_buffers import TargetBatchBuffers
from nanovllm.engine.cudagraph import (
    CUDAGraphDispatcher,
    GraphDecision,
    GraphKey,
    GraphPhase,
    MAX_CUDAGRAPH_TOKENS,
)
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.models.llama import LlamaForCausalLM
from nanovllm.models.deepseek import DeepseekForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.layers.vllm_flash_attention import validate_vllm_flash_attn
from nanovllm.spec_decode.eagle3 import Eagle3Proposer
from nanovllm.spec_decode.metadata import SpecDecodeMetadata
from nanovllm.spec_decode.output import ModelRunnerOutput
from nanovllm.spec_decode.tree import accept_greedy_tree, tree_attention_mask
from nanovllm.utils.context import set_context, reset_context
from nanovllm.utils.loader import load_model
from nanovllm.utils.logger import init_logger

MODEL_REGISTRY = {
    "Qwen3ForCausalLM": Qwen3ForCausalLM,
    "LlamaForCausalLM": LlamaForCausalLM,
    "DeepseekForCausalLM": DeepseekForCausalLM,
}

log = init_logger(__name__)

# ModelRunner 的作用就是把 Seqence 翻译成张量喂给模型然后返回 token id
class ModelRunner:
    # rank 表示进程编号
    def __init__(
        self,
        config: Config,
        rank: int,
        event: Event | list[Event],
        dist_init_method: str,
        shm_name: str,
    ):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        # 总共几个进程并行
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event
        self.shm_name = shm_name

        # 初始化多进程通信组，绑定GPU
        log.info("Initializing nccl group...")
        dist.init_process_group(
            backend="nccl",
            init_method=dist_init_method,
            world_size=self.world_size,
            rank=rank,
        )
        log.debug("Finish nccl group! word_size = %r, rank = %r", self.world_size, self.rank)
        torch.cuda.set_device(rank)
        validate_vllm_flash_attn(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(config.model_dtype)
        torch.set_default_device("cuda")

        # self.model = Qwen3ForCausalLM(hf_config)
        # 从 hugging face 中读取模型的架构名称，如果不在 nano vllm 的 registry 注册表里就报错
        arch = hf_config.architectures[0]
        if arch not in MODEL_REGISTRY:
            raise ValueError(f"Unsupported architecture: {arch}. Supported: {list(MODEL_REGISTRY)}")
        model_cls = MODEL_REGISTRY[arch]
        self.model = model_cls(hf_config)
        log.debug("Model: %r", arch)
        log.info("loading weights...")
        load_model(self.model, config.model)
        log.info("loading finish✅")

        self.spec_proposer = None
        self.uses_eagle3 = config.speculative_config is not None
        if config.speculative_config is not None:
            self.spec_proposer = Eagle3Proposer(
                config.speculative_config,
                hf_config,
                self.model,
                self.block_size,
                config.max_model_len,
                max_num_seqs=config.max_num_seqs,
                enforce_eager=config.enforce_eager,
            )

        self.sampler = Sampler()

        log.info("正在 warmup...")
        self.warmup_model()
        log.info("warmup 完成✅")

        log.info("正在分配 KV Cache...")
        self.allocate_kv_cache()
        log.info("KV Cache 分配完成✅")

        self.initialize_cudagraph_runtime()
        if not self.enforce_eager:
            self.capture_cudagraph()
            if self.spec_proposer is not None:
                self.spec_proposer.capture_cudagraphs(self.graph_pool)
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(
                    name=self.shm_name,
                    create=True,
                    size=2**20,
                )
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name=self.shm_name)
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def synchronize(self):
        torch.cuda.synchronize()

    def reset_peak_memory_stats(self):
        torch.cuda.reset_peak_memory_stats()

    def get_peak_memory_bytes(self) -> int | None:
        peak = torch.tensor(
            torch.cuda.max_memory_allocated(),
            dtype=torch.int64,
            device="cuda",
        )
        if self.world_size > 1:
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        return int(peak.item()) if self.rank == 0 else None

    def get_cudagraph_stats(self):
        return self.cudagraph_dispatcher.stats()

    def reset_cudagraph_stats(self):
        self.cudagraph_dispatcher.reset_stats()

    def warmup_model(self):
        # 使用最大的模型输入长度预先运行一次推理
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        # 将每一个 seqence 的本轮调度设置到最大 seq_len
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, is_prefill=True, propose_drafts=False)
        torch.cuda.empty_cache()

    # 分配 KV Cache
    def allocate_kv_cache(self):
        log.info("开始分配 KV Cache...")
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        block_bytes = (
            2
            * hf_config.num_hidden_layers
            * self.block_size
            * num_kv_heads
            * head_dim
            * config.model_dtype.itemsize
        )
        if self.spec_proposer is not None:
            block_bytes += self.spec_proposer.block_bytes(
                config.model_dtype
            )
        log.debug("block 大小：%r", block_bytes)
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        log.debug("block 数目：%r", config.num_kvcache_blocks)
        assert config.num_kvcache_blocks > 0
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1
        if self.spec_proposer is not None:
            self.spec_proposer.allocate_kv_cache(config.num_kvcache_blocks)

    def initialize_cudagraph_runtime(self):
        config = self.config
        hf_config = config.hf_config
        max_graph_num_seqs = min(config.max_num_seqs, 512)
        max_query_len = 1
        if config.speculative_config is not None:
            max_query_len += config.speculative_config.num_speculative_tokens
        max_num_blocks = (
            config.max_model_len + self.block_size - 1
        ) // self.block_size
        parameter = next(self.model.parameters())
        self.cudagraph_dispatcher = CUDAGraphDispatcher(
            max_graph_num_seqs,
            enabled=not self.enforce_eager,
        )
        self.target_buffers = TargetBatchBuffers(
            max_num_seqs=max_graph_num_seqs,
            max_query_len=max_query_len,
            max_num_blocks=max_num_blocks,
            hidden_size=hf_config.hidden_size,
            aux_hidden_size=(
                hf_config.hidden_size * 3 if self.uses_eagle3 else 0
            ),
            dtype=parameter.dtype,
            device=parameter.device,
        )
        self.graphs: dict[GraphKey, torch.cuda.CUDAGraph] = {}
        self.graph_pool = None
        self._spec_metadata_cache = {}
        if self.spec_proposer is not None:
            self.spec_proposer.initialize_cudagraph_runtime(
                self.cudagraph_dispatcher,
                max_num_blocks,
            )

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        """
        for warmup
        input_ids: num_seqs * seq_len * [0]
        positions: [0, 1 ... seq_len, 0, 1 ...]
        cu_seqlens_q: [0, seq_len, 2 * seq_len, ... , num_seqs * seq_len]
        cu_seqlens_k: [0, seq_len, 2 * seq_len, ... , num_seqs * seq_len]
        seq_lens: num_seqs * [seq_len]
        """
        input_ids = []        # 打平后所有要计算的 token id
        positions = []        # 每个 token 的位置编号（给位置编码用）
        cu_seqlens_q = [0]    # Q 的累积长度（varlen 边界）
        cu_seqlens_k = [0]    # K 的累积长度
        seq_lens = []          # 每条序列的实际 K 长度（paged KV 使用）
        max_seqlen_q = 0      # 单条序列里最大的 Q 长度（kernel 要用）
        max_seqlen_k = 0      # 单条序列里最大的 K 长度
        slot_mapping = []     # 每个新 token 的 KV 要写到缓存的哪个物理槽位
        block_tables = None   # 序列的页表，只有 prefix cache 时才需要

        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            seq_lens.append(seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)

            if not seq.block_table:    # warmup
                continue

            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            # 告诉新 token 的 K/V 应该写到物理缓存的第几个槽位
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))

        # 如果 k 的总长大于 Q 的总长，说明存在被缓存的前缀
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        # 全部转为 tensor
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        seq_lens = torch.tensor(
            seq_lens, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)

        logits_indices = cu_seqlens_q[1:] - 1
        set_context(
            True,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seq_lens=seq_lens,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            slot_mapping=slot_mapping,
            block_tables=block_tables,
            logits_indices=logits_indices,
        )
        return input_ids, positions

    def prepare_speculative_decode(
        self,
        seqs: list[Sequence],
        max_seqlen_k_override: int | None = None,
    ):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        seq_lens = []
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []

        for seq in seqs:
            start = seq.num_cached_tokens
            tokens = [seq.last_token] + seq.spec_token_ids
            seqlen_q = len(tokens)
            end = start + seqlen_q

            input_ids.extend(tokens)
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + end)
            seq_lens.append(end)
            max_seqlen_q = max(max_seqlen_q, seqlen_q)
            max_seqlen_k = max(max_seqlen_k, end)

            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for block_index in range(start_block, end_block):
                block_start = seq.block_table[block_index] * self.block_size
                slot_start = block_start
                if block_index == start_block:
                    slot_start += start % self.block_size
                slot_end = block_start + self.block_size
                if block_index == end_block - 1:
                    slot_end = block_start + end - block_index * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))

        input_ids = torch.tensor(
            input_ids, dtype=torch.int64, pin_memory=True
        ).cuda(non_blocking=True)
        positions = torch.tensor(
            positions, dtype=torch.int64, pin_memory=True
        ).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(
            cu_seqlens_q, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(
            cu_seqlens_k, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        seq_lens = torch.tensor(
            seq_lens, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        slot_mapping = torch.tensor(
            slot_mapping, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(
            True,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seq_lens=seq_lens,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k_override or max_seqlen_k,
            slot_mapping=slot_mapping,
            block_tables=block_tables,
        )
        return input_ids, positions

    def _logical_slot(self, seq, position):
        block_id = seq.block_table[position // self.block_size]
        return block_id * self.block_size + position % self.block_size

    def prepare_tree_decode(self, seq: Sequence):
        if seq.spec_tree is None:
            raise ValueError("Sequence has no speculative tree")
        tree = seq.spec_tree
        prefix_len = seq.num_cached_tokens
        tokens = [seq.last_token] + tree.token_ids
        positions = [prefix_len] + [prefix_len + depth for depth in tree.depths]
        slots = [
            self._logical_slot(seq, prefix_len + offset)
            for offset in range(len(tokens))
        ]
        input_ids = torch.tensor(
            tokens, dtype=torch.int64, pin_memory=True
        ).cuda(non_blocking=True)
        positions = torch.tensor(
            positions, dtype=torch.int64, pin_memory=True
        ).cuda(non_blocking=True)
        slot_mapping = torch.tensor(
            slots, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables([seq])
        mask = tree_attention_mask(prefix_len, tree.parent_indices).cuda(
            non_blocking=True
        )
        set_context(
            True,
            slot_mapping=slot_mapping,
            block_tables=block_tables,
            tree_attn_mask=mask,
        )
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        decision = self.cudagraph_dispatcher.dispatch_uniform(
            GraphPhase.TARGET_DECODE,
            num_seqs=len(seqs),
            query_len=1,
        )
        input_ids, positions, actual_num_tokens = (
            self.target_buffers.prepare_decode(
                seqs,
                padded_num_seqs=decision.padded_num_seqs,
                block_size=self.block_size,
            )
        )
        set_context(
            False,
            cu_seqlens_q=self.target_buffers.decode_cu_seqlens_q[
                : decision.padded_num_seqs + 1
            ],
            seq_lens=self.target_buffers.context_lens[
                : decision.padded_num_seqs
            ],
            max_seqlen_q=1,
            max_seqlen_k=self.config.max_model_len,
            slot_mapping=self.target_buffers.slot_mapping[
                : decision.padded_num_tokens
            ],
            block_tables=self.target_buffers.block_tables[
                : decision.padded_num_seqs
            ],
        )
        return input_ids, positions, decision, actual_num_tokens

    def prepare_sample(self, seqs: list[Sequence]):
        all_greedy = all(seq.temperature <= 1e-10 for seq in seqs)
        if all_greedy:
            return None, True
        if not hasattr(self, "target_buffers"):
            temperatures = [seq.temperature for seq in seqs]
            temperatures = torch.tensor(
                temperatures, dtype=torch.float32, pin_memory=True
            ).cuda(non_blocking=True)
        else:
            temperatures = self.target_buffers.prepare_temperatures(seqs)
        return temperatures, False

    @torch.inference_mode()
    def run_model(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        is_prefill: bool,
        graph_decision: GraphDecision | None = None,
        actual_num_tokens: int | None = None,
    ):
        use_cudagraph = (
            graph_decision is not None and graph_decision.use_cudagraph
        )
        if not use_cudagraph:
            # 交给模型去执行 forward
            model_output = self.model(input_ids, positions)
            if self.uses_eagle3:
                hidden_states, aux_hidden_states = model_output
            else:
                hidden_states = model_output
                aux_hidden_states = None
            return (
                self.model.compute_logits(hidden_states),
                hidden_states,
                aux_hidden_states,
            )
        else:
            graph = self.graphs[graph_decision.key]
            graph.replay()
            num_tokens = actual_num_tokens or graph_decision.actual_num_tokens
            hidden_states = self.target_buffers.hidden_states[:num_tokens]
            aux_hidden_states = (
                self.target_buffers.aux_hidden_states[:num_tokens]
                if self.uses_eagle3
                else None
            )
            return (
                self.model.compute_logits(hidden_states),
                hidden_states,
                aux_hidden_states,
            )

    def _broadcast_token_ids(
        self, token_ids: list[int] | None, num_tokens: int, device
    ) -> torch.Tensor:
        if self.rank == 0:
            token_tensor = torch.tensor(token_ids, dtype=torch.int64, device=device)
        else:
            token_tensor = torch.empty(num_tokens, dtype=torch.int64, device=device)
        if self.world_size > 1:
            dist.broadcast(token_tensor, src=0)
        return token_tensor

    def _propose_model_drafts(
        self,
        seqs: list[Sequence],
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        next_token_ids: torch.Tensor,
        query_lens: list[int],
        selected_offsets: list[int],
    ) -> list[list[int]] | None:
        if self.spec_proposer is None:
            reset_context()
            return None

        reset_context()
        return self.spec_proposer.propose(
            seqs,
            input_ids,
            positions,
            hidden_states,
            next_token_ids,
            query_lens,
            selected_offsets,
        )

    def run(
        self,
        seqs: list[Sequence],
        is_prefill: bool,
        propose_drafts: bool = True,
    ) -> ModelRunnerOutput:
        if is_prefill:
            input_ids, positions = self.prepare_prefill(seqs)
            graph_decision = None
            actual_num_tokens = input_ids.numel() # 返回tensor的数量
        else:
            (
                input_ids,
                positions,
                graph_decision,
                actual_num_tokens,
            ) = self.prepare_decode(seqs)
        if self.rank == 0:
            temperatures, all_greedy = self.prepare_sample(seqs)
        else:
            temperatures, all_greedy = None, False

        logits, hidden_states, aux_hidden_states = self.run_model(
            input_ids,
            positions,
            is_prefill,
            graph_decision,
            actual_num_tokens,
        )
        token_ids = (
            self.sampler(
                logits,
                temperatures,
                all_greedy=all_greedy,
            ).tolist()
            if self.rank == 0
            else None
        )
        draft_token_ids = None
        draft_trees = None
        if propose_drafts and self.spec_proposer is not None:
            next_token_ids = self._broadcast_token_ids(
                token_ids, len(seqs), hidden_states.device
            )
            query_lens = [
                seq.num_scheduled_tokens if is_prefill else 1 for seq in seqs
            ]
            selected_offsets = [query_len - 1 for query_len in query_lens]
            proposer_hidden_states = (
                aux_hidden_states if self.uses_eagle3 else hidden_states
            )
            if proposer_hidden_states is None:
                raise RuntimeError("EAGLE-3 target hidden states were not collected")
            proposals = self._propose_model_drafts(
                seqs,
                input_ids[:actual_num_tokens],
                positions[:actual_num_tokens],
                proposer_hidden_states,
                next_token_ids,
                query_lens,
                selected_offsets,
            )
            if self.spec_proposer.spec_config.uses_tree:
                draft_trees = proposals
            else:
                draft_token_ids = proposals
        else:
            reset_context()
        return ModelRunnerOutput(
            token_ids, draft_token_ids, draft_trees=draft_trees
        )

    def _copy_tree_path_kv(self, seq, accepted_node_indices):
        prefix_len = seq.num_cached_tokens
        for destination_offset, node_index in enumerate(
            accepted_node_indices, start=1
        ):
            source_slot = self._logical_slot(seq, prefix_len + node_index + 1)
            destination_slot = self._logical_slot(
                seq, prefix_len + destination_offset
            )
            if source_slot == destination_slot:
                continue
            source_block, source_offset = divmod(source_slot, self.block_size)
            destination_block, destination_offset_in_block = divmod(
                destination_slot, self.block_size
            )
            values = self.kv_cache[
                :, :, source_block, source_offset
            ].clone()
            self.kv_cache[
                :, :, destination_block, destination_offset_in_block
            ].copy_(values)

    def run_tree_speculative(self, seqs: list[Sequence]) -> ModelRunnerOutput:
        if len(seqs) != 1 or seqs[0].spec_tree is None:
            raise ValueError("EAGLE tree verification currently requires one tree sequence")
        seq = seqs[0]
        tree = seq.spec_tree
        input_ids, positions = self.prepare_tree_decode(seq)
        logits, hidden_states, aux_hidden_states = self.run_model(
            input_ids,
            positions,
            True,
        )
        if self.rank == 0:
            target_ids = logits.argmax(dim=-1).tolist()
        else:
            target_ids = None
        flat_targets = self._broadcast_token_ids(
            target_ids, len(tree) + 1, hidden_states.device
        )
        result = accept_greedy_tree(tree, flat_targets.tolist())
        self._copy_tree_path_kv(seq, result.accepted_node_indices)

        selected_rows = torch.tensor(
            [0] + [index + 1 for index in result.accepted_node_indices],
            dtype=torch.int64,
            device=hidden_states.device,
        )
        proposer_hidden_states = (
            aux_hidden_states if self.uses_eagle3 else hidden_states
        )
        if proposer_hidden_states is None:
            raise RuntimeError("EAGLE-3 target hidden states were not collected")
        compact_hidden = proposer_hidden_states[selected_rows]
        compact_input_ids = input_ids[selected_rows]
        compact_positions = torch.arange(
            seq.num_cached_tokens,
            seq.num_cached_tokens + len(selected_rows),
            dtype=torch.int64,
            device=hidden_states.device,
        )
        next_token_ids = torch.tensor(
            [result.token_ids[-1]], dtype=torch.int64, device=hidden_states.device
        )
        draft_trees = self._propose_model_drafts(
            seqs,
            compact_input_ids,
            compact_positions,
            compact_hidden,
            next_token_ids,
            [len(selected_rows)],
            [len(selected_rows) - 1],
        )
        token_ids = [result.token_ids] if self.rank == 0 else None
        accepted = [result.accepted_draft_tokens] if self.rank == 0 else None
        return ModelRunnerOutput(
            token_ids,
            draft_trees=draft_trees,
            accepted_draft_tokens=accepted,
        )

    def run_speculative(self, seqs: list[Sequence]) -> ModelRunnerOutput:
        if any(seq.spec_tree is not None for seq in seqs):
            return self.run_tree_speculative(seqs)
        query_lens = [1 + seq.num_spec_tokens for seq in seqs]
        configured_query_len = (
            1 + self.config.speculative_config.num_speculative_tokens
        )
        uniform = all(
            query_len == configured_query_len for query_len in query_lens
        )
        decision = (
            self.cudagraph_dispatcher.dispatch_uniform(
                GraphPhase.TARGET_VERIFY,
                num_seqs=len(seqs),
                query_len=configured_query_len,
            )
            if uniform
            else GraphDecision(
                key=None,
                actual_num_tokens=sum(query_lens),
                actual_num_seqs=len(seqs),
                padded_num_tokens=sum(query_lens),
                padded_num_seqs=len(seqs),
            )
        )
        if decision.use_cudagraph:
            input_ids, positions, actual_num_tokens = (
                self.target_buffers.prepare_uniform_verify(
                    seqs,
                    padded_num_seqs=decision.padded_num_seqs,
                    query_len=configured_query_len,
                    block_size=self.block_size,
                )
            )
            set_context(
                True,
                cu_seqlens_q=self.target_buffers.cu_seqlens_q[
                    : decision.padded_num_seqs + 1
                ],
                cu_seqlens_k=self.target_buffers.cu_seqlens_k[
                    : decision.padded_num_seqs + 1
                ],
                seq_lens=self.target_buffers.context_lens[
                    : decision.padded_num_seqs
                ],
                max_seqlen_q=configured_query_len,
                max_seqlen_k=self.config.max_model_len,
                slot_mapping=self.target_buffers.slot_mapping[
                    : decision.padded_num_tokens
                ],
                block_tables=self.target_buffers.block_tables[
                    : decision.padded_num_seqs
                ],
            )
        else:
            input_ids, positions = self.prepare_speculative_decode(
                seqs,
                max_seqlen_k_override=(
                    self.config.max_model_len if uniform else None
                ),
            )
            actual_num_tokens = input_ids.numel()
        logits, hidden_states, aux_hidden_states = self.run_model(
            input_ids,
            positions,
            True,
            decision,
            actual_num_tokens,
        )
        metadata_key = tuple(seq.num_spec_tokens for seq in seqs)
        metadata = self._spec_metadata_cache.get(metadata_key)
        if metadata is None:
            metadata = SpecDecodeMetadata.from_num_draft_tokens(
                metadata_key, hidden_states.device
            )
            self._spec_metadata_cache[metadata_key] = metadata
        if self.rank == 0:
            flat_targets = logits.argmax(dim=-1)
        else:
            flat_targets = torch.empty(
                metadata.num_verification_tokens,
                dtype=torch.int64,
                device=hidden_states.device,
            )
        if self.world_size > 1:
            dist.broadcast(flat_targets, src=0)

        verification_input_ids = input_ids[:actual_num_tokens]
        accepted_lengths, next_token_ids = metadata.greedy_acceptance(
            verification_input_ids, flat_targets
        )
        selected_offsets = accepted_lengths.cpu().tolist()
        proposer_hidden_states = (
            aux_hidden_states if self.uses_eagle3 else hidden_states
        )
        if proposer_hidden_states is None:
            raise RuntimeError("EAGLE-3 target hidden states were not collected")
        draft_token_ids = self._propose_model_drafts(
            seqs,
            verification_input_ids,
            positions[:actual_num_tokens],
            proposer_hidden_states,
            next_token_ids,
            query_lens,
            selected_offsets,
        )
        token_ids = (
            metadata.split_target_token_ids(flat_targets)
            if self.rank == 0
            else None
        )
        return ModelRunnerOutput(token_ids, draft_token_ids)

    @torch.inference_mode()
    def capture_cudagraph(self):
        keys = []
        for batch_size in self.cudagraph_dispatcher.capture_sizes:
            keys.append(
                self.cudagraph_dispatcher.make_key(
                    GraphPhase.TARGET_DECODE,
                    padded_num_seqs=batch_size,
                    query_len=1,
                )
            )
        if (
            self.config.speculative_config is not None
            and not self.config.speculative_config.uses_tree
        ):
            query_len = (
                1 + self.config.speculative_config.num_speculative_tokens
            )
            for batch_size in self.cudagraph_dispatcher.capture_sizes:
                if batch_size * query_len > MAX_CUDAGRAPH_TOKENS:
                    continue
                keys.append(
                    self.cudagraph_dispatcher.make_key(
                        GraphPhase.TARGET_VERIFY,
                        padded_num_seqs=batch_size,
                        query_len=query_len,
                    )
                )

        for key in sorted(
            keys,
            key=lambda graph_key: graph_key.padded_num_tokens,
            reverse=True,
        ):
            self._capture_target_graph(key)

    def _capture_target_graph(self, key: GraphKey):
        is_verify = key.phase == GraphPhase.TARGET_VERIFY
        input_ids, positions = self.target_buffers.prepare_capture(
            padded_num_seqs=key.padded_num_seqs,
            query_len=key.query_len,
            is_verify=is_verify,
        )
        if is_verify:
            set_context(
                True,
                cu_seqlens_q=self.target_buffers.cu_seqlens_q[
                    : key.padded_num_seqs + 1
                ],
                cu_seqlens_k=self.target_buffers.cu_seqlens_k[
                    : key.padded_num_seqs + 1
                ],
                seq_lens=self.target_buffers.context_lens[
                    : key.padded_num_seqs
                ],
                max_seqlen_q=key.query_len,
                max_seqlen_k=self.config.max_model_len,
                slot_mapping=self.target_buffers.slot_mapping[
                    : key.padded_num_tokens
                ],
                block_tables=self.target_buffers.block_tables[
                    : key.padded_num_seqs
                ],
            )
        else:
            set_context(
                False,
                cu_seqlens_q=self.target_buffers.decode_cu_seqlens_q[
                    : key.padded_num_seqs + 1
                ],
                seq_lens=self.target_buffers.context_lens[
                    : key.padded_num_seqs
                ],
                max_seqlen_q=1,
                max_seqlen_k=self.config.max_model_len,
                slot_mapping=self.target_buffers.slot_mapping[
                    : key.padded_num_tokens
                ],
                block_tables=self.target_buffers.block_tables[
                    : key.padded_num_seqs
                ],
            )

        for _ in range(2):
            model_output = self.model(input_ids, positions)
            self._store_target_graph_output(model_output, key.padded_num_tokens)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, self.graph_pool):
            model_output = self.model(input_ids, positions)
            self._store_target_graph_output(model_output, key.padded_num_tokens)
        if self.graph_pool is None:
            self.graph_pool = graph.pool()
        self.graphs[key] = graph
        self.cudagraph_dispatcher.register(key)
        torch.cuda.synchronize()
        reset_context()

    def _store_target_graph_output(self, model_output, num_tokens: int):
        if self.uses_eagle3:
            hidden_states, aux_hidden_states = model_output
            self.target_buffers.hidden_states[:num_tokens].copy_(hidden_states)
            self.target_buffers.aux_hidden_states[:num_tokens].copy_(
                aux_hidden_states
            )
        else:
            self.target_buffers.hidden_states[:num_tokens].copy_(model_output)
