from collections import deque

from nanovllm.config import Config
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.spec_decode.acceptance import accept_greedy
from nanovllm.spec_decode.metrics import SpecDecodeMetrics
from nanovllm.utils.logger import init_logger

log = init_logger(__name__)

PREFILL = "prefill"
DECODE = "decode"
SPECULATIVE_DECODE = "speculative_decode"


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.max_model_len = getattr(config, "max_model_len", 1 << 30)
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.speculative_config = config.speculative_config
        self.uses_eagle3 = self.speculative_config is not None
        self.num_speculative_tokens = (
            config.speculative_config.num_speculative_tokens
            if config.speculative_config is not None
            else 0
        )
        self.max_draft_nodes = (
            getattr(
                self.speculative_config,
                "max_draft_nodes",
                self.num_speculative_tokens,
            )
            if self.speculative_config is not None
            else 0
        )
        log.info("正在构造 BlockManager...")
        self.block_manager = BlockManager(
            config.num_kvcache_blocks, config.kvcache_block_size
        )
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.metrics = SpecDecodeMetrics()

    def reset_metrics(self):
        self.metrics = SpecDecodeMetrics()

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        log.info("正在将 Seqence 加入 scheduler 的 WAITING 队列...")
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], str]:
        scheduled_seqs = []
        num_batched_tokens = 0

        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                num_cached_blocks = (
                    self.block_manager.can_allocate_fresh(seq)
                    if self.uses_eagle3
                    else self.block_manager.can_allocate(seq)
                )
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if remaining < num_tokens and scheduled_seqs:
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
                seq.allow_model_speculation = self.uses_eagle3
                if self.uses_eagle3:
                    reserve_tokens = (
                        seq.num_scheduled_tokens + self.max_draft_nodes - 1
                    )
                    eagle3_fits = (
                        seq.num_tokens + self.max_draft_nodes - 1
                        <= self.max_model_len
                    )
                    if eagle3_fits and self.block_manager.can_append_tokens(
                        seq, reserve_tokens
                    ):
                        self.block_manager.may_append_tokens(seq, reserve_tokens)
                    else:
                        seq.allow_model_speculation = False
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            self.metrics.prefill_model_steps += 1
            self.metrics.prefill_sequence_steps += len(scheduled_seqs)
            self.metrics.prefill_tokens += sum(
                seq.num_scheduled_tokens for seq in scheduled_seqs
            )
            return scheduled_seqs, PREFILL

        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            remaining_batch_tokens = self.max_num_batched_tokens - num_batched_tokens
            if remaining_batch_tokens <= 0:
                break

            seq = self.running.popleft()
            if self.uses_eagle3:
                remaining_output_tokens = seq.max_tokens - seq.num_completion_tokens
                if seq.spec_tree is not None:
                    tree_fits = (
                        remaining_output_tokens > 1
                        and 1 + len(seq.spec_tree) <= remaining_batch_tokens
                        and seq.num_tokens + 1 + len(seq.spec_tree)
                        <= self.max_model_len
                    )
                    if not tree_fits:
                        seq.clear_spec_token_ids()
                else:
                    max_draft_tokens = max(
                        0,
                        min(
                            remaining_output_tokens - 1,
                            remaining_batch_tokens - 1,
                            self.max_model_len - seq.num_tokens,
                        ),
                    )
                    seq.set_spec_token_ids(seq.spec_token_ids[:max_draft_tokens])

            num_tokens = 1 + seq.num_spec_tokens
            if (
                seq.num_spec_tokens
                and not self.block_manager.can_append_tokens(seq, num_tokens)
            ):
                seq.clear_spec_token_ids()
                num_tokens = 1

            while not self.block_manager.can_append_tokens(seq, num_tokens):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = num_tokens
                seq.is_prefill = False
                seq.allow_model_speculation = self.uses_eagle3
                reserve_tokens = num_tokens
                if self.uses_eagle3:
                    eagle3_tokens = num_tokens + self.max_draft_nodes - 1
                    eagle3_fits = (
                        seq.num_tokens
                        + seq.num_spec_tokens
                        + self.max_draft_nodes
                        - 1
                        <= self.max_model_len
                    )
                    if eagle3_fits and self.block_manager.can_append_tokens(
                        seq, eagle3_tokens
                    ):
                        reserve_tokens = eagle3_tokens
                    else:
                        seq.allow_model_speculation = False
                self.block_manager.may_append_tokens(seq, reserve_tokens)
                scheduled_seqs.append(seq)
                num_batched_tokens += num_tokens

        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        mode = (
            SPECULATIVE_DECODE
            if any(seq.num_spec_tokens for seq in scheduled_seqs)
            else DECODE
        )
        self.metrics.decode_model_steps += 1
        self.metrics.decode_sequence_steps += len(scheduled_seqs)
        self.metrics.target_decode_tokens += sum(
            seq.num_scheduled_tokens for seq in scheduled_seqs
        )
        speculative_seqs = [seq for seq in scheduled_seqs if seq.num_spec_tokens]
        self.metrics.speculative_sequence_steps += len(speculative_seqs)
        self.metrics.verified_draft_tokens += sum(
            seq.num_spec_tokens for seq in speculative_seqs
        )
        return scheduled_seqs, mode

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        seq.clear_spec_token_ids()
        seq.allow_model_speculation = False
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def _finish_if_needed(self, seq: Sequence, token_ids: list[int]) -> bool:
        reached_eos = not seq.ignore_eos and self.eos in token_ids
        reached_limit = seq.num_completion_tokens >= seq.max_tokens
        if not reached_eos and not reached_limit:
            return False
        seq.status = SequenceStatus.FINISHED
        self.block_manager.deallocate(seq)
        self.running.remove(seq)
        return True

    def _postprocess_regular(
        self,
        seqs: list[Sequence],
        token_ids: list[int],
        is_prefill: bool,
        next_draft_token_ids: list[list[int]] | None,
        next_draft_trees=None,
    ) -> int:
        generated_tokens = 0
        for seq_index, (seq, token_id) in enumerate(zip(seqs, token_ids)):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                seq.clear_spec_token_ids()
                seq.allow_model_speculation = False
                continue
            seq.append_token(token_id)
            generated_tokens += 1
            if self._finish_if_needed(seq, [token_id]):
                continue
            seq.clear_spec_token_ids()
            if next_draft_trees is not None:
                seq.set_spec_tree(next_draft_trees[seq_index])
            elif next_draft_token_ids is not None:
                seq.set_spec_token_ids(next_draft_token_ids[seq_index])
            self.block_manager.trim_to_cached_tokens(seq)
        return generated_tokens

    def _postprocess_speculative(
        self,
        seqs: list[Sequence],
        target_token_ids: list[list[int]],
        next_draft_token_ids: list[list[int]] | None,
    ) -> int:
        generated_tokens = 0
        for seq_index, (seq, targets) in enumerate(zip(seqs, target_token_ids)):
            result = accept_greedy(seq.spec_token_ids, targets)
            self.metrics.accepted_draft_tokens += result.accepted_draft_tokens
            emitted = result.token_ids

            if not seq.ignore_eos and self.eos in emitted:
                emitted = emitted[:emitted.index(self.eos) + 1]
            remaining = seq.max_tokens - seq.num_completion_tokens
            emitted = emitted[:remaining]
            seq.append_tokens(emitted)
            generated_tokens += len(emitted)

            if self._finish_if_needed(seq, emitted):
                seq.num_scheduled_tokens = 0
                seq.clear_spec_token_ids()
                continue

            # The target pass cached the old last token and each accepted draft
            # token. The correction/bonus token remains the next decode input.
            seq.num_scheduled_tokens = 1 + result.accepted_draft_tokens
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            seq.clear_spec_token_ids()
            if next_draft_token_ids is not None:
                seq.set_spec_token_ids(next_draft_token_ids[seq_index])
            self.block_manager.trim_to_cached_tokens(seq)
        return generated_tokens

    def _postprocess_tree(
        self,
        seqs: list[Sequence],
        emitted_token_ids: list[list[int]],
        accepted_draft_tokens: list[int],
        next_draft_trees,
    ) -> int:
        generated_tokens = 0
        for seq_index, (seq, emitted, accepted) in enumerate(
            zip(seqs, emitted_token_ids, accepted_draft_tokens)
        ):
            self.metrics.accepted_draft_tokens += accepted
            if not seq.ignore_eos and self.eos in emitted:
                emitted = emitted[:emitted.index(self.eos) + 1]
            remaining = seq.max_tokens - seq.num_completion_tokens
            emitted = emitted[:remaining]
            seq.append_tokens(emitted)
            generated_tokens += len(emitted)

            if self._finish_if_needed(seq, emitted):
                seq.num_scheduled_tokens = 0
                seq.clear_spec_token_ids()
                continue

            seq.num_scheduled_tokens = 1 + accepted
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            seq.clear_spec_token_ids()
            if next_draft_trees is not None:
                seq.set_spec_tree(next_draft_trees[seq_index])
            self.block_manager.trim_to_cached_tokens(seq)
        return generated_tokens

    def postprocess(
        self,
        seqs: list[Sequence],
        token_ids,
        mode: str,
        next_draft_token_ids: list[list[int]] | None = None,
        next_draft_trees=None,
        accepted_draft_tokens: list[int] | None = None,
    ) -> int:
        if token_ids is None or len(token_ids) != len(seqs):
            raise ValueError("Model output batch size does not match scheduled batch")
        if (
            next_draft_token_ids is not None
            and len(next_draft_token_ids) != len(seqs)
        ):
            raise ValueError("Draft output batch size does not match scheduled batch")
        if mode == PREFILL:
            generated_tokens = self._postprocess_regular(
                seqs, token_ids, True, next_draft_token_ids, next_draft_trees
            )
        elif mode == DECODE:
            generated_tokens = self._postprocess_regular(
                seqs, token_ids, False, next_draft_token_ids, next_draft_trees
            )
        elif mode == SPECULATIVE_DECODE:
            if accepted_draft_tokens is not None:
                generated_tokens = self._postprocess_tree(
                    seqs,
                    token_ids,
                    accepted_draft_tokens,
                    next_draft_trees,
                )
            else:
                generated_tokens = self._postprocess_speculative(
                    seqs, token_ids, next_draft_token_ids
                )
        else:
            raise ValueError(f"Unknown schedule mode: {mode}")
        self.metrics.output_tokens += generated_tokens
        if mode != PREFILL:
            self.metrics.decode_output_tokens += generated_tokens
        return generated_tokens
