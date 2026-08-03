from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams
from nanovllm.spec_decode.tree import DraftTree

from nanovllm.utils.logger import init_logger
log = init_logger(__name__)

# 状态
class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    # kv cache 块大小
    block_size = 16
    # 全局计数器，用于表示每一个seqence
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        self.seq_id = next(Sequence.counter)
        log.debug("Seqence id: %r", self.seq_id)
        self.status = SequenceStatus.WAITING
        log.debug("Seqence %r set initial Status : WAITING", self.seq_id)
        # 一个 seqence 的全部 token
        self.token_ids = copy(token_ids)
        # 最后一个 token，decode 阶段每轮只需要上一个token作为输入
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        # prompt token 数量
        self.num_prompt_tokens = len(token_ids)
        log.debug("Seqence %r total tokens: %r", self.seq_id, self.num_prompt_tokens)
        # 进入 kv cache 的 token 数
        self.num_cached_tokens = 0
        # 本轮计划处理的 token 数
        self.num_scheduled_tokens = 0
        # EAGLE3 proposer 给出的候选 token，不属于已确认的 token_ids
        self.spec_token_ids: list[int] = []
        self.spec_tree: DraftTree | None = None
        self.allow_model_speculation = False
        self.is_prefill = True
        # 页表
        self.block_table = []
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    # 返回 token 长度
    def __len__(self):
        return self.num_tokens

    # 用法seq[key]
    # 取出相应位置的 token_ids
    def __getitem__(self, key):
        return self.token_ids[key]

    # 判断是否完成
    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    # 生成了多少 token
    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    # 返回 prompt
    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    # 返回生成的 token
    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    # 返回这个 seqence 需要多少 kv cache 块
    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    # 返回最后一个块装了多少 token
    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    # 取出第 i 块的 token
    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    # 追加一个 token
    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def append_tokens(self, token_ids: list[int]):
        if not token_ids:
            return
        self.token_ids.extend(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens += len(token_ids)

    def set_spec_token_ids(self, token_ids: list[int]):
        self.spec_token_ids = copy(token_ids)
        self.spec_tree = None

    def set_spec_tree(self, tree: DraftTree | None):
        self.spec_tree = copy(tree)
        self.spec_token_ids.clear()

    def clear_spec_token_ids(self):
        self.spec_token_ids.clear()
        self.spec_tree = None

    @property
    def num_spec_tokens(self):
        return len(self.spec_tree) if self.spec_tree is not None else len(self.spec_token_ids)

    def __getstate__(self):
        last_state = self.last_token if not self.is_prefill else self.token_ids
        return (
            self.seq_id,
            self.num_tokens,
            self.num_prompt_tokens,
            self.num_cached_tokens,
            self.num_scheduled_tokens,
            self.block_table,
            last_state,
            self.spec_token_ids,
            self.spec_tree,
            self.allow_model_speculation,
            self.is_prefill,
        )

    def __setstate__(self, state):
        (
            self.seq_id,
            self.num_tokens,
            self.num_prompt_tokens,
            self.num_cached_tokens,
            self.num_scheduled_tokens,
            self.block_table,
            last_state,
            self.spec_token_ids,
            self.spec_tree,
            self.allow_model_speculation,
            self.is_prefill,
        ) = state
        if isinstance(last_state, list):
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        else:
            self.token_ids = []
            self.last_token = last_state
