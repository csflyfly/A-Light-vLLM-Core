import os
from dataclasses import dataclass, field
import torch
from transformers import AutoConfig
from nanovllm.utils.logger import init_logger
log = init_logger(__name__)

from nanovllm.models.deepseek import DeepseekConfig
from nanovllm.spec_decode.config import SpeculativeConfig


try:
    AutoConfig.register(DeepseekConfig.model_type, DeepseekConfig)
except ValueError:
    pass


@dataclass(slots=True)
class Config:
    # 模型权重路径
    model: str
    # 单个batch允许的最大token数
    max_num_batched_tokens: int = 16384
    # 一次性 scheduler 调度最大序列数
    max_num_seqs: int = 512
    # 模型支持的最大上下文长度
    max_model_len: int = 8192
    # GPU使用最大上限比例
    gpu_memory_utilization: float = 0.9
    # 张量并行的数量，>1 的情况下，模型的权重会被切分到多张显卡的显存上
    tensor_parallel_size: int = 1
    # 是否走eager模式
    enforce_eager: bool = False
    # huggingface 的配置对象
    hf_config: AutoConfig | None = None
    # 统一不同 Transformers 配置版本里的 dtype/torch_dtype 字段
    model_dtype: torch.dtype = field(
        init=False,
        default=torch.float16,
        repr=False,
    )
    # end of seqence 占位符
    eos: int = -1
    # kv cache 块的大小
    kvcache_block_size: int = 16
    # kv cache 的总块数
    num_kvcache_blocks: int = -1
    # EAGLE3 配置；None 表示使用普通逐 token decode
    speculative_config: dict | SpeculativeConfig | None = None

    def __post_init__(self):
        # 模型路径必须存在并且是目录
        assert os.path.isdir(self.model)
        if self.kvcache_block_size <= 0 or self.kvcache_block_size % 16 != 0:
            raise ValueError("kvcache_block_size must be a positive multiple of 16")
        # TP 数量小于等于8 
        assert 1 <= self.tensor_parallel_size <= 8
        if isinstance(self.speculative_config, dict):
            self.speculative_config = SpeculativeConfig(**self.speculative_config)
        elif self.speculative_config is not None and not isinstance(
            self.speculative_config, SpeculativeConfig
        ):
            raise TypeError("speculative_config must be a dict, SpeculativeConfig, or None")
        # 加载 Huggingface 配置
        self.hf_config = AutoConfig.from_pretrained(self.model)
        log.debug("Hugging face config is loaded: %r", self.hf_config)
        model_dtype = getattr(self.hf_config, "dtype", None)
        if model_dtype is None:
            model_dtype = getattr(
                self.hf_config, "torch_dtype", torch.float16
            )
        if isinstance(model_dtype, str):
            model_dtype = getattr(torch, model_dtype)
        self.model_dtype = model_dtype
        # 用户定义的模型支持的最大上下文和模型实际支持的最大长度取最小值
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
