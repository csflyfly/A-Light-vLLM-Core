from dataclasses import dataclass

# 采样参数配置
@dataclass(slots=True)
class SamplingParams:
    # 温度，温度越大生成的词越分散，越小答案越偏向于概率最大的答案
    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False

    def __post_init__(self):
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be > 0")
