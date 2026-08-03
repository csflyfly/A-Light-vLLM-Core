import torch
from torch import nn


class Sampler(nn.Module):

    @torch.compile
    def _sample(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
    ) -> torch.Tensor:
        # logits:[batch_size, vocab] temperatures:[batch_size]
        # 将 logits 升精度为 float32 并把 temperatures 维度扩展为 [batch_size, 1]
        # logits / temperatures
        logits = logits.float()
        greedy_mask = temperatures <= 1e-10
        safe_temperatures = torch.where(greedy_mask, 1.0, temperatures)
        scaled_logits = logits / safe_temperatures.unsqueeze(dim=1)
        # 做 softmax
        probs = torch.softmax(scaled_logits, dim=-1)
        # Gumbel-max 采样 trick，取最大值
        sampled_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
        greedy_tokens = logits.argmax(dim=-1)
        return torch.where(greedy_mask, greedy_tokens, sampled_tokens)

    def forward(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor | None,
        all_greedy: bool = False,
    ) -> torch.Tensor:
        if all_greedy:
            return logits.argmax(dim=-1)
        if temperatures is None:
            raise ValueError("temperatures are required for non-greedy sampling")
        return self._sample(logits, temperatures)
