import torch
from torch import nn
import torch.nn.functional as F


class SiluAndMul(nn.Module):

    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 把张量 x 沿最后一维切成两半
        x, y = x.chunk(2, -1)
        # silu激活
        return F.silu(x) * y
