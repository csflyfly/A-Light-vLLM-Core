import os
from dataclasses import dataclass


@dataclass(slots=True)
class SpeculativeConfig:
    model: str | None = None
    num_speculative_tokens: int = 5
    draft_strategy: str = "chain"

    def __post_init__(self):
        if self.num_speculative_tokens <= 0:
            raise ValueError("num_speculative_tokens must be > 0")
        if self.draft_strategy not in {"chain", "tree"}:
            raise ValueError("draft_strategy must be 'chain' or 'tree'")
        if self.model is None:
            raise ValueError("EAGLE3 speculative decoding requires model")
        self.model = os.path.expanduser(self.model)
        if not os.path.isdir(self.model):
            raise ValueError(f"EAGLE3 model directory does not exist: {self.model}")

    @property
    def uses_tree(self) -> bool:
        return self.draft_strategy == "tree"

    @property
    def max_draft_nodes(self) -> int:
        if self.uses_tree:
            from nanovllm.spec_decode.tree import build_tree_layout

            return len(build_tree_layout(self.num_speculative_tokens).paths)
        return self.num_speculative_tokens
