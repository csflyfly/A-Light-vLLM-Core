from dataclasses import dataclass

from nanovllm.spec_decode.tree import DraftTree


@dataclass(slots=True)
class ModelRunnerOutput:
    token_ids: list[int] | list[list[int]] | None
    draft_token_ids: list[list[int]] | None = None
    draft_trees: list[DraftTree | None] | None = None
    accepted_draft_tokens: list[int] | None = None
