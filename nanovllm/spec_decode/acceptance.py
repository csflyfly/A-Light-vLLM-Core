from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GreedyAcceptanceResult:
    token_ids: list[int]
    accepted_draft_tokens: int


def accept_greedy(draft_token_ids: list[int], target_token_ids: list[int]) -> GreedyAcceptanceResult:
    expected_targets = len(draft_token_ids) + 1
    if len(target_token_ids) != expected_targets:
        raise ValueError(
            f"Expected {expected_targets} target tokens, got {len(target_token_ids)}"
        )

    accepted = 0
    while accepted < len(draft_token_ids):
        if draft_token_ids[accepted] != target_token_ids[accepted]:
            break
        accepted += 1

    if accepted == len(draft_token_ids):
        output = draft_token_ids + [target_token_ids[-1]]
    else:
        output = draft_token_ids[:accepted] + [target_token_ids[accepted]]
    return GreedyAcceptanceResult(output, accepted)
