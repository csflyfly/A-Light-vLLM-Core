from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class SpecDecodeMetadata:
    """Packed linear-draft indices for one target verification batch."""

    num_draft_tokens: tuple[int, ...]
    query_start_loc_cpu: tuple[int, ...]
    query_start_loc: torch.Tensor
    draft_token_indices: torch.Tensor
    target_logits_indices: torch.Tensor
    bonus_logits_indices: torch.Tensor

    @classmethod
    def from_num_draft_tokens(
        cls,
        num_draft_tokens: list[int] | tuple[int, ...],
        device: torch.device,
    ) -> "SpecDecodeMetadata":
        counts = tuple(int(count) for count in num_draft_tokens)
        if any(count < 0 for count in counts):
            raise ValueError("num_draft_tokens must be non-negative")

        query_starts = [0]
        target_indices = []
        draft_indices = []
        bonus_indices = []
        for count in counts:
            start = query_starts[-1]
            target_indices.extend(range(start, start + count))
            draft_indices.extend(range(start + 1, start + count + 1))
            bonus_indices.append(start + count)
            query_starts.append(start + count + 1)

        return cls(
            num_draft_tokens=counts,
            query_start_loc_cpu=tuple(query_starts),
            query_start_loc=torch.tensor(
                query_starts, dtype=torch.int64, device=device
            ),
            draft_token_indices=torch.tensor(
                draft_indices, dtype=torch.int64, device=device
            ),
            target_logits_indices=torch.tensor(
                target_indices, dtype=torch.int64, device=device
            ),
            bonus_logits_indices=torch.tensor(
                bonus_indices, dtype=torch.int64, device=device
            ),
        )

    @property
    def num_verification_tokens(self) -> int:
        return sum(self.num_draft_tokens) + len(self.num_draft_tokens)

    def greedy_acceptance(
        self,
        input_ids: torch.Tensor,
        target_token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return accepted prefix lengths and correction/bonus token ids."""
        if input_ids.numel() != self.num_verification_tokens:
            raise ValueError("input_ids do not match speculative metadata")
        if target_token_ids.numel() != self.num_verification_tokens:
            raise ValueError("target_token_ids do not match speculative metadata")

        draft_ids = input_ids[self.draft_token_indices]
        target_draft_ids = target_token_ids[self.target_logits_indices]
        accepted_lengths = []
        offset = 0
        for count in self.num_draft_tokens:
            if count == 0:
                accepted = target_token_ids.new_zeros((), dtype=torch.int64)
            else:
                matches = draft_ids[offset : offset + count] == target_draft_ids[
                    offset : offset + count
                ]
                accepted = matches.to(torch.int64).cumprod(dim=0).sum()
            accepted_lengths.append(accepted)
            offset += count

        accepted_lengths = torch.stack(accepted_lengths)
        next_logits_indices = self.query_start_loc[:-1] + accepted_lengths
        return accepted_lengths, target_token_ids[next_logits_indices]

    def split_target_token_ids(self, target_token_ids: torch.Tensor) -> list[list[int]]:
        if target_token_ids.numel() != self.num_verification_tokens:
            raise ValueError("target_token_ids do not match speculative metadata")
        flat_targets = target_token_ids.tolist()
        return [
            flat_targets[start:end]
            for start, end in zip(
                self.query_start_loc_cpu[:-1], self.query_start_loc_cpu[1:]
            )
        ]
