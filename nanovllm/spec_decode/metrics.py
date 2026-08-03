from dataclasses import asdict, dataclass


@dataclass(slots=True)
class SpecDecodeMetrics:
    prefill_model_steps: int = 0
    prefill_sequence_steps: int = 0
    prefill_tokens: int = 0
    decode_model_steps: int = 0
    decode_sequence_steps: int = 0
    target_decode_tokens: int = 0
    speculative_sequence_steps: int = 0
    verified_draft_tokens: int = 0
    accepted_draft_tokens: int = 0
    output_tokens: int = 0
    decode_output_tokens: int = 0

    @property
    def acceptance_rate(self) -> float:
        if self.verified_draft_tokens == 0:
            return 0.0
        return self.accepted_draft_tokens / self.verified_draft_tokens

    @property
    def mean_draft_length(self) -> float:
        if self.speculative_sequence_steps == 0:
            return 0.0
        return self.verified_draft_tokens / self.speculative_sequence_steps

    @property
    def mean_accepted_length(self) -> float:
        if self.speculative_sequence_steps == 0:
            return 0.0
        return self.accepted_draft_tokens / self.speculative_sequence_steps

    @property
    def output_tokens_per_decode_sequence_step(self) -> float:
        if self.decode_sequence_steps == 0:
            return 0.0
        return self.decode_output_tokens / self.decode_sequence_steps

    @property
    def proposal_coverage(self) -> float:
        if self.decode_sequence_steps == 0:
            return 0.0
        return self.speculative_sequence_steps / self.decode_sequence_steps

    def to_dict(self) -> dict[str, int | float]:
        values = asdict(self)
        values.update(
            acceptance_rate=self.acceptance_rate,
            mean_draft_length=self.mean_draft_length,
            mean_accepted_length=self.mean_accepted_length,
            output_tokens_per_decode_sequence_step=(
                self.output_tokens_per_decode_sequence_step
            ),
            proposal_coverage=self.proposal_coverage,
        )
        return values
