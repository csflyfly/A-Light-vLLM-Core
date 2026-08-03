from collections import Counter
from dataclasses import dataclass
from enum import Enum, auto


MAX_CUDAGRAPH_TOKENS = 512


class GraphPhase(Enum):
    TARGET_DECODE = auto()
    TARGET_VERIFY = auto()
    DRAFT_FIRST_PASS = auto()
    DRAFT_DECODE = auto()


@dataclass(frozen=True, slots=True)
class GraphKey:
    phase: GraphPhase
    padded_num_tokens: int
    padded_num_seqs: int
    query_len: int


@dataclass(frozen=True, slots=True)
class GraphDecision:
    key: GraphKey | None
    actual_num_tokens: int
    actual_num_seqs: int
    padded_num_tokens: int
    padded_num_seqs: int

    @property
    def use_cudagraph(self) -> bool:
        return self.key is not None


def build_capture_sizes(max_num_seqs: int) -> tuple[int, ...]:
    if max_num_seqs <= 0:
        raise ValueError("max_num_seqs must be positive")
    candidates = [1, 2, 4, 8]
    candidates.extend(range(16, max_num_seqs + 1, 16))
    candidates.append(max_num_seqs)
    return tuple(sorted({size for size in candidates if size <= max_num_seqs}))


class CUDAGraphDispatcher:
    """Select a captured graph or a shape-preserving eager fallback."""

    def __init__(self, max_num_seqs: int, enabled: bool = True):
        self.enabled = enabled
        self.capture_sizes = build_capture_sizes(max_num_seqs)
        self._registered: set[GraphKey] = set()
        self._hits: Counter[GraphPhase] = Counter()
        self._misses: Counter[GraphPhase] = Counter()

    def make_key(
        self,
        phase: GraphPhase,
        padded_num_seqs: int,
        query_len: int,
        padded_num_tokens: int | None = None,
    ) -> GraphKey:
        if padded_num_seqs <= 0 or query_len <= 0:
            raise ValueError("CUDA graph dimensions must be positive")
        if padded_num_tokens is None:
            padded_num_tokens = padded_num_seqs * query_len
        return GraphKey(
            phase=phase,
            padded_num_tokens=padded_num_tokens,
            padded_num_seqs=padded_num_seqs,
            query_len=query_len,
        )

    def register(self, key: GraphKey):
        self._registered.add(key)

    def unregister(self, key: GraphKey):
        self._registered.discard(key)

    def dispatch_uniform(
        self,
        phase: GraphPhase,
        num_seqs: int,
        query_len: int,
    ) -> GraphDecision:
        actual_num_tokens = num_seqs * query_len
        if not self.enabled:
            return self._eager(actual_num_tokens, num_seqs)
        padded_num_seqs = next(
            (size for size in self.capture_sizes if size >= num_seqs),
            None,
        )
        if padded_num_seqs is None:
            self._misses[phase] += 1
            return self._eager(actual_num_tokens, num_seqs)
        key = self.make_key(phase, padded_num_seqs, query_len)
        if key not in self._registered:
            self._misses[phase] += 1
            return self._eager(actual_num_tokens, num_seqs)
        self._hits[phase] += 1
        return GraphDecision(
            key=key,
            actual_num_tokens=actual_num_tokens,
            actual_num_seqs=num_seqs,
            padded_num_tokens=key.padded_num_tokens,
            padded_num_seqs=padded_num_seqs,
        )

    def dispatch_exact(
        self,
        phase: GraphPhase,
        num_tokens: int,
        num_seqs: int,
        query_len: int,
    ) -> GraphDecision:
        if not self.enabled:
            return self._eager(num_tokens, num_seqs)
        key = self.make_key(
            phase,
            padded_num_seqs=num_seqs,
            query_len=query_len,
            padded_num_tokens=num_tokens,
        )
        if key not in self._registered:
            self._misses[phase] += 1
            return self._eager(num_tokens, num_seqs)
        self._hits[phase] += 1
        return GraphDecision(
            key=key,
            actual_num_tokens=num_tokens,
            actual_num_seqs=num_seqs,
            padded_num_tokens=num_tokens,
            padded_num_seqs=num_seqs,
        )

    def stats(self) -> dict[str, dict[str, int]]:
        return {
            phase.name.lower(): {
                "hits": self._hits[phase],
                "misses": self._misses[phase],
            }
            for phase in GraphPhase
        }

    def reset_stats(self):
        self._hits.clear()
        self._misses.clear()

    @staticmethod
    def _eager(num_tokens: int, num_seqs: int) -> GraphDecision:
        return GraphDecision(
            key=None,
            actual_num_tokens=num_tokens,
            actual_num_seqs=num_seqs,
            padded_num_tokens=num_tokens,
            padded_num_seqs=num_seqs,
        )
