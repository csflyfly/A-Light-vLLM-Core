from dataclasses import dataclass


PAPER_TREE_CHOICES = (
    (0,), (1,), (2,), (3,),
    (0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0),
    (0, 0, 0), (0, 0, 1), (0, 0, 2), (0, 1, 0), (0, 1, 1),
    (0, 2, 0), (0, 2, 1), (1, 0, 0),
    (0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 2),
    (0, 0, 0, 0, 0), (0, 0, 0, 0, 1),
)


@dataclass(slots=True)
class DraftTree:
    token_ids: list[int]
    parent_indices: list[int]
    depths: list[int]

    def __post_init__(self):
        size = len(self.token_ids)
        if len(self.parent_indices) != size or len(self.depths) != size:
            raise ValueError("Draft tree metadata lengths must match")
        for index, (parent, depth) in enumerate(
            zip(self.parent_indices, self.depths)
        ):
            if parent >= index:
                raise ValueError("Draft tree parents must precede their children")
            if depth <= 0:
                raise ValueError("Draft tree depths must be positive")

    def __len__(self):
        return len(self.token_ids)


@dataclass(frozen=True, slots=True)
class TreeLayout:
    paths: tuple[tuple[int, ...], ...]
    parent_indices: tuple[int, ...]
    depths: tuple[int, ...]
    branch_ranks: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class GreedyTreeAcceptanceResult:
    token_ids: list[int]
    accepted_node_indices: list[int]

    @property
    def accepted_draft_tokens(self):
        return len(self.accepted_node_indices)


def build_tree_layout(max_depth=5, choices=PAPER_TREE_CHOICES):
    paths = tuple(sorted((tuple(path) for path in choices), key=lambda p: (len(p), p)))
    paths = tuple(path for path in paths if len(path) <= max_depth)
    index_by_path = {path: index for index, path in enumerate(paths)}
    parents = tuple(
        -1 if len(path) == 1 else index_by_path[path[:-1]] for path in paths
    )
    return TreeLayout(
        paths=paths,
        parent_indices=parents,
        depths=tuple(map(len, paths)),
        branch_ranks=tuple(path[-1] for path in paths),
    )


def accept_greedy_tree(tree: DraftTree, target_token_ids: list[int]):
    if len(target_token_ids) != len(tree) + 1:
        raise ValueError(
            f"Expected {len(tree) + 1} tree target tokens, "
            f"got {len(target_token_ids)}"
        )
    children: dict[int, list[int]] = {}
    for index, parent in enumerate(tree.parent_indices):
        children.setdefault(parent, []).append(index)

    accepted = []
    parent = -1
    target_row = 0
    while True:
        target_token = target_token_ids[target_row]
        match = next(
            (
                index
                for index in children.get(parent, ())
                if tree.token_ids[index] == target_token
            ),
            None,
        )
        if match is None:
            return GreedyTreeAcceptanceResult(
                [tree.token_ids[index] for index in accepted] + [target_token],
                accepted,
            )
        accepted.append(match)
        parent = match
        target_row = match + 1


def tree_attention_mask(prefix_len: int, parent_indices: list[int] | tuple[int, ...]):
    """Return root+node attention rows over prefix+root+node KV slots."""
    import torch

    node_count = len(parent_indices)
    mask = torch.zeros(
        (node_count + 1, prefix_len + node_count + 1), dtype=torch.bool
    )
    mask[:, :prefix_len] = True
    mask[0, prefix_len] = True
    for node_index, parent in enumerate(parent_indices):
        row = node_index + 1
        mask[row, prefix_len] = True
        current = parent
        while current >= 0:
            mask[row, prefix_len + current + 1] = True
            current = parent_indices[current]
        mask[row, prefix_len + node_index + 1] = True
    return mask


def draft_tree_attention_mask(
    prefix_len: int,
    node_indices: list[int],
    parent_indices: list[int] | tuple[int, ...],
):
    """Return attention rows for one draft-tree depth."""
    import torch

    key_len = prefix_len + max(node_indices) + 1
    mask = torch.zeros((len(node_indices), key_len), dtype=torch.bool)
    mask[:, :prefix_len] = True
    for row, node_index in enumerate(node_indices):
        current = parent_indices[node_index]
        while current >= 0:
            mask[row, prefix_len + current] = True
            current = parent_indices[current]
        mask[row, prefix_len + node_index] = True
    return mask
