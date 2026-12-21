"""Pure-Python TNT alignment for gate-label export without importing the training stack."""
from typing import Sequence

def _levenshtein_operations(
    source: Sequence[int], target: Sequence[int]
) -> list[tuple[str, int | None, int | None]]:
    """Return a deterministic Levenshtein alignment."""
    source = list(source)
    target = list(target)
    costs = [list(range(len(target) + 1))]
    backtrace: list[list[str | None]] = [
        [None] + ["insert"] * len(target)
    ]
    for source_index in range(1, len(source) + 1):
        row = [source_index] + [0] * len(target)
        moves: list[str | None] = ["delete"] + [None] * len(target)
        for target_index in range(1, len(target) + 1):
            if source[source_index - 1] == target[target_index - 1]:
                row[target_index] = costs[source_index - 1][target_index - 1]
                moves[target_index] = "match"
            else:
                row[target_index], moves[target_index] = min(
                    (
                        (costs[source_index - 1][target_index - 1] + 1, "substitute"),
                        (costs[source_index - 1][target_index] + 1, "delete"),
                        (row[target_index - 1] + 1, "insert"),
                    ),
                    key=lambda candidate: candidate[0],
                )
        costs.append(row)
        backtrace.append(moves)

    operations: list[tuple[str, int | None, int | None]] = []
    source_index, target_index = len(source), len(target)
    while source_index or target_index:
        move = backtrace[source_index][target_index]
        if move in {"match", "substitute"}:
            operations.append((move, source_index - 1, target_index - 1))
            source_index -= 1
            target_index -= 1
        elif move == "delete":
            operations.append((move, source_index - 1, None))
            source_index -= 1
        elif move == "insert":
            operations.append((move, None, target_index - 1))
            target_index -= 1
        else:
            raise RuntimeError("Invalid Levenshtein backtrace")
    operations.reverse()
    return operations
