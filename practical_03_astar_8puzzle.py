"""
Practical 3: A* Search for 8-Puzzle and Heuristic Evaluation
Course: Artificial Intelligence (01AI0511)

Implements:
1. 8-Puzzle state representation and solvability check (inversion count).
2. A* Search algorithm with configurable heuristic functions:
   - h0: Zero heuristic (equivalent to Uniform-Cost Search)
   - h1: Misplaced Tiles (Hamming distance)
   - h2: Manhattan Distance
3. Comparative evaluation across Easy, Medium, and Hard puzzle instances.
"""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple


Board = Tuple[int, ...]  # 9-tuple, 0 represents the blank tile
GOAL_BOARD: Board = (1, 2, 3, 4, 5, 6, 7, 8, 0)
GOAL_POSITIONS: Dict[int, Tuple[int, int]] = {
    val: (idx // 3, idx % 3) for idx, val in enumerate(GOAL_BOARD) if val != 0
}


@dataclass
class AStarResult:
    heuristic_name: str
    solution_moves: Optional[List[str]]
    nodes_expanded: int
    max_frontier: int
    elapsed_ms: float

    @property
    def depth(self) -> int:
        return len(self.solution_moves) if self.solution_moves is not None else -1


def is_solvable(board: Board) -> bool:
    """An 8-puzzle state is solvable iff the number of inversions is even."""
    tiles = [t for t in board if t != 0]
    inversions = sum(
        1
        for i in range(len(tiles))
        for j in range(i + 1, len(tiles))
        if tiles[i] > tiles[j]
    )
    return inversions % 2 == 0


def h_zero(_: Board) -> int:
    """Trivial admissible heuristic (reduces A* to Uniform-Cost Search)."""
    return 0


def h_misplaced(board: Board) -> int:
    """Count of non-blank tiles not in their goal position."""
    return sum(1 for idx, val in enumerate(board) if val != 0 and val != GOAL_BOARD[idx])


def h_manhattan(board: Board) -> int:
    """Sum of Manhattan distances of all non-blank tiles from their goal positions."""
    total = 0
    for idx, val in enumerate(board):
        if val == 0:
            continue
        r, c = divmod(idx, 3)
        gr, gc = GOAL_POSITIONS[val]
        total += abs(r - gr) + abs(c - gc)
    return total


def get_neighbors(board: Board) -> List[Tuple[str, Board]]:
    """Return valid (move_name, next_board) pairs by sliding a tile into the blank."""
    blank_idx = board.index(0)
    r, c = divmod(blank_idx, 3)
    neighbors: List[Tuple[str, Board]] = []

    moves = [("UP", -1, 0), ("DOWN", 1, 0), ("LEFT", 0, -1), ("RIGHT", 0, 1)]
    for name, dr, dc in moves:
        nr, nc = r + dr, c + dc
        if 0 <= nr < 3 and 0 <= nc < 3:
            swap_idx = nr * 3 + nc
            mutable = list(board)
            mutable[blank_idx], mutable[swap_idx] = mutable[swap_idx], mutable[blank_idx]
            neighbors.append((name, tuple(mutable)))
    return neighbors


def astar_8puzzle(
    start: Board,
    heuristic: Callable[[Board], int],
    heuristic_name: str,
) -> AStarResult:
    """Solve 8-puzzle from `start` using A* search with the given heuristic."""
    if not is_solvable(start):
        return AStarResult(heuristic_name, None, 0, 0, 0.0)

    t0 = time.perf_counter()
    counter = 0
    frontier: List[Tuple[int, int, int, Board, List[str]]] = [
        (heuristic(start), 0, counter, start, [])
    ]
    best_g: Dict[Board, int] = {start: 0}
    nodes_expanded = 0
    max_frontier = 1

    while frontier:
        max_frontier = max(max_frontier, len(frontier))
        _, g, _, current, path = heapq.heappop(frontier)

        if g > best_g.get(current, 10**9):
            continue

        if current == GOAL_BOARD:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            return AStarResult(heuristic_name, path, nodes_expanded, max_frontier, elapsed_ms)

        nodes_expanded += 1
        for move_name, nxt in get_neighbors(current):
            new_g = g + 1
            if new_g < best_g.get(nxt, 10**9):
                best_g[nxt] = new_g
                f = new_g + heuristic(nxt)
                counter += 1
                heapq.heappush(frontier, (f, new_g, counter, nxt, path + [move_name]))

    elapsed_ms = (time.perf_counter() - t0) * 1000
    return AStarResult(heuristic_name, None, nodes_expanded, max_frontier, elapsed_ms)


def format_board(board: Board) -> str:
    rows = []
    for r in range(0, 9, 3):
        row = " ".join(str(x) if x != 0 else "_" for x in board[r : r + 3])
        rows.append(row)
    return "\n".join(rows)


def main() -> None:
    puzzles: Dict[str, Board] = {
        "Easy (2 moves)": (1, 2, 3, 4, 5, 6, 0, 7, 8),
        "Medium (8 moves)": (1, 3, 6, 5, 0, 2, 4, 7, 8),
        "Hard (16 moves)": (4, 1, 2, 7, 5, 3, 8, 6, 0),
    }

    heuristics: List[Tuple[str, Callable[[Board], int]]] = [
        ("Zero (UCS)", h_zero),
        ("Misplaced Tiles", h_misplaced),
        ("Manhattan Dist", h_manhattan),
    ]

    for label, start_board in puzzles.items():
        print(f"=== 8-Puzzle Instance: {label} ===")
        print(format_board(start_board))
        print(f"{'Heuristic':<18} | {'Depth':<6} | {'Expanded':<9} | {'Max Frontier':<12} | {'Time (ms)':<9}")
        print("-" * 66)

        best_moves: Optional[List[str]] = None
        for name, fn in heuristics:
            res = astar_8puzzle(start_board, fn, name)
            print(
                f"{res.heuristic_name:<18} | {res.depth:<6} | {res.nodes_expanded:<9} | "
                f"{res.max_frontier:<12} | {res.elapsed_ms:<9.2f}"
            )
            if name == "Manhattan Dist":
                best_moves = res.solution_moves

        if best_moves is not None:
            print(f"Optimal Moves: {' -> '.join(best_moves)}")
        print()


if __name__ == "__main__":
    main()
