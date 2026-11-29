"""
Practical 2: Uninformed Search Algorithms (BFS, DFS, Uniform-Cost Search)
Course: Artificial Intelligence (01AI0511)

Implements:
1. Breadth-First Search (BFS)
2. Depth-First Search (DFS)
3. Uniform-Cost Search (UCS)
Evaluates and compares search cost (nodes expanded, max frontier size) and
path quality (step count, total path cost) on both a weighted graph and a 2D maze.
"""

from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple, TypeVar


State = TypeVar("State")


@dataclass
class SearchResult:
    """Holds the outcome and performance metrics of a search run."""

    algorithm: str
    path: Optional[List[object]]
    total_cost: float
    nodes_expanded: int
    max_frontier_size: int

    @property
    def steps(self) -> int:
        return len(self.path) - 1 if self.path else 0


class WeightedGraphProblem:
    """Weighted directed/undirected graph search problem."""

    def __init__(self, adjacency: Dict[str, List[Tuple[str, float]]], start: str, goal: str) -> None:
        self.adjacency = adjacency
        self.start = start
        self.goal = goal

    def is_goal(self, state: str) -> bool:
        return state == self.goal

    def neighbors(self, state: str) -> Iterable[Tuple[str, float]]:
        return self.adjacency.get(state, [])


class MazeProblem:
    """2D Grid Maze where '#' is a wall and '.' is passable (unit or weighted cost)."""

    def __init__(self, grid: List[str], start: Tuple[int, int], goal: Tuple[int, int]) -> None:
        self.grid = grid
        self.rows = len(grid)
        self.cols = len(grid[0]) if grid else 0
        self.start = start
        self.goal = goal

    def is_goal(self, state: Tuple[int, int]) -> bool:
        return state == self.goal

    def neighbors(self, state: Tuple[int, int]) -> Iterable[Tuple[Tuple[int, int], float]]:
        r, c = state
        for dr, dc in [(-1, 0), (0, 1), (1, 0), (0, -1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols and self.grid[nr][nc] != "#":
                yield (nr, nc), 1.0


def breadth_first_search(problem: object) -> SearchResult:
    """BFS: Explores shallowest nodes first; optimal for uniform step costs."""
    start = problem.start  # type: ignore[attr-defined]
    if problem.is_goal(start):  # type: ignore[attr-defined]
        return SearchResult("BFS", [start], 0.0, 0, 1)

    frontier: deque[Tuple[object, List[object], float]] = deque([(start, [start], 0.0)])
    explored: Set[object] = {start}
    nodes_expanded = 0
    max_frontier = 1

    while frontier:
        max_frontier = max(max_frontier, len(frontier))
        state, path, cost = frontier.popleft()
        nodes_expanded += 1

        for nxt, step_cost in problem.neighbors(state):  # type: ignore[attr-defined]
            if nxt in explored:
                continue
            new_path = path + [nxt]
            new_cost = cost + step_cost
            if problem.is_goal(nxt):  # type: ignore[attr-defined]
                return SearchResult("BFS", new_path, new_cost, nodes_expanded, max_frontier)
            explored.add(nxt)
            frontier.append((nxt, new_path, new_cost))

    return SearchResult("BFS", None, float("inf"), nodes_expanded, max_frontier)


def depth_first_search(problem: object) -> SearchResult:
    """DFS: Explores deepest nodes first using an explicit stack; not guaranteed optimal."""
    start = problem.start  # type: ignore[attr-defined]
    frontier: List[Tuple[object, List[object], float]] = [(start, [start], 0.0)]
    explored: Set[object] = set()
    nodes_expanded = 0
    max_frontier = 1

    while frontier:
        max_frontier = max(max_frontier, len(frontier))
        state, path, cost = frontier.pop()
        if state in explored:
            continue

        explored.add(state)
        nodes_expanded += 1

        if problem.is_goal(state):  # type: ignore[attr-defined]
            return SearchResult("DFS", path, cost, nodes_expanded, max_frontier)

        # Push in reverse so earlier neighbors are popped first
        neighbors = list(problem.neighbors(state))  # type: ignore[attr-defined]
        for nxt, step_cost in reversed(neighbors):
            if nxt not in explored:
                frontier.append((nxt, path + [nxt], cost + step_cost))

    return SearchResult("DFS", None, float("inf"), nodes_expanded, max_frontier)


def uniform_cost_search(problem: object) -> SearchResult:
    """UCS: Expands lowest cumulative path-cost node first; optimal for positive edge costs."""
    start = problem.start  # type: ignore[attr-defined]
    counter = 0
    frontier: List[Tuple[float, int, object, List[object]]] = [(0.0, counter, start, [start])]
    best_cost: Dict[object, float] = {start: 0.0}
    nodes_expanded = 0
    max_frontier = 1

    while frontier:
        max_frontier = max(max_frontier, len(frontier))
        cost, _, state, path = heapq.heappop(frontier)

        if cost > best_cost.get(state, float("inf")):
            continue

        nodes_expanded += 1
        if problem.is_goal(state):  # type: ignore[attr-defined]
            return SearchResult("UCS", path, cost, nodes_expanded, max_frontier)

        for nxt, step_cost in problem.neighbors(state):  # type: ignore[attr-defined]
            new_cost = cost + step_cost
            if new_cost < best_cost.get(nxt, float("inf")):
                best_cost[nxt] = new_cost
                counter += 1
                heapq.heappush(frontier, (new_cost, counter, nxt, path + [nxt]))

    return SearchResult("UCS", None, float("inf"), nodes_expanded, max_frontier)


def print_comparison(title: str, results: List[SearchResult]) -> None:
    print(f"=== {title} ===")
    print(f"{'Algorithm':<10} | {'Steps':<6} | {'Path Cost':<10} | {'Expanded':<9} | {'Max Frontier':<12} | Path")
    print("-" * 85)
    for res in results:
        path_str = " -> ".join(str(p) for p in res.path) if res.path else "No path"
        print(
            f"{res.algorithm:<10} | {res.steps:<6} | {res.total_cost:<10.1f} | "
            f"{res.nodes_expanded:<9} | {res.max_frontier_size:<12} | {path_str}"
        )
    print()


def main() -> None:
    # 1. Weighted Graph Problem (demonstrates BFS vs UCS difference on non-uniform costs)
    graph_adj = {
        "S": [("A", 1), ("B", 5)],
        "A": [("C", 2), ("D", 10)],
        "B": [("G", 2)],
        "C": [("D", 1), ("E", 3)],
        "D": [("G", 1)],
        "E": [("G", 4)],
        "G": [],
    }
    graph_problem = WeightedGraphProblem(graph_adj, start="S", goal="G")
    graph_results = [
        breadth_first_search(graph_problem),
        depth_first_search(graph_problem),
        uniform_cost_search(graph_problem),
    ]
    print_comparison("Weighted Graph Search (S -> G)", graph_results)

    # 2. 2D Maze Problem
    maze_grid = [
        "S..#...",
        ".#.#.#.",
        ".#...#.",
        ".###.#.",
        ".....#G",
    ]
    maze_problem = MazeProblem(maze_grid, start=(0, 0), goal=(4, 6))
    maze_results = [
        breadth_first_search(maze_problem),
        depth_first_search(maze_problem),
        uniform_cost_search(maze_problem),
    ]
    print_comparison("2D Maze Search (5x7 Grid)", maze_results)


if __name__ == "__main__":
    main()

