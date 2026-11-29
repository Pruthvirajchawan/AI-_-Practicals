"""
Practical 1: Python Environment Setup & Intelligent Agents
Course: Artificial Intelligence (01AI0511)

Implements:
1. Python AI environment verification (version, platform, key libraries).
2. A 2D Grid Vacuum Cleaner toy environment with obstacles and dirt.
3. Simple Reflex Agent (condition-action rules based on current percept).
4. Goal-Based Agent (maintains internal state/goal and plans shortest BFS path).
5. Performance comparison between both agent architectures.
"""

from __future__ import annotations

import importlib.util
import platform
import sys
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple


Position = Tuple[int, int]


class Action(Enum):
    """Actions available to the vacuum cleaner agent."""

    UP = "UP"
    DOWN = "DOWN"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    SUCK = "SUCK"
    NO_OP = "NO_OP"


ACTION_DELTAS: Dict[Action, Tuple[int, int]] = {
    Action.UP: (-1, 0),
    Action.DOWN: (1, 0),
    Action.LEFT: (0, -1),
    Action.RIGHT: (0, 1),
}


@dataclass(frozen=True)
class Percept:
    """Percept received by an agent at a given step."""

    position: Position
    is_dirty: bool
    neighbors_clear: Dict[Action, bool]


class VacuumGridEnvironment:
    """2D toy grid environment with dirty cells and optional obstacles."""

    def __init__(
        self,
        rows: int,
        cols: int,
        dirty_cells: Set[Position],
        obstacles: Optional[Set[Position]] = None,
        start_pos: Position = (0, 0),
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.initial_dirt = set(dirty_cells)
        self.dirty_cells = set(dirty_cells)
        self.obstacles = set(obstacles or set())
        self.agent_pos = start_pos
        self.steps_taken = 0
        self.cleaned_count = 0
        self.performance_score = 0

    def in_bounds(self, pos: Position) -> bool:
        r, c = pos
        return 0 <= r < self.rows and 0 <= c < self.cols

    def is_passable(self, pos: Position) -> bool:
        return self.in_bounds(pos) and pos not in self.obstacles

    def get_percept(self) -> Percept:
        neighbors_clear: Dict[Action, bool] = {}
        for action, (dr, dc) in ACTION_DELTAS.items():
            nxt = (self.agent_pos[0] + dr, self.agent_pos[1] + dc)
            neighbors_clear[action] = self.is_passable(nxt)

        return Percept(
            position=self.agent_pos,
            is_dirty=self.agent_pos in self.dirty_cells,
            neighbors_clear=neighbors_clear,
        )

    def step(self, action: Action) -> None:
        """Execute one action and update environment state and performance."""
        self.steps_taken += 1

        if action == Action.NO_OP:
            return

        if action == Action.SUCK:
            if self.agent_pos in self.dirty_cells:
                self.dirty_cells.remove(self.agent_pos)
                self.cleaned_count += 1
                self.performance_score += 10
            else:
                self.performance_score -= 1
            return

        dr, dc = ACTION_DELTAS[action]
        nxt = (self.agent_pos[0] + dr, self.agent_pos[1] + dc)
        if self.is_passable(nxt):
            self.agent_pos = nxt
        self.performance_score -= 1  # Movement / energy cost

    def is_clean(self) -> bool:
        return len(self.dirty_cells) == 0


class SimpleReflexAgent:
    """
    Simple Reflex Agent:
    Selects actions solely from the current percept using condition-action rules
    and a deterministic patrol order when the current cell is clean.
    """

    def __init__(self) -> None:
        self._patrol_order = [Action.RIGHT, Action.DOWN, Action.LEFT, Action.UP]
        self._last_dir_idx = 0

    def select_action(self, percept: Percept) -> Action:
        if percept.is_dirty:
            return Action.SUCK

        for offset in range(len(self._patrol_order)):
            idx = (self._last_dir_idx + offset) % len(self._patrol_order)
            candidate = self._patrol_order[idx]
            if percept.neighbors_clear.get(candidate, False):
                self._last_dir_idx = idx
                return candidate

        return Action.NO_OP


class GoalBasedAgent:
    """
    Goal-Based Agent:
    Maintains a model of the grid and a goal set of remaining dirty cells.
    Uses BFS to plan shortest paths toward the nearest dirty cell, and halts
    with NO_OP once the goal (all cells clean) is achieved.
    """

    def __init__(
        self,
        rows: int,
        cols: int,
        known_dirty: Set[Position],
        obstacles: Set[Position],
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.remaining_dirt = set(known_dirty)
        self.obstacles = set(obstacles)
        self._planned_actions: deque[Action] = deque()

    def _plan_to_nearest_dirt(self, start: Position) -> deque[Action]:
        queue: deque[Tuple[Position, List[Action]]] = deque([(start, [])])
        visited: Set[Position] = {start}
        moves = [Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT]

        while queue:
            pos, path = queue.popleft()
            if pos in self.remaining_dirt:
                return deque(path)

            for action in moves:
                dr, dc = ACTION_DELTAS[action]
                nxt = (pos[0] + dr, pos[1] + dc)
                if (
                    0 <= nxt[0] < self.rows
                    and 0 <= nxt[1] < self.cols
                    and nxt not in self.obstacles
                    and nxt not in visited
                ):
                    visited.add(nxt)
                    queue.append((nxt, path + [action]))

        return deque()

    def select_action(self, percept: Percept) -> Action:
        if percept.is_dirty:
            self.remaining_dirt.discard(percept.position)
            self._planned_actions.clear()
            return Action.SUCK

        if not self.remaining_dirt:
            return Action.NO_OP

        if not self._planned_actions:
            self._planned_actions = self._plan_to_nearest_dirt(percept.position)

        if self._planned_actions:
            return self._planned_actions.popleft()

        return Action.NO_OP


def check_python_environment() -> None:
    """Display Python and AI package readiness."""
    print("=== Python AI Environment Check ===")
    print(f"Python Version : {sys.version.split()[0]}")
    print(f"Platform       : {platform.system()} {platform.release()}")

    packages = ["numpy", "pandas", "matplotlib", "scipy", "sklearn"]
    for pkg in packages:
        status = "Installed" if importlib.util.find_spec(pkg) else "Not installed"
        print(f"  - {pkg:<12}: {status}")
    print()


def run_simulation(agent_name: str, env: VacuumGridEnvironment, agent: object, max_steps: int = 40) -> None:
    """Run an agent in the environment and print summary metrics."""
    for _ in range(max_steps):
        percept = env.get_percept()
        action = agent.select_action(percept)  # type: ignore[attr-defined]
        if action == Action.NO_OP and env.is_clean():
            break
        env.step(action)

    print(f"[{agent_name}]")
    print(f"  Steps Taken      : {env.steps_taken}")
    print(f"  Cells Cleaned    : {env.cleaned_count}/{len(env.initial_dirt)}")
    print(f"  Remaining Dirt   : {len(env.dirty_cells)}")
    print(f"  Performance Score: {env.performance_score}")
    print()


def main() -> None:
    check_python_environment()

    rows, cols = 4, 4
    dirty_cells = {(0, 2), (1, 1), (2, 3), (3, 0)}
    obstacles = {(1, 2), (2, 1)}
    start = (0, 0)

    print("=== Toy Environment: 4x4 Vacuum Grid ===")
    print(f"Start: {start}, Dirty Cells: {sorted(dirty_cells)}, Obstacles: {sorted(obstacles)}\n")

    reflex_env = VacuumGridEnvironment(rows, cols, dirty_cells, obstacles, start)
    reflex_agent = SimpleReflexAgent()
    run_simulation("Simple Reflex Agent", reflex_env, reflex_agent)

    goal_env = VacuumGridEnvironment(rows, cols, dirty_cells, obstacles, start)
    goal_agent = GoalBasedAgent(rows, cols, dirty_cells, obstacles)
    run_simulation("Goal-Based Agent", goal_env, goal_agent)


if __name__ == "__main__":
    main()
