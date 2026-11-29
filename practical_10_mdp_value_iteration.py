"""
Practical 10: Markov Decision Process (Value Iteration & Policy Iteration)
Course: Artificial Intelligence (01AI0511)

Implements:
1. Classic 4x3 Stochastic Grid World MDP (Russell & Norvig):
   - Living reward = -0.04 per step
   - Terminal states: (0, 3) -> +1.0, (1, 3) -> -1.0
   - Wall at (1, 1)
   - Stochastic transitions: 0.8 intended direction, 0.1 left, 0.1 right
2. Value Iteration algorithm.
3. Policy Iteration algorithm (Policy Evaluation + Policy Improvement).
4. Formatted Utility Grid U(s) and Optimal Policy pi*(s) output.
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np


State = Tuple[int, int]
ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]
ACTION_DELTAS: Dict[str, Tuple[int, int]] = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
}
PERPENDICULAR: Dict[str, Tuple[str, str]] = {
    "UP": ("LEFT", "RIGHT"),
    "DOWN": ("RIGHT", "LEFT"),
    "LEFT": ("DOWN", "UP"),
    "RIGHT": ("UP", "DOWN"),
}
ARROWS = {"UP": "↑", "DOWN": "↓", "LEFT": "←", "RIGHT": "→"}


class GridWorldMDP:
    """Stochastic 4x3 Grid World MDP."""

    def __init__(self, gamma: float = 0.99, step_reward: float = -0.04) -> None:
        self.rows = 3
        self.cols = 4
        self.gamma = gamma
        self.step_reward = step_reward
        self.wall = (1, 1)
        self.terminals: Dict[State, float] = {(0, 3): 1.0, (1, 3): -1.0}
        self.states: List[State] = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if (r, c) != self.wall
        ]

    def reward(self, state: State) -> float:
        return self.terminals.get(state, self.step_reward)

    def _move(self, state: State, action: str) -> State:
        dr, dc = ACTION_DELTAS[action]
        nr, nc = state[0] + dr, state[1] + dc
        if 0 <= nr < self.rows and 0 <= nc < self.cols and (nr, nc) != self.wall:
            return (nr, nc)
        return state

    def transitions(self, state: State, action: str) -> List[Tuple[float, State]]:
        if state in self.terminals:
            return [(1.0, state)]
        left_act, right_act = PERPENDICULAR[action]
        return [
            (0.8, self._move(state, action)),
            (0.1, self._move(state, left_act)),
            (0.1, self._move(state, right_act)),
        ]


def expected_utility(mdp: GridWorldMDP, state: State, action: str, U: Dict[State, float]) -> float:
    return sum(prob * U[nxt] for prob, nxt in mdp.transitions(state, action))


def value_iteration(
    mdp: GridWorldMDP, epsilon: float = 1e-4
) -> Tuple[Dict[State, float], Dict[State, str], int]:
    U: Dict[State, float] = {s: mdp.terminals.get(s, 0.0) for s in mdp.states}
    iterations = 0

    while True:
        iterations += 1
        U_next = dict(U)
        delta = 0.0
        for s in mdp.states:
            if s in mdp.terminals:
                continue
            best_q = max(expected_utility(mdp, s, a, U) for a in ACTIONS)
            U_next[s] = mdp.reward(s) + mdp.gamma * best_q
            delta = max(delta, abs(U_next[s] - U[s]))
        U = U_next
        if delta < epsilon * (1 - mdp.gamma) / mdp.gamma:
            break

    policy: Dict[State, str] = {}
    for s in mdp.states:
        if s not in mdp.terminals:
            policy[s] = max(ACTIONS, key=lambda a: expected_utility(mdp, s, a, U))
    return U, policy, iterations


def policy_iteration(mdp: GridWorldMDP) -> Tuple[Dict[State, float], Dict[State, str], int]:
    policy: Dict[State, str] = {
        s: "RIGHT" for s in mdp.states if s not in mdp.terminals
    }
    U: Dict[State, float] = {s: mdp.terminals.get(s, 0.0) for s in mdp.states}
    iterations = 0

    while True:
        iterations += 1
        # Policy Evaluation (iterative)
        for _ in range(50):
            for s in mdp.states:
                if s in mdp.terminals:
                    continue
                U[s] = mdp.reward(s) + mdp.gamma * expected_utility(mdp, s, policy[s], U)

        # Policy Improvement
        unchanged = True
        for s in mdp.states:
            if s in mdp.terminals:
                continue
            best_a = max(ACTIONS, key=lambda a: expected_utility(mdp, s, a, U))
            if expected_utility(mdp, s, best_a, U) > expected_utility(mdp, s, policy[s], U) + 1e-9:
                policy[s] = best_a
                unchanged = False

        if unchanged:
            break

    return U, policy, iterations


def print_grid(mdp: GridWorldMDP, U: Dict[State, float], policy: Dict[State, str]) -> None:
    print("State Utilities U(s):")
    for r in range(mdp.rows):
        row_cells = []
        for c in range(mdp.cols):
            if (r, c) == mdp.wall:
                row_cells.append("  WALL  ")
            else:
                row_cells.append(f"{U[(r, c)]:+7.3f} ")
        print(" | ".join(row_cells))

    print("\nOptimal Policy pi*(s):")
    for r in range(mdp.rows):
        row_cells = []
        for c in range(mdp.cols):
            if (r, c) == mdp.wall:
                row_cells.append("  #  ")
            elif (r, c) in mdp.terminals:
                row_cells.append(f"{mdp.terminals[(r, c)]:+4.1f} ")
            else:
                row_cells.append(f"  {ARROWS[policy[(r, c)]]}  ")
        print(" | ".join(row_cells))


def main() -> None:
    mdp = GridWorldMDP(gamma=0.99, step_reward=-0.04)

    U_vi, pi_vi, iters_vi = value_iteration(mdp)
    print(f"=== Value Iteration (Converged in {iters_vi} iterations) ===")
    print_grid(mdp, U_vi, pi_vi)

    U_pi, pi_pi, iters_pi = policy_iteration(mdp)
    print(f"\n=== Policy Iteration (Converged in {iters_pi} policy-improvement steps) ===")
    max_diff = float(np.max([abs(U_vi[s] - U_pi[s]) for s in mdp.states]))
    policies_match = all(pi_vi[s] == pi_pi[s] for s in pi_vi)
    print(f"Max Utility Difference vs VI : {max_diff:.6f}")
    print(f"Optimal Policies Identical   : {policies_match}")


if __name__ == "__main__":
    main()

