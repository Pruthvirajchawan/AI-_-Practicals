"""
Practical 9: STRIPS & Goal-Stack Planning for Blocks World
Course: Artificial Intelligence (01AI0511)

Implements:
1. STRIPS Operator schema (preconditions, add_list, delete_list).
2. Blocks World domain operators: Pickup, Putdown, Stack, Unstack.
3. Goal-Stack Planner supporting conjunctive subgoals and action execution.
4. Verification on a standard rearrangement problem and the Sussman Anomaly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, List, Optional, Set, Tuple


Predicate = Tuple[str, ...]  # e.g., ("ON", "A", "B"), ("CLEAR", "A"), ("ARMEMPTY",)


@dataclass(frozen=True)
class STRIPSOperator:
    """STRIPS action with preconditions, add-list, and delete-list."""

    name: str
    preconditions: FrozenSet[Predicate]
    add_list: FrozenSet[Predicate]
    delete_list: FrozenSet[Predicate]

    def is_applicable(self, state: Set[Predicate]) -> bool:
        return self.preconditions.issubset(state)

    def apply(self, state: Set[Predicate]) -> Set[Predicate]:
        new_state = set(state)
        new_state.difference_update(self.delete_list)
        new_state.update(self.add_list)
        return new_state


def generate_blocks_operators(blocks: List[str]) -> List[STRIPSOperator]:
    """Instantiate ground STRIPS operators for all blocks."""
    ops: List[STRIPSOperator] = []
    for x in blocks:
        # PICKUP(x) from table
        ops.append(
            STRIPSOperator(
                name=f"PICKUP({x})",
                preconditions=frozenset({("ONTABLE", x), ("CLEAR", x), ("ARMEMPTY",)}),
                add_list=frozenset({("HOLDING", x)}),
                delete_list=frozenset({("ONTABLE", x), ("CLEAR", x), ("ARMEMPTY",)}),
            )
        )
        # PUTDOWN(x) onto table
        ops.append(
            STRIPSOperator(
                name=f"PUTDOWN({x})",
                preconditions=frozenset({("HOLDING", x)}),
                add_list=frozenset({("ONTABLE", x), ("CLEAR", x), ("ARMEMPTY",)}),
                delete_list=frozenset({("HOLDING", x)}),
            )
        )
        for y in blocks:
            if x == y:
                continue
            # STACK(x, y)
            ops.append(
                STRIPSOperator(
                    name=f"STACK({x}, {y})",
                    preconditions=frozenset({("HOLDING", x), ("CLEAR", y)}),
                    add_list=frozenset({("ON", x, y), ("CLEAR", x), ("ARMEMPTY",)}),
                    delete_list=frozenset({("HOLDING", x), ("CLEAR", y)}),
                )
            )
            # UNSTACK(x, y)
            ops.append(
                STRIPSOperator(
                    name=f"UNSTACK({x}, {y})",
                    preconditions=frozenset({("ON", x, y), ("CLEAR", x), ("ARMEMPTY",)}),
                    add_list=frozenset({("HOLDING", x), ("CLEAR", y)}),
                    delete_list=frozenset({("ON", x, y), ("CLEAR", x), ("ARMEMPTY",)}),
                )
            )
    return ops


class GoalStackPlanner:
    """
    Goal-Stack Planner for STRIPS domains.
    Pushes goal conjunctions and individual subgoals onto a stack, selects
    relevant operators that achieve unsatisfied subgoals, and executes them
    once preconditions are met.
    """

    def __init__(self, operators: List[STRIPSOperator]) -> None:
        self.operators = operators

    def _choose_operator(
        self, goal: Predicate, state: Set[Predicate]
    ) -> Optional[STRIPSOperator]:
        candidates = [op for op in self.operators if goal in op.add_list]
        if not candidates:
            return None
        # Prefer operators with more preconditions already satisfied in current state
        return max(candidates, key=lambda op: len(op.preconditions.intersection(state)))

    def plan(
        self,
        initial_state: Set[Predicate],
        goals: List[Predicate],
        max_steps: int = 100,
    ) -> List[STRIPSOperator]:
        state = set(initial_state)
        plan: List[STRIPSOperator] = []

        # Stack items are ("GOAL_LIST", list), ("GOAL", pred), or ("OP", operator)
        stack: List[Tuple[str, object]] = [("GOAL_LIST", list(goals))]
        for g in reversed(goals):
            stack.append(("GOAL", g))

        steps = 0
        while stack and steps < max_steps:
            steps += 1
            kind, item = stack.pop()

            if kind == "GOAL_LIST":
                goal_list = item  # type: ignore[assignment]
                unsatisfied = [g for g in goal_list if g not in state]
                if unsatisfied:
                    stack.append(("GOAL_LIST", goal_list))
                    for g in reversed(unsatisfied):
                        stack.append(("GOAL", g))

            elif kind == "GOAL":
                pred = item  # type: ignore[assignment]
                if pred in state:
                    continue
                op = self._choose_operator(pred, state)
                if op is None:
                    raise RuntimeError(f"No operator can achieve goal {pred}")
                stack.append(("OP", op))
                stack.append(("GOAL_LIST", list(op.preconditions)))
                for pre in reversed(list(op.preconditions)):
                    if pre not in state:
                        stack.append(("GOAL", pre))

            elif kind == "OP":
                op = item  # type: ignore[assignment]
                if op.is_applicable(state):
                    state = op.apply(state)
                    plan.append(op)

        if not all(g in state for g in goals):
            raise RuntimeError("Planner reached step limit before achieving all goals.")
        return plan


class STRIPSStateSpacePlanner:
    """
    Forward State-Space BFS Planner for STRIPS operators.
    Handles non-linear goal interactions such as the Sussman Anomaly.
    """

    def __init__(self, operators: List[STRIPSOperator]) -> None:
        self.operators = operators

    def plan(
        self, initial_state: Set[Predicate], goals: List[Predicate]
    ) -> List[STRIPSOperator]:
        from collections import deque

        start = frozenset(initial_state)
        goal_set = frozenset(goals)
        if goal_set.issubset(start):
            return []

        queue: deque[Tuple[FrozenSet[Predicate], List[STRIPSOperator]]] = deque([(start, [])])
        visited: Set[FrozenSet[Predicate]] = {start}

        while queue:
            state, path = queue.popleft()
            for op in self.operators:
                if op.is_applicable(set(state)):
                    nxt = frozenset(op.apply(set(state)))
                    if nxt in visited:
                        continue
                    new_path = path + [op]
                    if goal_set.issubset(nxt):
                        return new_path
                    visited.add(nxt)
                    queue.append((nxt, new_path))

        raise RuntimeError("No STRIPS plan found.")


def run_problem(
    title: str,
    blocks: List[str],
    init: Set[Predicate],
    goals: List[Predicate],
    use_state_space: bool = False,
) -> None:
    print(f"=== {title} ===")
    print("Initial State:", sorted(init))
    print("Goal State   :", goals)

    ops = generate_blocks_operators(blocks)
    planner: object = STRIPSStateSpacePlanner(ops) if use_state_space else GoalStackPlanner(ops)
    plan = planner.plan(init, goals)  # type: ignore[attr-defined]

    print(f"Plan Found ({len(plan)} steps):")
    for idx, op in enumerate(plan, start=1):
        print(f"  {idx}. {op.name}")
    print()


def main() -> None:
    # Problem 1: Goal-Stack Planner on decomposable Blocks World stacking
    run_problem(
        "Goal-Stack Planner: Stack A on B on C",
        ["A", "B", "C"],
        init={
            ("ONTABLE", "A"), ("ONTABLE", "B"), ("ONTABLE", "C"),
            ("CLEAR", "A"), ("CLEAR", "B"), ("CLEAR", "C"),
            ("ARMEMPTY",),
        },
        goals=[("ON", "B", "C"), ("ON", "A", "B")],
        use_state_space=False,
    )

    # Problem 2: STRIPS State-Space Planner on the classic Sussman Anomaly
    run_problem(
        "STRIPS State-Space Planner: Sussman Anomaly",
        ["A", "B", "C"],
        init={
            ("ONTABLE", "A"), ("ONTABLE", "B"), ("ON", "C", "A"),
            ("CLEAR", "C"), ("CLEAR", "B"), ("ARMEMPTY",),
        },
        goals=[("ON", "A", "B"), ("ON", "B", "C")],
        use_state_space=True,
    )


if __name__ == "__main__":
    main()
