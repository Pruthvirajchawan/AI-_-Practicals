"""
Practical 6: Constraint Satisfaction Problem (CSP) Solver
Course: Artificial Intelligence (01AI0511)

Implements:
1. Backtracking search with configurable heuristics:
   - MRV (Minimum Remaining Values) variable ordering
   - LCV (Least Constraining Value) value ordering
   - AC-3 (Arc Consistency) & Forward Checking
2. Applications:
   - Australia Map Coloring
   - N-Queens (N=8)
3. Performance comparison: Plain Backtracking vs MRV + AC-3.
"""

from __future__ import annotations

import copy
import time
from collections import deque
from typing import Callable, Dict, List, Optional, Tuple


ConstraintFn = Callable[[object, object], bool]


class CSP:
    """Generic binary Constraint Satisfaction Problem."""

    def __init__(
        self,
        variables: List[object],
        domains: Dict[object, List[object]],
        neighbors: Dict[object, List[object]],
        constraint: ConstraintFn,
    ) -> None:
        self.variables = variables
        self.domains = {v: list(domains[v]) for v in variables}
        self.neighbors = neighbors
        self.constraint = constraint
        self.backtracks = 0
        self.assignments_tried = 0

    def is_consistent(self, var: object, val: object, assignment: Dict[object, object]) -> bool:
        for nb in self.neighbors[var]:
            if nb in assignment and not self.constraint(val, assignment[nb]):
                return False
        return True


def ac3(csp: CSP, domains: Dict[object, List[object]]) -> bool:
    """Enforce arc consistency; return False if any domain becomes empty."""
    queue: deque[Tuple[object, object]] = deque(
        (xi, xj) for xi in csp.variables for xj in csp.neighbors[xi]
    )
    while queue:
        xi, xj = queue.popleft()
        if revise(csp, domains, xi, xj):
            if not domains[xi]:
                return False
            for xk in csp.neighbors[xi]:
                if xk != xj:
                    queue.append((xk, xi))
    return True


def revise(
    csp: CSP,
    domains: Dict[object, List[object]],
    xi: object,
    xj: object,
) -> bool:
    revised = False
    for x in list(domains[xi]):
        if not any(csp.constraint(x, y) for y in domains[xj]):
            domains[xi].remove(x)
            revised = True
    return revised


def select_unassigned_variable(
    csp: CSP,
    assignment: Dict[object, object],
    domains: Dict[object, List[object]],
    use_mrv: bool,
) -> object:
    unassigned = [v for v in csp.variables if v not in assignment]
    if not use_mrv:
        return unassigned[0]
    return min(unassigned, key=lambda v: (len(domains[v]), -len(csp.neighbors[v])))


def order_domain_values(
    csp: CSP,
    var: object,
    assignment: Dict[object, object],
    domains: Dict[object, List[object]],
    use_lcv: bool,
) -> List[object]:
    if not use_lcv:
        return list(domains[var])

    def conflicts(val: object) -> int:
        count = 0
        for nb in csp.neighbors[var]:
            if nb not in assignment:
                count += sum(1 for nb_val in domains[nb] if not csp.constraint(val, nb_val))
        return count

    return sorted(domains[var], key=conflicts)


def solve_csp(
    csp: CSP,
    use_mrv: bool = True,
    use_lcv: bool = True,
    use_ac3: bool = True,
) -> Optional[Dict[object, object]]:
    """Solve CSP using backtracking with optional MRV, LCV, and AC-3."""
    csp.backtracks = 0
    csp.assignments_tried = 0
    domains = copy.deepcopy(csp.domains)

    if use_ac3 and not ac3(csp, domains):
        return None

    def backtrack(assignment: Dict[object, object], curr_domains: Dict[object, List[object]]) -> Optional[Dict[object, object]]:
        if len(assignment) == len(csp.variables):
            return assignment

        var = select_unassigned_variable(csp, assignment, curr_domains, use_mrv)
        for val in order_domain_values(csp, var, assignment, curr_domains, use_lcv):
            csp.assignments_tried += 1
            if csp.is_consistent(var, val, assignment):
                assignment[var] = val
                next_domains = copy.deepcopy(curr_domains)
                next_domains[var] = [val]

                ok = True
                if use_ac3:
                    ok = ac3(csp, next_domains)

                if ok:
                    result = backtrack(assignment, next_domains)
                    if result is not None:
                        return result

                del assignment[var]
                csp.backtracks += 1

        return None

    return backtrack({}, domains)


def build_australia_map_csp() -> CSP:
    variables = ["WA", "NT", "SA", "Q", "NSW", "V", "T"]
    colors = ["Red", "Green", "Blue"]
    domains = {v: list(colors) for v in variables}
    neighbors = {
        "WA": ["NT", "SA"],
        "NT": ["WA", "SA", "Q"],
        "SA": ["WA", "NT", "Q", "NSW", "V"],
        "Q": ["NT", "SA", "NSW"],
        "NSW": ["Q", "SA", "V"],
        "V": ["SA", "NSW"],
        "T": [],
    }
    return CSP(variables, domains, neighbors, lambda a, b: a != b)


def build_nqueens_csp(n: int = 8) -> CSP:
    variables = list(range(n))  # column index -> row position
    domains = {c: list(range(n)) for c in variables}
    neighbors = {c: [other for other in variables if other != c] for c in variables}

    # Note: binary constraint needs column indices, so we encode (col, row) in domain values
    encoded_domains = {c: [(c, r) for r in range(n)] for c in variables}

    def queens_safe(pos1: object, pos2: object) -> bool:
        c1, r1 = pos1  # type: ignore[misc]
        c2, r2 = pos2  # type: ignore[misc]
        return r1 != r2 and abs(c1 - c2) != abs(r1 - r2)

    return CSP(variables, encoded_domains, neighbors, queens_safe)


def run_benchmark(label: str, builder: Callable[[], CSP]) -> None:
    print(f"=== {label} ===")
    configs = [
        ("Plain Backtracking", False, False, False),
        ("MRV + LCV + AC-3", True, True, True),
    ]
    solution_sample: Optional[Dict[object, object]] = None
    for name, mrv, lcv, use_ac3 in configs:
        csp = builder()
        t0 = time.perf_counter()
        sol = solve_csp(csp, use_mrv=mrv, use_lcv=lcv, use_ac3=use_ac3)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        print(
            f"  {name:<20} | Solved={sol is not None} | Tried={csp.assignments_tried:<5} | "
            f"Backtracks={csp.backtracks:<4} | Time={elapsed_ms:.2f} ms"
        )
        if solution_sample is None and sol is not None:
            solution_sample = sol
    print(f"  Sample Solution: {solution_sample}\n")


def main() -> None:
    run_benchmark("Australia Map Coloring (3-Color)", build_australia_map_csp)
    run_benchmark("8-Queens Problem", lambda: build_nqueens_csp(8))


if __name__ == "__main__":
    main()

