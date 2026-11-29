"""
Practical 11: Logical Representation & Inference (Propositional & First-Order Logic)
Course: Artificial Intelligence (01AI0511)

Implements:
1. Propositional Logic Resolution Refutation:
   - Represents a real-world Smart Home Security KB in CNF clauses.
   - Proves entailment (KB |= query) by deriving the empty clause [].
2. First-Order Logic (FOL) Unification & Forward Chaining:
   - Represents University Course Eligibility rules with predicates and variables.
   - Performs unification and derives all entailed conclusions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Set, Tuple


# ============================================================================
# Part 1: Propositional Logic Resolution
# ============================================================================

Literal = str  # e.g., "Smoke" or "~Smoke"
Clause = FrozenSet[Literal]


def negate_literal(lit: Literal) -> Literal:
    return lit[1:] if lit.startswith("~") else f"~{lit}"


def resolve_pair(c1: Clause, c2: Clause) -> List[Clause]:
    """Return all resolvents obtained by resolving complementary literals in c1 and c2."""
    resolvents: List[Clause] = []
    for lit in c1:
        comp = negate_literal(lit)
        if comp in c2:
            new_clause = (c1 - {lit}) | (c2 - {comp})
            # Discard tautologies (contain both P and ~P)
            if not any(negate_literal(x) in new_clause for x in new_clause):
                resolvents.append(frozenset(new_clause))
    return resolvents


def pl_resolution(kb_clauses: List[Clause], query_literal: Literal) -> Tuple[bool, List[str]]:
    """
    Prove KB |= query_literal by refutation:
    Add ~query_literal to KB and derive the empty clause.
    """
    clauses: Set[Clause] = set(kb_clauses)
    neg_query = frozenset({negate_literal(query_literal)})
    clauses.add(neg_query)

    trace: List[str] = [f"Added negated query: {set(neg_query)}"]
    new: Set[Clause] = set()

    while True:
        clause_list = list(clauses)
        for i in range(len(clause_list)):
            for j in range(i + 1, len(clause_list)):
                for resolvent in resolve_pair(clause_list[i], clause_list[j]):
                    if not resolvent:
                        trace.append(
                            f"Resolved {set(clause_list[i])} & {set(clause_list[j])} -> EMPTY CLAUSE []"
                        )
                        return True, trace
                    if resolvent not in clauses and resolvent not in new:
                        trace.append(
                            f"Resolved {set(clause_list[i])} & {set(clause_list[j])} -> {set(resolvent)}"
                        )
                        new.add(resolvent)

        if new.issubset(clauses):
            return False, trace
        clauses.update(new)


# ============================================================================
# Part 2: First-Order Logic (Unification & Forward Chaining)
# ============================================================================

Term = str  # Variable if lowercase/starts with '?', Constant if capitalized
Subst = Dict[str, Term]


@dataclass(frozen=True)
class Atom:
    predicate: str
    args: Tuple[Term, ...]

    def substitute(self, theta: Subst) -> "Atom":
        return Atom(self.predicate, tuple(theta.get(a, a) for a in self.args))

    def __str__(self) -> str:
        return f"{self.predicate}({', '.join(self.args)})"


@dataclass(frozen=True)
class DefiniteClause:
    premises: Tuple[Atom, ...]
    conclusion: Atom


def is_variable(term: Term) -> bool:
    return term.startswith("?")


def unify_atoms(a1: Atom, a2: Atom, theta: Optional[Subst] = None) -> Optional[Subst]:
    """Standard FOL unification for atomic predicates."""
    if theta is None:
        theta = {}
    if a1.predicate != a2.predicate or len(a1.args) != len(a2.args):
        return None

    curr = dict(theta)
    for t1, t2 in zip(a1.args, a2.args):
        v1 = curr.get(t1, t1)
        v2 = curr.get(t2, t2)
        if v1 == v2:
            continue
        if is_variable(v1):
            curr[v1] = v2
        elif is_variable(v2):
            curr[v2] = v1
        else:
            return None
    return curr


def fol_forward_chain(facts: Set[Atom], rules: List[DefiniteClause]) -> Set[Atom]:
    """Derive all ground atoms entailed by facts and Horn rules."""
    inferred = set(facts)
    changed = True

    while changed:
        changed = False
        for rule in rules:
            # Match premises sequentially against known facts
            substitutions: List[Subst] = [{}]
            for prem in rule.premises:
                next_subs: List[Subst] = []
                for theta in substitutions:
                    inst_prem = prem.substitute(theta)
                    for fact in inferred:
                        unified = unify_atoms(inst_prem, fact, theta)
                        if unified is not None:
                            next_subs.append(unified)
                substitutions = next_subs

            for theta in substitutions:
                new_fact = rule.conclusion.substitute(theta)
                if new_fact not in inferred:
                    inferred.add(new_fact)
                    changed = True
    return inferred


def main() -> None:
    # Part 1 Demo: Smart Home Fire & Evacuation Logic
    # Rules:
    #   1. Smoke -> FireSensor          (~Smoke v FireSensor)
    #   2. FireSensor -> Alarm          (~FireSensor v Alarm)
    #   3. Alarm & Night -> Evacuate    (~Alarm v ~Night v Evacuate)
    #   Facts: Smoke, Night
    print("=== Part 1: Propositional Logic Resolution ===")
    kb = [
        frozenset({"~Smoke", "FireSensor"}),
        frozenset({"~FireSensor", "Alarm"}),
        frozenset({"~Alarm", "~Night", "Evacuate"}),
        frozenset({"Smoke"}),
        frozenset({"Night"}),
    ]
    entailed, trace = pl_resolution(kb, "Evacuate")
    print(f"Query: KB |= Evacuate -> {entailed}")
    for step in trace:
        print(f"  {step}")

    # Part 2 Demo: First-Order Logic (University Course Eligibility)
    print("\n=== Part 2: First-Order Logic Forward Chaining ===")
    facts = {
        Atom("Passed", ("Aarav", "Python101")),
        Atom("Passed", ("Aarav", "DiscreteMath")),
        Atom("Passed", ("Meera", "Python101")),
    }
    rules = [
        DefiniteClause(
            premises=(Atom("Passed", ("?s", "Python101")), Atom("Passed", ("?s", "DiscreteMath"))),
            conclusion=Atom("EligibleFor", ("?s", "AI_01AI0511")),
        ),
        DefiniteClause(
            premises=(Atom("EligibleFor", ("?s", "AI_01AI0511")),),
            conclusion=Atom("CanEnrollLab", ("?s", "AI_Lab")),
        ),
    ]
    all_facts = fol_forward_chain(facts, rules)
    derived = sorted(str(f) for f in all_facts - facts)
    print("Initial Facts :", sorted(str(f) for f in facts))
    print("Derived Facts :", derived)


if __name__ == "__main__":
    main()

