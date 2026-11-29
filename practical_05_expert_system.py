"""
Practical 5: Rule-Based Expert System with Forward & Backward Chaining
Course: Artificial Intelligence (01AI0511)

Implements:
1. Structured Knowledge Base of IF-THEN production rules with certainty factors (CF).
2. Working Memory storing known facts and their confidence levels.
3. Forward Chaining (data-driven inference) with conflict resolution.
4. Backward Chaining (goal-driven hypothesis verification).
5. Explanation Facility ("HOW" trace showing the exact rule chain).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple


@dataclass(frozen=True)
class Rule:
    """Production rule: IF all `antecedents` hold THEN infer `consequent`."""

    rule_id: str
    antecedents: Tuple[str, ...]
    consequent: str
    certainty: float
    rationale: str


class ExpertSystem:
    """Rule-based inference engine supporting forward & backward chaining."""

    def __init__(self, rules: List[Rule]) -> None:
        self.rules = rules
        self.working_memory: Dict[str, float] = {}
        self.fired_trace: List[Tuple[Rule, float]] = []
        self.proven_by: Dict[str, Rule] = {}

    def assert_fact(self, fact: str, certainty: float = 1.0) -> None:
        existing = self.working_memory.get(fact, 0.0)
        self.working_memory[fact] = max(existing, certainty)

    def forward_chain(self) -> Dict[str, float]:
        """Iteratively fire rules whose antecedents are satisfied until fixpoint."""
        changed = True
        fired_ids: Set[str] = set()

        while changed:
            changed = False
            for rule in self.rules:
                if rule.rule_id in fired_ids:
                    continue
                if all(cond in self.working_memory for cond in rule.antecedents):
                    min_antecedent_cf = min(self.working_memory[c] for c in rule.antecedents)
                    inferred_cf = round(min_antecedent_cf * rule.certainty, 4)

                    prev_cf = self.working_memory.get(rule.consequent, 0.0)
                    if inferred_cf > prev_cf:
                        self.working_memory[rule.consequent] = inferred_cf
                        self.proven_by[rule.consequent] = rule
                        changed = True

                    fired_ids.add(rule.rule_id)
                    self.fired_trace.append((rule, inferred_cf))

        return dict(self.working_memory)

    def backward_chain(self, goal: str, visited: Optional[Set[str]] = None) -> Tuple[bool, float]:
        """Verify whether `goal` can be derived from known facts and rules."""
        if visited is None:
            visited = set()

        if goal in self.working_memory:
            return True, self.working_memory[goal]

        if goal in visited:
            return False, 0.0
        visited.add(goal)

        for rule in self.rules:
            if rule.consequent != goal:
                continue
            cfs: List[float] = []
            all_ok = True
            for cond in rule.antecedents:
                ok, cf = self.backward_chain(cond, visited)
                if not ok:
                    all_ok = False
                    break
                cfs.append(cf)
            if all_ok:
                goal_cf = round(min(cfs) * rule.certainty, 4)
                self.working_memory[goal] = goal_cf
                self.proven_by[goal] = rule
                return True, goal_cf

        return False, 0.0

    def explain(self, fact: str, indent: int = 0) -> List[str]:
        """Generate a human-readable HOW explanation tree for a derived fact."""
        pad = "  " * indent
        if fact not in self.proven_by:
            cf = self.working_memory.get(fact, 0.0)
            return [f"{pad}- Observed Fact: '{fact}' (CF={cf:.2f})"]

        rule = self.proven_by[fact]
        cf = self.working_memory[fact]
        lines = [
            f"{pad}- Derived '{fact}' (CF={cf:.2f}) via {rule.rule_id}: {rule.rationale}"
        ]
        for cond in rule.antecedents:
            lines.extend(self.explain(cond, indent + 1))
        return lines


def build_medical_knowledge_base() -> List[Rule]:
    return [
        Rule(
            "R1",
            ("high_fever", "body_ache", "dry_cough"),
            "viral_flu_suspected",
            0.85,
            "High fever with body ache and dry cough indicates viral influenza.",
        ),
        Rule(
            "R2",
            ("sneezing", "runny_nose", "itchy_eyes"),
            "allergic_rhinitis_suspected",
            0.90,
            "Sneezing, runny nose, and itchy eyes without fever suggest allergies.",
        ),
        Rule(
            "R3",
            ("high_fever", "shortness_of_breath"),
            "respiratory_distress",
            0.92,
            "Fever paired with shortness of breath signals respiratory distress.",
        ),
        Rule(
            "R4",
            ("viral_flu_suspected", "respiratory_distress"),
            "urgent_clinical_evaluation",
            0.95,
            "Suspected flu with respiratory distress requires urgent medical review.",
        ),
        Rule(
            "R5",
            ("viral_flu_suspected", "mild_fatigue"),
            "home_rest_and_hydration",
            0.80,
            "Uncomplicated viral flu symptoms are managed with rest and hydration.",
        ),
        Rule(
            "R6",
            ("allergic_rhinitis_suspected",),
            "antihistamine_advisory",
            0.85,
            "Allergic rhinitis typically responds to antihistamines and trigger avoidance.",
        ),
    ]


def main() -> None:
    rules = build_medical_knowledge_base()

    # Case 1: Forward Chaining
    print("=== Case 1: Forward Chaining Medical Triage ===")
    es_forward = ExpertSystem(rules)
    symptoms = {
        "high_fever": 0.95,
        "body_ache": 0.90,
        "dry_cough": 0.85,
        "shortness_of_breath": 0.88,
    }
    for s, cf in symptoms.items():
        es_forward.assert_fact(s, cf)

    es_forward.forward_chain()
    print("Fired Rules:")
    for rule, cf in es_forward.fired_trace:
        print(f"  [{rule.rule_id}] -> {rule.consequent} (CF={cf:.2f})")

    print("\nExplanation for 'urgent_clinical_evaluation':")
    for line in es_forward.explain("urgent_clinical_evaluation"):
        print(line)

    # Case 2: Backward Chaining
    print("\n=== Case 2: Backward Chaining Goal Verification ===")
    es_backward = ExpertSystem(rules)
    es_backward.assert_fact("sneezing", 0.9)
    es_backward.assert_fact("runny_nose", 0.85)
    es_backward.assert_fact("itchy_eyes", 0.92)

    for target in ("antihistamine_advisory", "urgent_clinical_evaluation"):
        proven, cf = es_backward.backward_chain(target)
        print(f"  Goal '{target}': Proven={proven}, Certainty={cf:.2f}")


if __name__ == "__main__":
    main()

