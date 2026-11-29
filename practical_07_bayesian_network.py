"""
Practical 7: Bayesian Network & Probabilistic Inference
Course: Artificial Intelligence (01AI0511)

Implements:
1. A Bayesian Network (Burglary-Earthquake-Alarm-JohnCalls-MaryCalls) using NumPy
   for Conditional Probability Tables (CPTs).
2. Exact Inference by Enumeration to compute posterior probabilities P(Query | Evidence).
3. Likelihood-Weighted Sampling (approximate inference) to cross-check exact results.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass(frozen=True)
class BayesNode:
    """Node in a Bayesian Network with parents and CPT."""

    name: str
    parents: Tuple[str, ...]
    # Maps tuple of parent boolean values -> P(node=True | parents)
    cpt: Dict[Tuple[bool, ...], float]

    def p_true(self, evidence: Dict[str, bool]) -> float:
        key = tuple(evidence[p] for p in self.parents)
        return self.cpt[key]

    def prob(self, value: bool, evidence: Dict[str, bool]) -> float:
        pt = self.p_true(evidence)
        return pt if value else (1.0 - pt)


class BayesianNetwork:
    """Directed Acyclic Graph of BayesNodes in topological order."""

    def __init__(self, nodes: List[BayesNode]) -> None:
        self.nodes = nodes
        self.node_map = {n.name: n for n in nodes}

    def enumerate_all(self, variables: List[str], evidence: Dict[str, bool]) -> float:
        if not variables:
            return 1.0
        first, rest = variables[0], variables[1:]
        node = self.node_map[first]

        if first in evidence:
            val = evidence[first]
            return node.prob(val, evidence) * self.enumerate_all(rest, evidence)

        total = 0.0
        for val in (True, False):
            extended = dict(evidence)
            extended[first] = val
            total += node.prob(val, extended) * self.enumerate_all(rest, extended)
        return total

    def exact_inference(self, query_var: str, evidence: Dict[str, bool]) -> np.ndarray:
        """Return normalized [P(query=False|e), P(query=True|e)] via enumeration."""
        vars_order = [n.name for n in self.nodes]
        dist = np.zeros(2, dtype=float)
        for idx, val in enumerate((False, True)):
            extended = dict(evidence)
            extended[query_var] = val
            dist[idx] = self.enumerate_all(vars_order, extended)
        return dist / dist.sum()

    def likelihood_weighting(
        self,
        query_var: str,
        evidence: Dict[str, bool],
        n_samples: int = 20000,
        seed: int = 42,
    ) -> np.ndarray:
        """Approximate P(query | evidence) using Likelihood-Weighted Sampling."""
        rng = np.random.default_rng(seed)
        weights = np.zeros(2, dtype=float)  # [False, True]

        for _ in range(n_samples):
            sample: Dict[str, bool] = {}
            weight = 1.0
            for node in self.nodes:
                if node.name in evidence:
                    val = evidence[node.name]
                    sample[node.name] = val
                    weight *= node.prob(val, sample)
                else:
                    pt = node.p_true(sample)
                    sample[node.name] = bool(rng.random() < pt)
            weights[int(sample[query_var])] += weight

        return weights / weights.sum()


def build_alarm_network() -> BayesianNetwork:
    """Classic Russell & Norvig Burglary-Alarm Bayesian Network."""
    nodes = [
        BayesNode("Burglary", (), {(): 0.001}),
        BayesNode("Earthquake", (), {(): 0.002}),
        BayesNode(
            "Alarm",
            ("Burglary", "Earthquake"),
            {
                (True, True): 0.95,
                (True, False): 0.94,
                (False, True): 0.29,
                (False, False): 0.001,
            },
        ),
        BayesNode("JohnCalls", ("Alarm",), {(True,): 0.90, (False,): 0.05}),
        BayesNode("MaryCalls", ("Alarm",), {(True,): 0.70, (False,): 0.01}),
    ]
    return BayesianNetwork(nodes)


def main() -> None:
    bn = build_alarm_network()
    queries = [
        ("Burglary", {"JohnCalls": True, "MaryCalls": True}),
        ("Burglary", {"JohnCalls": True, "MaryCalls": False}),
        ("Alarm", {"Burglary": False, "Earthquake": True}),
    ]

    print("=== Bayesian Network Inference (Exact Enumeration vs Likelihood Weighting) ===")
    for query_var, evidence in queries:
        exact = bn.exact_inference(query_var, evidence)
        approx = bn.likelihood_weighting(query_var, evidence, n_samples=25000)
        print(f"\nQuery: P({query_var} | {evidence})")
        print(f"  Exact (Enumeration)    : False={exact[0]:.4f}, True={exact[1]:.4f}")
        print(f"  Approx (25k LW Samples): False={approx[0]:.4f}, True={approx[1]:.4f}")


if __name__ == "__main__":
    main()

