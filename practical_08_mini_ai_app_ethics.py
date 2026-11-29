"""
Practical 8: Mini AI Application with Explainability & Ethics Audit
Course: Artificial Intelligence (01AI0511)

Implements:
1. Mini AI Application: Explainable Email/Message Spam Classifier
   (Bag-of-Words + Multinomial Naive Bayes with Laplace smoothing using NumPy).
2. Privacy Safeguard: PII redaction (emails, phone numbers) before inference.
3. Explainability (XAI): Per-prediction top contributing tokens via log-odds ratios.
4. Human-in-the-Loop Abstention: Flags low-confidence predictions for manual review.
5. Ethics & Fairness Audit: Evaluates false-positive parity across benign subgroups.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Tuple
import numpy as np


EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE_RE = re.compile(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b")


def redact_pii(text: str) -> str:
    """Privacy-preserving preprocessing: mask emails and phone numbers."""
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    return text


def tokenize(text: str) -> List[str]:
    cleaned = redact_pii(text).lower()
    return re.findall(r"[a-z0-9_]+", cleaned)


class ExplainableSpamClassifier:
    """Multinomial Naive Bayes text classifier with token-level explanations."""

    def __init__(self, alpha: float = 1.0, abstention_threshold: float = 0.65) -> None:
        self.alpha = alpha
        self.abstention_threshold = abstention_threshold
        self.vocab: Dict[str, int] = {}
        self.log_prior_ham = 0.0
        self.log_prior_spam = 0.0
        self.log_prob_ham: np.ndarray = np.array([])
        self.log_prob_spam: np.ndarray = np.array([])

    def fit(self, texts: List[str], labels: List[int]) -> None:
        """Fit model where label 1 = SPAM, 0 = HAM."""
        tokenized = [tokenize(t) for t in texts]
        all_tokens = sorted({tok for doc in tokenized for tok in doc})
        self.vocab = {tok: idx for idx, tok in enumerate(all_tokens)}
        v_size = len(self.vocab)

        ham_counts = np.zeros(v_size, dtype=float)
        spam_counts = np.zeros(v_size, dtype=float)
        n_spam = sum(labels)
        n_ham = len(labels) - n_spam

        for doc, y in zip(tokenized, labels):
            target = spam_counts if y == 1 else ham_counts
            for tok in doc:
                target[self.vocab[tok]] += 1.0

        self.log_prior_ham = float(np.log(n_ham / len(labels)))
        self.log_prior_spam = float(np.log(n_spam / len(labels)))

        self.log_prob_ham = np.log((ham_counts + self.alpha) / (ham_counts.sum() + self.alpha * v_size))
        self.log_prob_spam = np.log((spam_counts + self.alpha) / (spam_counts.sum() + self.alpha * v_size))

    def predict_with_explanation(self, text: str) -> Dict[str, object]:
        tokens = tokenize(text)
        counts = Counter(t for t in tokens if t in self.vocab)

        log_ham = self.log_prior_ham
        log_spam = self.log_prior_spam
        contributions: Dict[str, float] = {}

        for tok, cnt in counts.items():
            idx = self.vocab[tok]
            log_ham += cnt * float(self.log_prob_ham[idx])
            log_spam += cnt * float(self.log_prob_spam[idx])
            # Positive log-odds pushes toward SPAM; negative toward HAM
            contributions[tok] = cnt * float(self.log_prob_spam[idx] - self.log_prob_ham[idx])

        max_log = max(log_ham, log_spam)
        p_ham = float(np.exp(log_ham - max_log))
        p_spam = float(np.exp(log_spam - max_log))
        total = p_ham + p_spam
        p_ham /= total
        p_spam /= total

        confidence = max(p_ham, p_spam)
        if confidence < self.abstention_threshold:
            decision = "REVIEW (Abstain - Low Confidence)"
        else:
            decision = "SPAM" if p_spam >= p_ham else "HAM"

        top_drivers = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:4]
        return {
            "redacted_text": redact_pii(text),
            "decision": decision,
            "p_spam": p_spam,
            "p_ham": p_ham,
            "top_drivers": top_drivers,
        }


def run_fairness_audit(clf: ExplainableSpamClassifier) -> None:
    """Check false-positive rate across benign messages mentioning different regions/languages."""
    group_a = [
        "Meeting rescheduled to tomorrow morning for project review.",
        "Please share the lecture notes from today's AI class.",
    ]
    group_b = [
        "Meeting rescheduled with our Mumbai team for project review.",
        "Please share the lecture notes from our Gujarat campus AI class.",
    ]
    fp_a = sum(1 for t in group_a if clf.predict_with_explanation(t)["decision"] == "SPAM")
    fp_b = sum(1 for t in group_b if clf.predict_with_explanation(t)["decision"] == "SPAM")

    print("\n=== Ethics, Fairness & Explainability Audit ===")
    print(f"  False Positive Rate (Neutral Group) : {fp_a / len(group_a):.2%}")
    print(f"  False Positive Rate (Regional Group): {fp_b / len(group_b):.2%}")
    print("  Safeguards Active:")
    print("    1. Privacy      : Emails and phone numbers masked via redact_pii().")
    print("    2. Explainability: Token log-odds contributions exposed per prediction.")
    print("    3. Human-in-Loop: Predictions < 65% confidence routed to REVIEW.")


def main() -> None:
    train_data: List[Tuple[str, int]] = [
        ("Win a free prize now! Click this urgent offer link.", 1),
        ("Congratulations! Claim your cash bonus today, limited offer.", 1),
        ("Urgent account verification required, click link for free reward.", 1),
        ("Exclusive lottery winner! Send details to claim prize money.", 1),
        ("Can we meet at 3pm to discuss the assignment deadline?", 0),
        ("Please review the attached project report before Monday.", 0),
        ("Reminder: AI lab practical submission is due Friday.", 0),
        ("Thanks for sending the notes from yesterday's lecture.", 0),
    ]
    texts, labels = zip(*train_data)

    clf = ExplainableSpamClassifier(alpha=1.0, abstention_threshold=0.65)
    clf.fit(list(texts), list(labels))

    test_samples = [
        "Urgent! Claim your free cash prize by emailing win@spam.com",
        "Hi team, call 987-654-3210 before the Friday project review.",
        "Free lecture notes link for today's class.",
    ]

    print("=== Explainable Mini AI App: Spam Classifier ===")
    for msg in test_samples:
        out = clf.predict_with_explanation(msg)
        print(f"\nInput (Redacted): {out['redacted_text']}")
        print(f"  Decision : {out['decision']} (P(SPAM)={out['p_spam']:.3f})")
        drivers = ", ".join(f"{tok}({val:+.2f})" for tok, val in out["top_drivers"])
        print(f"  Top XAI Drivers : {drivers}")

    run_fairness_audit(clf)


if __name__ == "__main__":
    main()

