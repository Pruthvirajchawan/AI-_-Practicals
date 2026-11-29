"""
Practical 12: Machine Learning Models Comparison on a Toy Dataset
Course: Artificial Intelligence (01AI0511)

Implements from scratch using NumPy:
1. k-Nearest Neighbors (k-NN)
2. Decision Tree Classifier (CART with Gini impurity)
3. Gaussian Naive Bayes
4. Perceptron (Binary Linear Classifier)
Evaluates and compares all 4 models on a synthetic 2D/4D toy dataset using
Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


# ============================================================================
# Toy Dataset Generator & Metrics
# ============================================================================

def make_toy_dataset(n_per_class: int = 60, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a 2-class, 4-feature toy dataset with mild overlap."""
    rng = np.random.default_rng(seed)
    c0 = rng.normal(loc=[2.0, 2.0, 1.5, 0.5], scale=0.8, size=(n_per_class, 4))
    c1 = rng.normal(loc=[4.0, 4.2, 3.3, 2.1], scale=0.8, size=(n_per_class, 4))
    X = np.vstack([c0, c1])
    y = np.array([0] * n_per_class + [1] * n_per_class, dtype=int)
    idx = rng.permutation(len(X))
    return X[idx], y[idx]


def train_test_split(
    X: np.ndarray, y: np.ndarray, test_ratio: float = 0.25
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    split = int(len(X) * (1.0 - test_ratio))
    return X[:split], X[split:], y[:split], y[split:]


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "cm": [[tn, fp], [fn, tp]],
    }


# ============================================================================
# Models
# ============================================================================

class KNNClassifier:
    def __init__(self, k: int = 5) -> None:
        self.k = k
        self.X_train: np.ndarray = np.array([])
        self.y_train: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X_train = X
        self.y_train = y

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = []
        for x in X:
            dists = np.linalg.norm(self.X_train - x, axis=1)
            nn_idx = np.argsort(dists)[: self.k]
            preds.append(int(np.round(np.mean(self.y_train[nn_idx]))))
        return np.array(preds, dtype=int)


@dataclass
class TreeNode:
    feature: Optional[int] = None
    threshold: Optional[float] = None
    left: Optional["TreeNode"] = None
    right: Optional["TreeNode"] = None
    label: Optional[int] = None


class DecisionTreeClassifier:
    """Binary CART Decision Tree using Gini impurity."""

    def __init__(self, max_depth: int = 4, min_samples_split: int = 2) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root: Optional[TreeNode] = None

    @staticmethod
    def _gini(y: np.ndarray) -> float:
        if len(y) == 0:
            return 0.0
        p1 = float(np.mean(y))
        p0 = 1.0 - p1
        return 1.0 - (p0**2 + p1**2)

    def _best_split(self, X: np.ndarray, y: np.ndarray) -> Tuple[Optional[int], Optional[float]]:
        best_gini = self._gini(y)
        best_feat, best_thresh = None, None
        n_samples, n_features = X.shape

        for feat in range(n_features):
            thresholds = np.unique(X[:, feat])
            for thresh in thresholds:
                left_mask = X[:, feat] <= thresh
                right_mask = ~left_mask
                if not np.any(left_mask) or not np.any(right_mask):
                    continue
                g = (
                    np.sum(left_mask) * self._gini(y[left_mask])
                    + np.sum(right_mask) * self._gini(y[right_mask])
                ) / n_samples
                if g < best_gini:
                    best_gini = g
                    best_feat = feat
                    best_thresh = float(thresh)
        return best_feat, best_thresh

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> TreeNode:
        if depth >= self.max_depth or len(y) < self.min_samples_split or len(np.unique(y)) == 1:
            return TreeNode(label=int(np.round(np.mean(y))))
        feat, thresh = self._best_split(X, y)
        if feat is None or thresh is None:
            return TreeNode(label=int(np.round(np.mean(y))))
        left_mask = X[:, feat] <= thresh
        return TreeNode(
            feature=feat,
            threshold=thresh,
            left=self._build(X[left_mask], y[left_mask], depth + 1),
            right=self._build(X[~left_mask], y[~left_mask], depth + 1),
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.root = self._build(X, y, 0)

    def _predict_one(self, node: TreeNode, x: np.ndarray) -> int:
        if node.label is not None:
            return node.label
        assert node.feature is not None and node.threshold is not None
        branch = node.left if x[node.feature] <= node.threshold else node.right
        assert branch is not None
        return self._predict_one(branch, x)

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.root is not None
        return np.array([self._predict_one(self.root, x) for x in X], dtype=int)


class GaussianNaiveBayes:
    def __init__(self) -> None:
        self.classes: List[int] = [0, 1]
        self.means: Dict[int, np.ndarray] = {}
        self.vars: Dict[int, np.ndarray] = {}
        self.priors: Dict[int, float] = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        for c in self.classes:
            Xc = X[y == c]
            self.means[c] = np.mean(Xc, axis=0)
            self.vars[c] = np.var(Xc, axis=0) + 1e-6
            self.priors[c] = len(Xc) / len(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = []
        for x in X:
            scores = {}
            for c in self.classes:
                log_prior = np.log(self.priors[c])
                log_likelihood = -0.5 * np.sum(
                    np.log(2 * np.pi * self.vars[c]) + ((x - self.means[c]) ** 2) / self.vars[c]
                )
                scores[c] = log_prior + log_likelihood
            preds.append(max(scores, key=scores.get))  # type: ignore[arg-type]
        return np.array(preds, dtype=int)


class PerceptronClassifier:
    def __init__(self, lr: float = 0.01, epochs: int = 50) -> None:
        self.lr = lr
        self.epochs = epochs
        self.weights: np.ndarray = np.array([])
        self.bias = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.weights = np.zeros(X.shape[1], dtype=float)
        self.bias = 0.0
        for _ in range(self.epochs):
            for xi, yi in zip(X, y):
                pred = 1 if (np.dot(xi, self.weights) + self.bias) >= 0 else 0
                err = yi - pred
                self.weights += self.lr * err * xi
                self.bias += self.lr * err

    def predict(self, X: np.ndarray) -> np.ndarray:
        linear = X @ self.weights + self.bias
        return (linear >= 0).astype(int)


def main() -> None:
    X, y = make_toy_dataset(n_per_class=60, seed=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_ratio=0.25)

    models = [
        ("k-NN (k=5)", KNNClassifier(k=5)),
        ("Decision Tree", DecisionTreeClassifier(max_depth=4)),
        ("Gaussian NB", GaussianNaiveBayes()),
        ("Perceptron", PerceptronClassifier(lr=0.01, epochs=60)),
    ]

    print("=== Toy Dataset Classification Model Comparison ===")
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}\n")
    print(f"{'Model':<16} | {'Accuracy':<8} | {'Precision':<9} | {'Recall':<8} | {'F1-Score':<8} | Confusion Matrix")
    print("-" * 82)

    for name, model in models:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        m = evaluate_predictions(y_test, preds)
        print(
            f"{name:<16} | {m['accuracy']:<8.3f} | {m['precision']:<9.3f} | "
            f"{m['recall']:<8.3f} | {m['f1']:<8.3f} | {m['cm']}"
        )


if __name__ == "__main__":
    main()

