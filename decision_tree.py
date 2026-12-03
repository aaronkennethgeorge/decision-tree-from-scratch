"""Educational CART-style binary decision tree classifier using Gini impurity."""
from __future__ import annotations

from collections import Counter
from math import isfinite
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass
class Node:
    prediction: Any
    feature: int | None = None
    threshold: float | None = None
    left: "Node | None" = None
    right: "Node | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.feature is None


class DecisionTreeClassifier:
    """Decision tree for numeric features and discrete class labels."""

    def __init__(self, max_depth: int = 5, min_samples_leaf: int = 1) -> None:
        if max_depth < 0:
            raise ValueError("max_depth must be non-negative")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be at least 1")
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.root: Node | None = None
        self.n_features_: int | None = None

    @staticmethod
    def _gini(labels: Sequence[Any]) -> float:
        if not labels:
            return 0.0
        counts = Counter(labels)
        n = len(labels)
        return 1.0 - sum((count / n) ** 2 for count in counts.values())

    def _best_split(self, x: list[list[float]], y: list[Any]) -> tuple[int, float, list[int], list[int], float] | None:
        parent_impurity = self._gini(y)
        best: tuple[int, float, list[int], list[int], float] | None = None
        best_gain = 0.0
        for feature in range(self.n_features_ or 0):
            values = sorted({row[feature] for row in x})
            for low, high in zip(values, values[1:]):
                threshold = (low + high) / 2.0
                left = [i for i, row in enumerate(x) if row[feature] <= threshold]
                right = [i for i, row in enumerate(x) if row[feature] > threshold]
                if len(left) < self.min_samples_leaf or len(right) < self.min_samples_leaf:
                    continue
                weighted = (len(left) * self._gini([y[i] for i in left]) + len(right) * self._gini([y[i] for i in right])) / len(y)
                gain = parent_impurity - weighted
                if gain > best_gain:
                    best_gain = gain
                    best = (feature, threshold, left, right, gain)
        return best

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> "DecisionTreeClassifier":
        if not X or len(X) != len(y):
            raise ValueError("X and y must be non-empty and have equal lengths")
        feature_count = len(X[0])
        if feature_count == 0 or any(len(row) != feature_count for row in X):
            raise ValueError("all rows must have the same positive number of features")
        try:
            rows = [[float(value) for value in row] for row in X]
        except (TypeError, ValueError) as exc:
            raise ValueError("features must be numeric") from exc
        if any(not all(map(isfinite, row)) for row in rows):
            raise ValueError("features must be finite numbers")
        self.n_features_ = feature_count
        labels = list(y)

        def build(indices: list[int], depth: int) -> Node:
            node_labels = [labels[i] for i in indices]
            majority = Counter(node_labels).most_common(1)[0][0]
            if depth >= self.max_depth or len(set(node_labels)) == 1 or len(indices) < 2 * self.min_samples_leaf:
                return Node(majority)
            subset_x = [rows[i] for i in indices]
            split = self._best_split(subset_x, node_labels)
            if split is None:
                return Node(majority)
            feature, threshold, left_local, right_local, _ = split
            return Node(majority, feature, threshold,
                        build([indices[i] for i in left_local], depth + 1),
                        build([indices[i] for i in right_local], depth + 1))

        self.root = build(list(range(len(rows))), 0)
        return self

    def predict_one(self, row: Sequence[float]) -> Any:
        if self.root is None or self.n_features_ is None:
            raise ValueError("fit must be called before predict")
        if len(row) != self.n_features_:
            raise ValueError(f"expected {self.n_features_} features, got {len(row)}")
        try:
            values = [float(value) for value in row]
        except (TypeError, ValueError) as exc:
            raise ValueError("features must be numeric") from exc
        if not all(isfinite(value) for value in values):
            raise ValueError("features must be finite numbers")
        node = self.root
        while not node.is_leaf:
            assert node.feature is not None and node.threshold is not None
            node = node.left if values[node.feature] <= node.threshold else node.right  # type: ignore[assignment]
            assert node is not None
        return node.prediction

    def predict(self, X: Sequence[Sequence[float]]) -> list[Any]:
        return [self.predict_one(row) for row in X]

    def score(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> float:
        if len(X) != len(y) or not y:
            raise ValueError("X and y must be non-empty and equal length")
        predictions = self.predict(X)
        return sum(actual == predicted for actual, predicted in zip(y, predictions)) / len(y)

    def print_tree(self) -> None:
        if self.root is None:
            raise ValueError("fit must be called before print_tree")

        def show(node: Node, indent: str = "") -> None:
            if node.is_leaf:
                print(f"{indent}predict {node.prediction!r}")
                return
            print(f"{indent}feature[{node.feature}] <= {node.threshold:.3g}?")
            assert node.left is not None and node.right is not None
            show(node.left, indent + "  yes: ")
            show(node.right, indent + "  no: ")
        show(self.root)


def demo() -> None:
    X = [[1.0, 1.0], [1.2, 0.8], [0.8, 1.3], [3.0, 3.1], [3.2, 2.8], [2.8, 3.2]]
    y = ["red", "red", "red", "blue", "blue", "blue"]
    model = DecisionTreeClassifier(max_depth=3).fit(X, y)
    print(f"Training accuracy: {model.score(X, y):.0%}")
    print("Learned tree:")
    model.print_tree()


if __name__ == "__main__":
    demo()
