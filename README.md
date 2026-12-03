# Decision Tree Classifier from Scratch

A compact, dependency-free implementation of a binary decision tree classifier in Python. It uses the CART-style Gini impurity criterion to choose feature thresholds, recursively builds a tree with configurable depth and minimum leaf size, and predicts by following learned splits.

## Run

Requires Python 3.10 or newer; no third-party packages are needed.

```sh
python decision_tree.py
```

The demo trains on a small synthetic two-feature dataset, reports accuracy, and prints the learned tree. The data are only a demonstration, not a benchmark.

## Algorithm

For each candidate feature and midpoint threshold, the learner partitions the rows and scores the split by weighted Gini impurity. It selects the split with the greatest impurity reduction, and stops at pure nodes, the maximum depth, insufficient samples, or when no split improves impurity. Leaf labels are the most frequent class among their samples.

## Limitations

This educational implementation uses numeric features and classification labels. It is intended to make the core algorithm understandable, not to replace tested production libraries such as scikit-learn.
