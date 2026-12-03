# Decision Tree Classifier from Scratch

A compact, dependency-free CART-style decision tree classifier in Python. It supports numeric features and discrete class labels, uses Gini impurity to choose splits, and includes a small synthetic-data demo.

## Run

Requires Python 3.10 or newer; there are no third-party packages to install.

```sh
python decision_tree.py
```

The demo trains on six two-feature examples, prints training accuracy, and displays the learned tree. It is intended to demonstrate the implementation, not to serve as a benchmark.

## How the algorithm works

1. At a node, calculate Gini impurity: `1 - sum(p(class)^2)`. A pure node has impurity 0.
2. For each numeric feature, consider the midpoint between each pair of consecutive distinct values as a candidate threshold.
3. Split samples into `feature <= threshold` and `feature > threshold`. Score each split by the sample-count-weighted Gini impurity of its two sides.
4. Choose the split with the greatest positive reduction in impurity, then repeat recursively for each child.
5. Stop at a pure node, the configured maximum depth, too few samples to form two permitted leaves, or when no split improves impurity. A leaf predicts its most frequent class.

## Use as a class

```python
from decision_tree import DecisionTreeClassifier

X_train = [[1.0], [1.5], [3.0], [3.5]]
y_train = ["small", "small", "large", "large"]

model = DecisionTreeClassifier(max_depth=4, min_samples_leaf=1)
model.fit(X_train, y_train)
print(model.predict([[1.2], [3.2]]))  # ['small', 'large']
```

`max_depth` limits the number of split levels; `min_samples_leaf` sets the minimum training examples allowed in either child. `fit` returns the model, `predict` returns labels, `score` returns accuracy, and `print_tree` displays the splits. Features must be finite numeric values, and every row must have the same number of features.

This is a small educational implementation, not a replacement for thoroughly tested libraries such as scikit-learn.