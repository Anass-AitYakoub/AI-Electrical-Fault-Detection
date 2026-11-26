
from pathlib import Path
import csv
import json
import math
import pickle

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# AI-BASED ELECTRICAL FAULT DETECTION SYSTEM
# Custom Random Forest - NumPy Implementation
# No Pandas / No Scikit-learn
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "processed" / "features_600.csv"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures" / "machine_learning"

SEED = 42
N_TREES = 100
MAX_DEPTH = 10
MIN_SAMPLES_LEAF = 3
TEST_RATIO = 0.20

FEATURES = [
    "voltage_rms_v",
    "current_rms_a",
    "active_power_w",
    "apparent_power_va",
    "power_factor",
    "voltage_peak_v",
    "current_peak_a",
    "voltage_60hz_amplitude_v",
    "current_60hz_amplitude_a",
]


# ============================================================
# DATASET
# ============================================================

def load_dataset():
    with DATA_FILE.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        required = {"simulation_id", "scenario", *FEATURES}
        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(f"Missing columns: {missing}")

        rows = list(reader)

    if not rows:
        raise ValueError("Dataset is empty.")

    ids = [row["simulation_id"] for row in rows]

    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate simulation IDs.")

    X = np.array([
        [float(row[name]) for name in FEATURES]
        for row in rows
    ], dtype=np.float64)

    labels = np.array([row["scenario"] for row in rows])
    classes, y = np.unique(labels, return_inverse=True)

    if not np.all(np.isfinite(X)):
        raise ValueError("Invalid numeric features.")

    return X, y, classes


def stratified_split(y, rng):
    train_indices = []
    test_indices = []

    for class_id in np.unique(y):
        indices = np.flatnonzero(y == class_id)
        rng.shuffle(indices)

        n_test = max(1, round(len(indices) * TEST_RATIO))

        test_indices.extend(indices[:n_test])
        train_indices.extend(indices[n_test:])

    return (
        np.asarray(train_indices, dtype=int),
        np.asarray(test_indices, dtype=int),
    )


# ============================================================
# DECISION TREE
# ============================================================

def gini(counts):
    total = counts.sum()

    if total == 0:
        return 0.0

    probabilities = counts / total
    return 1.0 - np.sum(probabilities ** 2)


def best_split(X, y, feature_indices, n_classes):
    n = len(y)

    parent_counts = np.bincount(y, minlength=n_classes)
    parent_impurity = gini(parent_counts)

    best_gain = 0.0
    best_feature = None
    best_threshold = None

    for feature in feature_indices:
        order = np.argsort(X[:, feature], kind="stable")
        values = X[order, feature]
        sorted_y = y[order]

        # Cumulative class counts for efficient splitting
        one_hot = np.eye(n_classes, dtype=np.int32)[sorted_y]
        left_counts = np.cumsum(one_hot, axis=0)

        positions = np.arange(
            MIN_SAMPLES_LEAF,
            n - MIN_SAMPLES_LEAF + 1
        )

        for pos in positions:
            if values[pos - 1] >= values[pos]:
                continue

            left = left_counts[pos - 1]
            right = parent_counts - left

            weighted_gini = (
                pos * gini(left)
                + (n - pos) * gini(right)
            ) / n

            gain = parent_impurity - weighted_gini

            if gain > best_gain + 1e-12:
                best_gain = gain
                best_feature = int(feature)
                best_threshold = float(
                    values[pos - 1]
                    + (values[pos] - values[pos - 1]) / 2
                )

    return best_feature, best_threshold, best_gain


def build_tree(X, y, depth, rng, n_classes, importance):
    counts = np.bincount(y, minlength=n_classes)
    prediction = int(np.argmax(counts))

    # Stop splitting if node is pure, too small, or too deep.
    if (
        depth >= MAX_DEPTH
        or len(y) < 2 * MIN_SAMPLES_LEAF
        or np.count_nonzero(counts) == 1
    ):
        return {"prediction": prediction}

    n_features = X.shape[1]
    feature_count = max(1, math.isqrt(n_features))

    candidate_features = rng.choice(
        n_features,
        size=feature_count,
        replace=False,
    )

    feature, threshold, gain = best_split(
        X, y, candidate_features, n_classes
    )

    if feature is None:
        return {"prediction": prediction}

    left_mask = X[:, feature] <= threshold
    right_mask = ~left_mask

    importance[feature] += len(y) * gain

    return {
        "feature": feature,
        "threshold": threshold,
        "prediction": prediction,
        "left": build_tree(
            X[left_mask],
            y[left_mask],
            depth + 1,
            rng,
            n_classes,
            importance,
        ),
        "right": build_tree(
            X[right_mask],
            y[right_mask],
            depth + 1,
            rng,
            n_classes,
            importance,
        ),
    }


def predict_tree(tree, sample):
    node = tree

    while "feature" in node:
        if sample[node["feature"]] <= node["threshold"]:
            node = node["left"]
        else:
            node = node["right"]

    return node["prediction"]


# ============================================================
# RANDOM FOREST
# ============================================================

def train_forest(X, y, n_classes, rng):
    trees = []
    importance = np.zeros(X.shape[1], dtype=float)

    for number in range(N_TREES):
        # Bootstrap sampling
        indices = rng.integers(0, len(X), size=len(X))

        tree = build_tree(
            X[indices],
            y[indices],
            depth=0,
            rng=rng,
            n_classes=n_classes,
            importance=importance,
        )

        trees.append(tree)

        if (number + 1) % 10 == 0:
            print(
                f"Trained {number + 1}/{N_TREES} trees",
                flush=True,
            )

    total_importance = importance.sum()

    if total_importance > 0:
        importance /= total_importance

    return trees, importance


def predict_forest(trees, X, n_classes):
    predictions = []

    for sample in X:
        votes = np.zeros(n_classes, dtype=int)

        for tree in trees:
            class_id = predict_tree(tree, sample)
            votes[class_id] += 1

        predictions.append(int(np.argmax(votes)))

    return np.asarray(predictions)


# ============================================================
# EVALUATION
# ============================================================

def evaluate(y_true, y_pred, classes):
    n_classes = len(classes)
    cm = np.zeros((n_classes, n_classes), dtype=int)

    for actual, predicted in zip(y_true, y_pred):
        cm[actual, predicted] += 1

    accuracy = np.trace(cm) / cm.sum()

    precision_values = []
    recall_values = []
    f1_values = []

    print("\nCLASSIFICATION REPORT")
    print("-" * 76)
    print(
        f"{'Class':<25}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1':>12}"
        f"{'Support':>12}"
    )

    for idx, label in enumerate(classes):
        tp = cm[idx, idx]
        fp = cm[:, idx].sum() - tp
        fn = cm[idx, :].sum() - tp

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)

        print(
            f"{label:<25}"
            f"{precision:>12.4f}"
            f"{recall:>12.4f}"
            f"{f1:>12.4f}"
            f"{cm[idx, :].sum():>12}"
        )

    metrics = {
        "accuracy": float(accuracy),
        "macro_precision": float(np.mean(precision_values)),
        "macro_recall": float(np.mean(recall_values)),
        "macro_f1_score": float(np.mean(f1_values)),
    }

    return metrics, cm


def save_figures(cm, importance, classes):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(cm, cmap="Blues")

    ax.set_xticks(range(len(classes)), classes, rotation=40,
                  ha="right")
    ax.set_yticks(range(len(classes)), classes)

    for row in range(len(classes)):
        for col in range(len(classes)):
            ax.text(
                col, row, str(cm[row, col]),
                ha="center", va="center"
            )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Electrical Fault Detection - Confusion Matrix")

    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "confusion_matrix.png", dpi=180
    )
    plt.close(fig)

    # Feature importance
    order = np.argsort(importance)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(
        np.array(FEATURES)[order],
        importance[order]
    )

    ax.set_xlabel("Relative importance")
    ax.set_title("Custom Random Forest Feature Importance")

    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "feature_importance.png", dpi=180
    )
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)

    print("\nAI ELECTRICAL FAULT DETECTION SYSTEM")
    print("CUSTOM RANDOM FOREST - NUMPY")
    print("=" * 65)

    X, y, classes = load_dataset()

    train_idx, test_idx = stratified_split(y, rng)

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    print(f"Total observations: {len(X)}")
    print(f"Features: {len(FEATURES)}")
    print(f"Classes: {len(classes)}")
    print(f"Training observations: {len(X_train)}")
    print(f"Testing observations: {len(X_test)}")
    print(f"Number of trees: {N_TREES}")

    print("\nTraining model...", flush=True)

    trees, importance = train_forest(
        X_train, y_train, len(classes), rng
    )

    predictions = predict_forest(
        trees, X_test, len(classes)
    )

    metrics, cm = evaluate(y_test, predictions, classes)

    print("\nMODEL PERFORMANCE")
    print("-" * 65)

    for name, value in metrics.items():
        print(f"{name}: {value:.4f} ({value * 100:.2f}%)")

    save_figures(cm, importance, classes)

    # Save a serializable model made of dictionaries.
    model_data = {
        "trees": trees,
        "classes": classes.tolist(),
        "features": FEATURES,
        "n_classes": len(classes),
        "seed": SEED,
    }

    model_path = MODEL_DIR / "custom_random_forest.pkl"

    with model_path.open("wb") as f:
        pickle.dump(model_data, f)

    # Only load pickle files produced by trusted sources.
    metrics.update({
        "dataset": DATA_FILE.name,
        "total_samples": len(X),
        "training_samples": len(X_train),
        "testing_samples": len(X_test),
        "n_trees": N_TREES,
        "seed": SEED,
        "evaluation_type": "stratified_random_holdout",
        "model_type": "custom_numpy_random_forest",
        "classes": classes.tolist(),
    })

    metrics_path = RESULTS_DIR / "model_metrics.json"

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED")
    print(f"Model: {model_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Figures: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
