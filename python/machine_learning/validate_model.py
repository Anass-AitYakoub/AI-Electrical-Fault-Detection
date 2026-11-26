
from pathlib import Path
import csv
import json
import pickle

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# AI-BASED ELECTRICAL FAULT DETECTION SYSTEM
# Phase 6 - Independent Model Validation
# NumPy / Custom Random Forest
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_FILE = ROOT / "models" / "custom_random_forest.pkl"

VALIDATION_FILE = (
    ROOT / "data" / "validation" / "validation_features.csv"
)

RESULTS_DIR = ROOT / "results" / "validation"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def predict_tree(tree, sample):
    """Predict the class of one sample using a decision tree."""

    node = tree

    while "feature" in node:
        feature = node["feature"]
        threshold = node["threshold"]

        if sample[feature] <= threshold:
            node = node["left"]
        else:
            node = node["right"]

    return node["prediction"]


def predict_forest(trees, X, n_classes):
    """Predict classes by majority voting."""

    predictions = []

    for sample in X:
        votes = np.zeros(n_classes, dtype=int)

        for tree in trees:
            predicted_class = predict_tree(tree, sample)
            votes[predicted_class] += 1

        predictions.append(int(np.argmax(votes)))

    return np.asarray(predictions, dtype=int)


def load_validation_data(feature_columns):
    """Load validation features in the training feature order."""

    if not VALIDATION_FILE.is_file():
        raise FileNotFoundError(VALIDATION_FILE)

    with VALIDATION_FILE.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file)

        required = {
            "simulation_id", "scenario", *feature_columns
        }

        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(f"Missing columns: {missing}")

        rows = list(reader)

    if not rows:
        raise ValueError("Validation dataset is empty.")

    X = np.asarray(
        [
            [float(row[name]) for name in feature_columns]
            for row in rows
        ],
        dtype=np.float64,
    )

    if not np.isfinite(X).all():
        raise ValueError("Invalid feature values.")

    return X, rows


def evaluate(y_true, y_pred, classes):
    """Compute confusion matrix and classification metrics."""

    n_classes = len(classes)
    cm = np.zeros((n_classes, n_classes), dtype=int)

    for actual, predicted in zip(y_true, y_pred):
        cm[actual, predicted] += 1

    accuracy = np.trace(cm) / cm.sum()

    precision_scores = []
    recall_scores = []
    f1_scores = []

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
            if precision + recall
            else 0.0
        )

        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)

        print(
            f"{label:<25}"
            f"{precision:>12.4f}"
            f"{recall:>12.4f}"
            f"{f1:>12.4f}"
            f"{cm[idx, :].sum():>12}"
        )

    metrics = {
        "accuracy": float(accuracy),
        "macro_precision": float(np.mean(precision_scores)),
        "macro_recall": float(np.mean(recall_scores)),
        "macro_f1_score": float(np.mean(f1_scores)),
    }

    return metrics, cm


def save_confusion_matrix(cm, classes):
    """Save the independent validation confusion matrix."""

    fig, ax = plt.subplots(figsize=(11, 8))

    ax.imshow(cm, cmap="Blues")

    ax.set_xticks(
        range(len(classes)), classes,
        rotation=40, ha="right"
    )
    ax.set_yticks(range(len(classes)), classes)

    for row in range(len(classes)):
        for col in range(len(classes)):
            ax.text(
                col, row, str(cm[row, col]),
                ha="center", va="center",
                color="white" if cm[row, col] > cm.max() / 2
                else "black",
            )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(
        "Electrical Fault Detection - Independent Validation"
    )

    fig.tight_layout()

    path = RESULTS_DIR / "validation_confusion_matrix.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)

    return path


def main():
    print("\nAI ELECTRICAL FAULT DETECTION SYSTEM")
    print("INDEPENDENT MODEL VALIDATION")
    print("=" * 65)

    if not MODEL_FILE.is_file():
        raise FileNotFoundError(MODEL_FILE)

    # Only load pickle models created by trusted sources.
    with MODEL_FILE.open("rb") as file:
        model = pickle.load(file)

    trees = model["trees"]
    classes = list(model["classes"])
    features = list(model["features"])
    n_classes = model["n_classes"]

    if n_classes != len(classes):
        raise ValueError("Invalid model class information.")

    X, rows = load_validation_data(features)

    label_to_id = {
        label: index for index, label in enumerate(classes)
    }

    actual_labels = [row["scenario"] for row in rows]

    unknown = set(actual_labels) - set(label_to_id)

    if unknown:
        raise ValueError(f"Unknown validation labels: {unknown}")

    y_true = np.asarray(
        [label_to_id[label] for label in actual_labels],
        dtype=int,
    )

    print(f"Model loaded: {MODEL_FILE.name}")
    print(f"Validation samples: {len(X)}")
    print(f"Features: {len(features)}")
    print(f"Classes: {len(classes)}")
    print(f"Trees: {len(trees)}")

    # Predict without retraining
    y_pred = predict_forest(trees, X, n_classes)

    metrics, cm = evaluate(y_true, y_pred, classes)

    print("\nVALIDATION PERFORMANCE")
    print("-" * 65)

    for name, value in metrics.items():
        print(f"{name}: {value:.4f} ({value * 100:.2f}%)")

    # Save individual predictions
    predictions_file = RESULTS_DIR / "validation_predictions.csv"

    with predictions_file.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "simulation_id",
            "actual",
            "predicted",
            "correct",
        ])

        for row, actual, predicted in zip(
            rows, y_true, y_pred
        ):
            writer.writerow([
                row["simulation_id"],
                classes[actual],
                classes[predicted],
                int(actual == predicted),
            ])

    # Save metrics
    metrics.update({
        "validation_samples": len(X),
        "model": MODEL_FILE.name,
        "dataset": VALIDATION_FILE.name,
        "evaluation_type": "independent_simulated_validation",
    })

    metrics_file = RESULTS_DIR / "validation_metrics.json"

    with metrics_file.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    figure_file = save_confusion_matrix(cm, classes)

    print("\n" + "=" * 65)
    print("VALIDATION COMPLETED")
    print(f"Metrics: {metrics_file}")
    print(f"Predictions: {predictions_file}")
    print(f"Confusion matrix: {figure_file}")


if __name__ == "__main__":
    main()
