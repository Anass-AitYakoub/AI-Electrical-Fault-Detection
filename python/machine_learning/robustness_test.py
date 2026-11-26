from pathlib import Path
import csv
import json
import pickle

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# AI-BASED ELECTRICAL FAULT DETECTION SYSTEM
# Feature Noise Robustness Evaluation
#
# Custom Random Forest | NumPy | Matplotlib
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_FILE = ROOT / "models" / "custom_random_forest.pkl"

VALIDATION_FILE = (
    ROOT / "data" / "validation" / "validation_features.csv"
)

RESULTS_DIR = ROOT / "results" / "robustness"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NOISE_LEVELS = [0, 1, 2, 5, 10, 15]
REPETITIONS = 100
SEED = 2028

# Numerical limits for physically constrained features.
NONNEGATIVE_FEATURES = {
    "voltage_rms_v",
    "current_rms_a",
    "apparent_power_va",
    "voltage_peak_v",
    "current_peak_a",
    "voltage_60hz_amplitude_v",
    "current_60hz_amplitude_a",
}


# ============================================================
# MODEL
# ============================================================

def predict_tree(tree, sample):
    node = tree

    while "feature" in node:
        if sample[node["feature"]] <= node["threshold"]:
            node = node["left"]
        else:
            node = node["right"]

    return int(node["prediction"])


def predict_forest(model, X):
    n_classes = len(model["classes"])
    predictions = []

    for sample in X:
        votes = np.zeros(n_classes, dtype=int)

        for tree in model["trees"]:
            prediction = predict_tree(tree, sample)
            votes[prediction] += 1

        predictions.append(int(np.argmax(votes)))

    return np.asarray(predictions, dtype=int)


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

def load_validation_data(model):
    features = model["features"]
    classes = model["classes"]

    label_to_id = {
        label: index
        for index, label in enumerate(classes)
    }

    with VALIDATION_FILE.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        rows = list(csv.DictReader(file))

    if len(rows) != 60:
        raise ValueError(
            f"Expected 60 validation samples, got {len(rows)}"
        )

    X = np.asarray(
        [
            [float(row[feature]) for feature in features]
            for row in rows
        ],
        dtype=np.float64,
    )

    y = np.asarray(
        [
            label_to_id[row["scenario"]]
            for row in rows
        ],
        dtype=int,
    )

    if not np.isfinite(X).all():
        raise ValueError("Invalid feature values.")

    return X, y


# ============================================================
# FEATURE NOISE GENERATION
# ============================================================

def add_feature_noise(X, features, noise_percent, rng):
    """
    Add Gaussian noise relative to the median absolute
    magnitude of each feature across the validation set.

    Scale_j = median(abs(X[:, j]))

    Noise_ij ~ Normal(0, noise_percent/100 * Scale_j)

    This is feature-space sensitivity testing,
    not a physically realistic sensor noise model.
    """

    if noise_percent == 0:
        return X.copy()

    scales = np.median(np.abs(X), axis=0)

    # Prevent zero-scale features from becoming undefined.
    scales = np.where(scales > 1e-15, scales, 1e-15)

    noise = rng.normal(
        loc=0.0,
        scale=(noise_percent / 100.0) * scales,
        size=X.shape,
    )

    noisy_X = X + noise

    for index, name in enumerate(features):
        if name in NONNEGATIVE_FEATURES:
            noisy_X[:, index] = np.maximum(
                noisy_X[:, index], 0.0
            )

        elif name == "power_factor":
            noisy_X[:, index] = np.clip(
                noisy_X[:, index], -1.0, 1.0
            )

    return noisy_X


# ============================================================
# ROBUSTNESS EVALUATION
# ============================================================

def run_evaluation(model, X, y):
    rng = np.random.default_rng(SEED)

    results = []
    features = model["features"]

    baseline_predictions = predict_forest(model, X)
    baseline_accuracy = float(
        np.mean(baseline_predictions == y)
    )

    print("\nAI ELECTRICAL FAULT DETECTION SYSTEM")
    print("FEATURE NOISE ROBUSTNESS TEST")
    print("=" * 70)

    print(f"Validation samples: {len(X)}")
    print(f"Decision trees: {len(model['trees'])}")
    print(f"Repetitions per noise level: {REPETITIONS}")
    print(f"Baseline accuracy: {baseline_accuracy * 100:.2f}%")

    print("\nNOISE ROBUSTNESS RESULTS")
    print("-" * 70)
    print(
        f"{'Noise':>10}"
        f"{'Mean Accuracy':>20}"
        f"{'Std Dev':>16}"
        f"{'Min Accuracy':>18}"
    )

    for noise_level in NOISE_LEVELS:
        accuracies = []

        for _ in range(REPETITIONS):
            noisy_X = add_feature_noise(
                X, features, noise_level, rng
            )

            predictions = predict_forest(model, noisy_X)

            accuracy = float(np.mean(predictions == y))
            accuracies.append(accuracy)

        accuracies = np.asarray(accuracies)

        result = {
            "noise_percent": noise_level,
            "mean_accuracy": float(np.mean(accuracies)),
            "std_accuracy": float(np.std(accuracies)),
            "min_accuracy": float(np.min(accuracies)),
            "max_accuracy": float(np.max(accuracies)),
        }

        results.append(result)

        print(
            f"{noise_level:>9}%"
            f"{result['mean_accuracy'] * 100:>19.2f}%"
            f"{result['std_accuracy'] * 100:>15.2f}%"
            f"{result['min_accuracy'] * 100:>17.2f}%",
            flush=True,
        )

    return results, baseline_accuracy


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(results, baseline_accuracy):
    csv_path = RESULTS_DIR / "robustness_results.csv"
    json_path = RESULTS_DIR / "robustness_metrics.json"
    png_path = RESULTS_DIR / "robustness_accuracy.png"

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(results)

    summary = {
        "model": MODEL_FILE.name,
        "dataset": VALIDATION_FILE.name,
        "repetitions": REPETITIONS,
        "random_seed": SEED,
        "baseline_accuracy": baseline_accuracy,
        "noise_method": "independent_gaussian_feature_noise",
        "noise_scale": "median_absolute_feature_magnitude",
        "results": results,
    }

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    noise = [
        item["noise_percent"]
        for item in results
    ]

    means = np.asarray([
        item["mean_accuracy"] * 100
        for item in results
    ])

    stds = np.asarray([
        item["std_accuracy"] * 100
        for item in results
    ])

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.errorbar(
        noise,
        means,
        yerr=stds,
        fmt="o-",
        capsize=5,
        linewidth=2,
    )

    ax.set_xlabel("Feature Noise Level (%)")
    ax.set_ylabel("Classification Accuracy (%)")
    ax.set_title(
        "Custom Random Forest - Feature Noise Robustness"
    )

    ax.set_ylim(0, 105)
    ax.set_xticks(NOISE_LEVELS)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(png_path, dpi=180)
    plt.close(fig)

    print("\nRESULT FILES")
    print("-" * 70)
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")
    print(f"Figure: {png_path}")


# ============================================================
# MAIN
# ============================================================

def main():
    if not MODEL_FILE.is_file():
        raise FileNotFoundError(MODEL_FILE)

    if not VALIDATION_FILE.is_file():
        raise FileNotFoundError(VALIDATION_FILE)

    # Only unpickle files generated by trusted local sources.
    with MODEL_FILE.open("rb") as file:
        model = pickle.load(file)

    X, y = load_validation_data(model)

    results, baseline_accuracy = run_evaluation(
        model, X, y
    )

    save_results(results, baseline_accuracy)

    print("\n" + "=" * 70)
    print("ROBUSTNESS EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
