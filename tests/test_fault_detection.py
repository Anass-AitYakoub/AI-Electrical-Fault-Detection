
from pathlib import Path
import csv
import pickle
import unittest

import numpy as np


# ============================================================
# AI-BASED ELECTRICAL FAULT DETECTION SYSTEM
# Automated Unit and Integration Tests
#
# Framework: Python unittest
# Model: Custom NumPy Random Forest
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = ROOT / "models" / "custom_random_forest.pkl"

TRAINING_FILE = (
    ROOT / "data" / "processed" / "features_600.csv"
)

VALIDATION_FILE = (
    ROOT / "data" / "validation" / "validation_features.csv"
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def read_csv(file_path):
    with file_path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:
        return list(csv.DictReader(file))


def predict_tree(tree, sample):
    node = tree

    while "feature" in node:
        feature = node["feature"]
        threshold = node["threshold"]

        if sample[feature] <= threshold:
            node = node["left"]
        else:
            node = node["right"]

    return int(node["prediction"])


def predict_forest(model, sample):
    classes = model["classes"]

    votes = np.zeros(len(classes), dtype=int)

    for tree in model["trees"]:
        class_id = predict_tree(tree, sample)
        votes[class_id] += 1

    return classes[int(np.argmax(votes))], votes


# ============================================================
# AUTOMATED TESTS
# ============================================================

class TestElectricalFaultDetection(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Load only our own locally generated pickle file.
        with MODEL_FILE.open("rb") as file:
            cls.model = pickle.load(file)

        cls.training_rows = read_csv(TRAINING_FILE)
        cls.validation_rows = read_csv(VALIDATION_FILE)

        cls.features = list(cls.model["features"])
        cls.classes = list(cls.model["classes"])

    # --------------------------------------------------------
    # TEST 1: TRAINING DATASET SIZE
    # --------------------------------------------------------

    def test_01_training_dataset_size(self):
        self.assertEqual(
            len(self.training_rows),
            600,
        )

    # --------------------------------------------------------
    # TEST 2: VALIDATION DATASET SIZE
    # --------------------------------------------------------

    def test_02_validation_dataset_size(self):
        self.assertEqual(
            len(self.validation_rows),
            60,
        )

    # --------------------------------------------------------
    # TEST 3: NUMBER OF ELECTRICAL FEATURES
    # --------------------------------------------------------

    def test_03_feature_count(self):
        self.assertEqual(
            len(self.features),
            9,
        )

        for row in self.validation_rows:
            for feature in self.features:
                self.assertIn(feature, row)

    # --------------------------------------------------------
    # TEST 4: FAULT CLASSES
    # --------------------------------------------------------

    def test_04_fault_classes(self):
        expected_classes = {
            "Normal",
            "Undervoltage",
            "Overload",
            "Capacitor Degradation",
            "Resistance Drift",
            "Open Circuit",
        }

        self.assertEqual(
            set(self.classes),
            expected_classes,
        )

    # --------------------------------------------------------
    # TEST 5: RANDOM FOREST STRUCTURE
    # --------------------------------------------------------

    def test_05_random_forest_structure(self):
        self.assertEqual(
            len(self.model["trees"]),
            100,
        )

        self.assertEqual(
            self.model["n_classes"],
            6,
        )

        for tree in self.model["trees"]:
            self.assertIsInstance(tree, dict)

    # --------------------------------------------------------
    # TEST 6: VALID NUMERIC FEATURES
    # --------------------------------------------------------

    def test_06_numeric_features(self):
        for row in self.validation_rows:

            values = np.asarray(
                [
                    float(row[feature])
                    for feature in self.features
                ],
                dtype=float,
            )

            self.assertTrue(
                np.isfinite(values).all()
            )

    # --------------------------------------------------------
    # TEST 7: PHYSICAL FEATURE CONSISTENCY
    # --------------------------------------------------------

    def test_07_electrical_consistency(self):
        for row in self.validation_rows:

            voltage = float(row["voltage_rms_v"])
            current = float(row["current_rms_a"])

            active_power = float(row["active_power_w"])
            apparent_power = float(row["apparent_power_va"])

            power_factor = float(row["power_factor"])

            self.assertGreater(voltage, 0)
            self.assertGreaterEqual(current, 0)

            self.assertAlmostEqual(
                apparent_power,
                voltage * current,
                places=6,
            )

            self.assertLessEqual(
                abs(power_factor),
                1.000001,
            )

            self.assertLessEqual(
                abs(active_power),
                apparent_power + 1e-6,
            )

    # --------------------------------------------------------
    # TEST 8: TREE PREDICTION VALIDITY
    # --------------------------------------------------------

    def test_08_tree_predictions(self):
        row = self.validation_rows[0]

        sample = np.asarray(
            [
                float(row[feature])
                for feature in self.features
            ],
            dtype=float,
        )

        for tree in self.model["trees"]:
            prediction = predict_tree(tree, sample)

            self.assertGreaterEqual(prediction, 0)

            self.assertLess(
                prediction,
                len(self.classes),
            )

    # --------------------------------------------------------
    # TEST 9: RANDOM FOREST VOTING
    # --------------------------------------------------------

    def test_09_random_forest_voting(self):
        row = self.validation_rows[0]

        sample = np.asarray(
            [
                float(row[feature])
                for feature in self.features
            ],
            dtype=float,
        )

        prediction, votes = predict_forest(
            self.model,
            sample,
        )

        self.assertIn(
            prediction,
            self.classes,
        )

        self.assertEqual(
            int(votes.sum()),
            100,
        )

    # --------------------------------------------------------
    # TEST 10: INDEPENDENT VALIDATION PREDICTIONS
    # --------------------------------------------------------

    def test_10_validation_predictions(self):
        correct = 0

        for row in self.validation_rows:

            sample = np.asarray(
                [
                    float(row[feature])
                    for feature in self.features
                ],
                dtype=float,
            )

            prediction, _ = predict_forest(
                self.model,
                sample,
            )

            if prediction == row["scenario"]:
                correct += 1

        accuracy = correct / len(self.validation_rows)

        print(
            "\nValidation accuracy:",
            f"{accuracy * 100:.2f}%",
        )

        # Regression check for our previously validated
        # 60-simulation dataset.
        self.assertEqual(correct, 60)


# ============================================================
# RUN TESTS
# ============================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
