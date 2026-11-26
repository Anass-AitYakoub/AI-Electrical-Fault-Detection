
from pathlib import Path
import csv
import math
import random
import re
import subprocess

from PyLTSpice import AscEditor


# ============================================================
# AI-BASED ELECTRICAL FAULT DETECTION SYSTEM
# Automatic LTspice Dataset Generation
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_CIRCUIT = (
    PROJECT_ROOT / "ltspice" / "normal_circuit.asc"
)

DATASET_DIR = PROJECT_ROOT / "data" / "generated" / "dataset"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

LTSPICE_EXE = Path(
    r"C:\Users\aitan\AppData\Local\Programs\ADI\LTspice\LTspice.exe"
)

# Reproducible experiment
RANDOM_SEED = 42
SAMPLES_PER_CLASS = 100

SCENARIOS = [
    "Normal",
    "Undervoltage",
    "Overload",
    "Capacitor Degradation",
    "Resistance Drift",
    "Open Circuit",
]

rng = random.Random(RANDOM_SEED)


def generate_parameters(scenario):
    """Generate circuit parameters for a given fault class."""

    # Small normal component variations
    voltage = rng.uniform(11.8, 12.2)
    resistance = rng.uniform(95, 105)
    inductance = rng.uniform(0.095, 0.105)
    capacitance = rng.uniform(45e-6, 49e-6)

    if scenario == "Undervoltage":
        voltage = rng.uniform(7.0, 9.0)

    elif scenario == "Overload":
        resistance = rng.uniform(40, 60)

    elif scenario == "Capacitor Degradation":
        capacitance = rng.uniform(18e-6, 28e-6)

    elif scenario == "Resistance Drift":
        resistance = rng.uniform(140, 170)

    elif scenario == "Open Circuit":
        resistance = rng.uniform(100e6, 1000e6)

    return {
        "voltage_rms": voltage,
        "resistance_ohm": resistance,
        "inductance_h": inductance,
        "capacitance_f": capacitance,
    }


def read_measurements(log_file):
    """Extract RMS measurements from the LTspice log."""

    content = log_file.read_text(
        encoding="utf-8", errors="replace"
    )

    measurements = {}

    for name in ("vrms", "irms"):
        pattern = (
            rf"(?im)^\s*{name}\s*:"
            rf".*?=\s*"
            rf"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
        )

        match = re.search(pattern, content)

        if match is None:
            raise ValueError(
                f"Measurement {name} missing in {log_file.name}"
            )

        measurements[name] = float(match.group(1))

    return measurements


def run_simulation(scenario, index):
    """Create, simulate and analyze one circuit."""

    parameters = generate_parameters(scenario)

    scenario_id = scenario.lower().replace(" ", "_")
    simulation_id = f"{scenario_id}_{index:03d}"

    circuit_file = DATASET_DIR / f"{simulation_id}.asc"

    # Load a fresh copy of the original circuit
    circuit = AscEditor(str(SOURCE_CIRCUIT))

    # Modify component values
    circuit.set_component_value(
        "R1", f"{parameters['resistance_ohm']:.8g}"
    )

    circuit.set_component_value(
        "L1", f"{parameters['inductance_h']:.8g}"
    )

    circuit.set_component_value(
        "C1", f"{parameters['capacitance_f']:.8g}"
    )

    # SPICE SINE amplitude uses peak voltage, not RMS
    peak_voltage = parameters["voltage_rms"] * math.sqrt(2)

    circuit.set_component_value(
        "V1", f"SINE(0 {peak_voltage:.8g} 60)"
    )

    circuit.save_as(str(circuit_file))

    # Run LTspice in batch mode
    result = subprocess.run(
        [
            str(LTSPICE_EXE),
            str(circuit_file),
            "-b",
            "-Run",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    raw_file = circuit_file.with_suffix(".raw")
    log_file = circuit_file.with_suffix(".log")

    if not raw_file.exists() or not log_file.exists():
        raise RuntimeError(
            f"Simulation failed: {simulation_id}\n"
            f"Return code: {result.returncode}\n"
            f"{result.stderr}"
        )

    measurements = read_measurements(log_file)

    return {
        "simulation_id": simulation_id,
        "scenario": scenario,
        **parameters,
        "voltage_rms_measured": measurements["vrms"],
        "current_rms_measured": measurements["irms"],
    }


def main():
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not SOURCE_CIRCUIT.is_file():
        raise FileNotFoundError(SOURCE_CIRCUIT)

    if not LTSPICE_EXE.is_file():
        raise FileNotFoundError(LTSPICE_EXE)

    total = len(SCENARIOS) * SAMPLES_PER_CLASS

    print("\nAI ELECTRICAL FAULT DETECTION")
    print("AUTOMATIC DATASET GENERATION")
    print("=" * 65)
    print(f"Target simulations: {total}")
    print(f"Random seed: {RANDOM_SEED}")
    print("=" * 65, flush=True)

    results = []

    for scenario in SCENARIOS:
        for index in range(1, SAMPLES_PER_CLASS + 1):

            result = run_simulation(scenario, index)
            results.append(result)

            print(
                f"[{len(results):02d}/{total}] "
                f"{result['simulation_id']:<32} "
                f"V={result['voltage_rms_measured']:.2f} V "
                f"I={result['current_rms_measured'] * 1000:.3f} mA",
                flush=True,
            )

    output_csv = OUTPUT_DIR / "dataset_600.csv"

    fieldnames = [
        "simulation_id",
        "scenario",
        "voltage_rms",
        "resistance_ohm",
        "inductance_h",
        "capacitance_f",
        "voltage_rms_measured",
        "current_rms_measured",
    ]

    with output_csv.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(results)

    print("=" * 65)
    print(f"SUCCESS: {len(results)} simulations completed")
    print(f"Dataset saved to: {output_csv}")
    print("Dataset generation completed successfully.")


if __name__ == "__main__":
    main()
