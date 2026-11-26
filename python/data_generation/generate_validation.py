
from pathlib import Path
import csv
import math
import random
import subprocess

from PyLTSpice import AscEditor


# ============================================================
# AI-BASED ELECTRICAL FAULT DETECTION SYSTEM
# Independent Validation Dataset Generator
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

SOURCE_CIRCUIT = ROOT / "ltspice" / "normal_circuit.asc"
VALIDATION_DIR = ROOT / "data" / "validation"

LTSPICE_EXE = Path(
    r"C:\Users\aitan\AppData\Local\Programs\ADI\LTspice\LTspice.exe"
)

SEED = 2027
SAMPLES_PER_CLASS = 10

SCENARIOS = [
    "Normal",
    "Undervoltage",
    "Overload",
    "Capacitor Degradation",
    "Resistance Drift",
    "Open Circuit",
]

rng = random.Random(SEED)


def generate_parameters(scenario):
    """Generate independent electrical operating conditions."""

    # Common operating variations
    voltage = rng.uniform(11.7, 12.3)
    resistance = rng.uniform(93, 107)
    inductance = rng.uniform(0.092, 0.108)
    capacitance = rng.uniform(44e-6, 50e-6)

    # Previously unseen supply frequencies
    frequency = rng.uniform(58, 62)

    if scenario == "Undervoltage":
        voltage = rng.uniform(7.2, 9.2)

    elif scenario == "Overload":
        resistance = rng.uniform(42, 65)

    elif scenario == "Capacitor Degradation":
        capacitance = rng.uniform(19e-6, 30e-6)

    elif scenario == "Resistance Drift":
        resistance = rng.uniform(135, 175)

    elif scenario == "Open Circuit":
        resistance = rng.uniform(100e6, 1000e6)

    return {
        "voltage_rms": voltage,
        "resistance_ohm": resistance,
        "inductance_h": inductance,
        "capacitance_f": capacitance,
        "frequency_hz": frequency,
    }


def run_simulation(scenario, index):
    """Create and execute an independent LTspice simulation."""

    parameters = generate_parameters(scenario)

    scenario_name = scenario.lower().replace(" ", "_")
    simulation_id = f"val_{scenario_name}_{index:03d}"

    circuit_file = VALIDATION_DIR / f"{simulation_id}.asc"

    circuit = AscEditor(str(SOURCE_CIRCUIT))

    circuit.set_component_value(
        "R1", f"{parameters['resistance_ohm']:.10g}"
    )

    circuit.set_component_value(
        "L1", f"{parameters['inductance_h']:.10g}"
    )

    circuit.set_component_value(
        "C1", f"{parameters['capacitance_f']:.10g}"
    )

    voltage_peak = parameters["voltage_rms"] * math.sqrt(2)

    circuit.set_component_value(
        "V1",
        f"SINE(0 {voltage_peak:.10g} "
        f"{parameters['frequency_hz']:.10g})"
    )

    circuit.save_as(str(circuit_file))

    # Remove previous output to prevent accepting stale results.
    raw_file = circuit_file.with_suffix(".raw")
    log_file = circuit_file.with_suffix(".log")

    for old_file in (raw_file, log_file):
        if old_file.exists():
            old_file.unlink()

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

    if not raw_file.is_file() or not log_file.is_file():
        raise RuntimeError(
            f"LTspice failed for {simulation_id}\n"
            f"Exit code: {result.returncode}\n"
            f"{result.stdout}\n{result.stderr}"
        )

    if raw_file.stat().st_size == 0:
        raise RuntimeError(f"Empty RAW file: {simulation_id}")

    return {
        "simulation_id": simulation_id,
        "scenario": scenario,
        **parameters,
    }


def main():
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

    if not SOURCE_CIRCUIT.is_file():
        raise FileNotFoundError(SOURCE_CIRCUIT)

    if not LTSPICE_EXE.is_file():
        raise FileNotFoundError(LTSPICE_EXE)

    total = len(SCENARIOS) * SAMPLES_PER_CLASS

    print("\nAI ELECTRICAL FAULT DETECTION SYSTEM")
    print("INDEPENDENT VALIDATION GENERATION")
    print("=" * 65)
    print(f"Target simulations: {total}")
    print(f"Random seed: {SEED}")
    print("Frequency range: 58-62 Hz")
    print("=" * 65, flush=True)

    results = []

    for scenario in SCENARIOS:
        for index in range(1, SAMPLES_PER_CLASS + 1):

            result = run_simulation(scenario, index)
            results.append(result)

            print(
                f"[{len(results):02d}/{total}] "
                f"{result['simulation_id']:<38} "
                f"f={result['frequency_hz']:.2f} Hz",
                flush=True,
            )

    output_csv = VALIDATION_DIR / "validation_metadata.csv"

    fieldnames = [
        "simulation_id",
        "scenario",
        "voltage_rms",
        "resistance_ohm",
        "inductance_h",
        "capacitance_f",
        "frequency_hz",
    ]

    with output_csv.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("=" * 65)
    print(f"SUCCESS: {len(results)} validation simulations")
    print(f"Metadata saved to: {output_csv}")
    print("Validation dataset generation completed.")


if __name__ == "__main__":
    main()
