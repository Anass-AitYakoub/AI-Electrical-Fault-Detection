from pathlib import Path
import csv
import math

import numpy as np


# ============================================================
# AI-BASED ELECTRICAL FAULT DETECTION SYSTEM
# Signal Processing: RMS and Power Analysis
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

# Steady-state measurement interval (seconds)
START_TIME = 0.1
END_TIME = 0.2

# LTspice simulation scenarios
SCENARIOS = {
    "normal_data.txt": "Normal",
    "fault_undervoltage_data.txt": "Undervoltage",
    "fault_overload_data.txt": "Overload",
    "fault_capacitor_degradation_data.txt": "Capacitor Degradation",
    "fault_resistance_drift_data.txt": "Resistance Drift",
    "fault_open_circuit_data.txt": "Open Circuit",
}


def calculate_rms(time, signal):
    """Calculate time-weighted RMS for nonuniform sampling."""
    duration = time[-1] - time[0]

    if duration <= 0:
        raise ValueError("Invalid measurement duration.")

    integral = np.trapezoid(signal ** 2, time)
    return math.sqrt(max(integral / duration, 0.0))


def analyze_file(filename, label):
    """Load a simulation and calculate its electrical features."""

    path = DATA_DIR / filename
    data = np.loadtxt(path, skiprows=1)

    if data.ndim != 2 or data.shape[1] != 3:
        raise ValueError(f"Invalid data format: {filename}")

    if not np.all(np.isfinite(data)):
        raise ValueError(f"Non-finite values found: {filename}")

    time = data[:, 0]
    voltage = data[:, 1]
    current = data[:, 2]

    if not np.all(np.diff(time) > 0):
        raise ValueError(f"Time values are not increasing: {filename}")

    if START_TIME < time[0] or END_TIME > time[-1]:
        raise ValueError(f"Measurement window unavailable: {filename}")

    # Select steady-state samples
    mask = (time > START_TIME) & (time < END_TIME)

    # Add exact measurement-window boundaries
    t = np.concatenate((
        [START_TIME],
        time[mask],
        [END_TIME],
    ))

    v = np.interp(t, time, voltage)

    # LTspice current direction is opposite to our
    # chosen load-current reference direction.
    i = -np.interp(t, time, current)

    duration = t[-1] - t[0]

    # RMS measurements
    voltage_rms = calculate_rms(t, v)
    current_rms = calculate_rms(t, i)

    # Electrical power calculations
    # I(R1) is assumed to follow the passive sign convention
    # relative to the measured input voltage.
    active_power = np.trapezoid(v * i, t) / duration
    apparent_power = voltage_rms * current_rms

    if current_rms > 1e-6 and apparent_power > 1e-12:
        power_factor = active_power / apparent_power
    else:
        power_factor = 0.0

    return {
        "scenario": label,
        "file": filename,
        "samples": len(data),
        "voltage_rms_v": voltage_rms,
        "current_rms_a": current_rms,
        "active_power_w": active_power,
        "apparent_power_va": apparent_power,
        "power_factor": power_factor,
    }


def main():
    """Analyze all simulations and export comparison results."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for filename, label in SCENARIOS.items():
        result = analyze_file(filename, label)
        results.append(result)

    # Display comparison table
    print("\nAI ELECTRICAL FAULT DETECTION SYSTEM")
    print("RMS AND POWER ANALYSIS")
    print("=" * 88)

    print(
        f"{'SCENARIO':<25}"
        f"{'V RMS (V)':>11}"
        f"{'I RMS (mA)':>13}"
        f"{'P (W)':>12}"
        f"{'S (VA)':>12}"
        f"{'PF':>10}"
    )

    print("-" * 88)

    for result in results:
        print(
            f"{result['scenario']:<25}"
            f"{result['voltage_rms_v']:>11.4f}"
            f"{result['current_rms_a'] * 1000:>13.4f}"
            f"{result['active_power_w']:>12.5f}"
            f"{result['apparent_power_va']:>12.5f}"
            f"{result['power_factor']:>10.4f}"
        )

    print("=" * 88)

    # Export all calculated features
    output_file = OUTPUT_DIR / "rms_comparison.csv"

    fieldnames = [
        "scenario",
        "file",
        "samples",
        "voltage_rms_v",
        "current_rms_a",
        "active_power_w",
        "apparent_power_va",
        "power_factor",
    ]

    with output_file.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to: {output_file}")
    print("Analysis completed successfully.")


if __name__ == "__main__":
    main()
