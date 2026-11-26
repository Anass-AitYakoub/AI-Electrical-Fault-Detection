
from pathlib import Path
import csv
import math

import numpy as np
from PyLTSpice import RawRead


# ============================================================
# AI-BASED ELECTRICAL FAULT DETECTION SYSTEM
# Automatic Feature Extraction from LTspice RAW Files
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = PROJECT_ROOT / "data" / "generated" / "dataset"
METADATA_FILE = (
    PROJECT_ROOT / "data" / "processed" / "dataset_600.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

START_TIME = 0.1
END_TIME = 0.2
SAMPLING_FREQUENCY = 10000  # Hz


def calculate_rms(time, signal):
    """Calculate RMS with nonuniform time samples."""
    duration = time[-1] - time[0]

    if duration <= 0:
        raise ValueError("Invalid time interval.")

    return math.sqrt(
        max(np.trapezoid(signal**2, time) / duration, 0.0)
    )


def extract_features(simulation_id, scenario):
    """Extract electrical features from one RAW file."""

    raw_file = DATASET_DIR / f"{simulation_id}.raw"

    if not raw_file.is_file():
        raise FileNotFoundError(raw_file)

    raw = RawRead(str(raw_file))

    time = np.asarray(
        raw.get_trace("time").get_wave(0), dtype=float
    )

    voltage = np.asarray(
        raw.get_trace("V(n001)").get_wave(0), dtype=float
    )

    # Reverse LTspice's current reference direction
    # to obtain the current absorbed by our RLC load.
    current = -np.asarray(
        raw.get_trace("I(R1)").get_wave(0), dtype=float
    )

    if not (
        len(time) == len(voltage) == len(current)
    ):
        raise ValueError(f"Signal size mismatch: {simulation_id}")

    if not np.all(np.isfinite(time)):
        raise ValueError(f"Invalid timestamps: {simulation_id}")

    if not np.all(np.isfinite(voltage)):
        raise ValueError(f"Invalid voltage: {simulation_id}")

    if not np.all(np.isfinite(current)):
        raise ValueError(f"Invalid current: {simulation_id}")

    if not np.all(np.diff(time) > 0):
        raise ValueError(f"Invalid time order: {simulation_id}")

    if time[0] > START_TIME or time[-1] < END_TIME:
        raise ValueError(f"Insufficient data: {simulation_id}")

    # Select the steady-state interval
    mask = (time > START_TIME) & (time < END_TIME)

    t = np.concatenate((
        [START_TIME],
        time[mask],
        [END_TIME],
    ))

    v = np.interp(t, time, voltage)
    i = np.interp(t, time, current)

    duration = t[-1] - t[0]

    # Electrical RMS features
    voltage_rms = calculate_rms(t, v)
    current_rms = calculate_rms(t, i)

    active_power = np.trapezoid(v * i, t) / duration
    apparent_power = voltage_rms * current_rms

    # PF is not meaningful for an effectively open circuit.
    power_factor = (
        active_power / apparent_power
        if current_rms > 1e-6 and apparent_power > 1e-12
        else 0.0
    )

    # Resample uniformly for spectral analysis
    sample_count = int(
        round(duration * SAMPLING_FREQUENCY)
    )

    uniform_time = START_TIME + (
        np.arange(sample_count) / SAMPLING_FREQUENCY
    )

    uniform_voltage = np.interp(uniform_time, t, v)
    uniform_current = np.interp(uniform_time, t, i)

    # Remove DC offsets
    uniform_voltage -= np.mean(uniform_voltage)
    uniform_current -= np.mean(uniform_current)

    # Hann-windowed FFT
    window = np.hanning(sample_count + 1)[:-1]

    voltage_fft = np.fft.rfft(uniform_voltage * window)
    current_fft = np.fft.rfft(uniform_current * window)

    frequencies = np.fft.rfftfreq(
        sample_count,
        d=1.0 / SAMPLING_FREQUENCY,
    )

    # Fundamental frequency at 60 Hz
    fundamental_index = int(
        np.argmin(np.abs(frequencies - 60.0))
    )

    voltage_60hz = (
        2.0 * abs(voltage_fft[fundamental_index])
        / np.sum(window)
    )

    current_60hz = (
        2.0 * abs(current_fft[fundamental_index])
        / np.sum(window)
    )

    return {
        "simulation_id": simulation_id,
        "scenario": scenario,
        "voltage_rms_v": voltage_rms,
        "current_rms_a": current_rms,
        "active_power_w": active_power,
        "apparent_power_va": apparent_power,
        "power_factor": power_factor,
        "voltage_peak_v": float(np.max(np.abs(v))),
        "current_peak_a": float(np.max(np.abs(i))),
        "voltage_60hz_amplitude_v": float(voltage_60hz),
        "current_60hz_amplitude_a": float(current_60hz),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not METADATA_FILE.is_file():
        raise FileNotFoundError(METADATA_FILE)

    with METADATA_FILE.open(
        "r", encoding="utf-8", newline=""
    ) as file:
        simulations = list(csv.DictReader(file))

    print("\nAI ELECTRICAL FAULT DETECTION SYSTEM")
    print("AUTOMATIC FEATURE EXTRACTION")
    print("=" * 72)

    results = []

    for index, simulation in enumerate(simulations, start=1):
        simulation_id = simulation["simulation_id"]
        scenario = simulation["scenario"]

        result = extract_features(simulation_id, scenario)
        results.append(result)

        print(
            f"[{index:02d}/{len(simulations)}] "
            f"{simulation_id:<32} "
            f"V={result['voltage_rms_v']:.3f} V "
            f"I={result['current_rms_a'] * 1000:.3f} mA",
            flush=True,
        )

    output_file = OUTPUT_DIR / "features_600.csv"

    if not results:
        raise ValueError("No simulations were found.")

    with output_file.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    print("=" * 72)
    print(f"SUCCESS: {len(results)} simulations analyzed")
    print(f"Features saved to: {output_file}")


if __name__ == "__main__":
    main()
