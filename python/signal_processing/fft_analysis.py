
from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import detrend, find_peaks, get_window


# ============================================================
# AI-BASED ELECTRICAL FAULT DETECTION SYSTEM
# FFT Analysis of LTspice Voltage and Current Signals
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures" / "fft"

START_TIME = 0.1
END_TIME = 0.2
SAMPLING_FREQUENCY = 10000  # Hz

SCENARIOS = {
    "normal_data.txt": "Normal",
    "fault_undervoltage_data.txt": "Undervoltage",
    "fault_overload_data.txt": "Overload",
    "fault_capacitor_degradation_data.txt": "Capacitor Degradation",
    "fault_resistance_drift_data.txt": "Resistance Drift",
    "fault_open_circuit_data.txt": "Open Circuit",
}


def compute_fft(time, signal):
    """Compute a single-sided amplitude spectrum."""

    # The exported LTspice samples have nonuniform time spacing.
    # Interpolate them onto an evenly spaced time grid.
    sample_count = int(round(
        (END_TIME - START_TIME) * SAMPLING_FREQUENCY
    ))

    uniform_time = START_TIME + (
        np.arange(sample_count) / SAMPLING_FREQUENCY
    )

    uniform_signal = np.interp(uniform_time, time, signal)

    # Remove the DC component.
    uniform_signal = detrend(uniform_signal, type="constant")

    # Hann window reduces spectral leakage.
    window = get_window("hann", sample_count, fftbins=True)
    windowed_signal = uniform_signal * window

    spectrum = np.fft.rfft(windowed_signal)
    frequencies = np.fft.rfftfreq(
        sample_count, d=1.0 / SAMPLING_FREQUENCY
    )

    # Correct for the window coherent gain.
    amplitude = (
        2.0 * np.abs(spectrum) / np.sum(window)
    )

    # DC and Nyquist bins are not doubled.
    amplitude[0] /= 2.0
    if sample_count % 2 == 0:
        amplitude[-1] /= 2.0

    return frequencies, amplitude


def analyze_scenario(filename, label):
    """Load a scenario and analyze its frequency components."""

    data = np.loadtxt(DATA_DIR / filename, skiprows=1)

    if data.ndim != 2 or data.shape[1] != 3:
        raise ValueError(f"Invalid file format: {filename}")

    time = data[:, 0]
    voltage = data[:, 1]
    current = data[:, 2]

    if not np.all(np.isfinite(data)):
        raise ValueError(f"Invalid numeric values: {filename}")

    if not np.all(np.diff(time) > 0):
        raise ValueError(f"Non-increasing timestamps: {filename}")

    if time[0] > START_TIME or time[-1] < END_TIME:
        raise ValueError(f"Insufficient time range: {filename}")

    v_freq, v_amp = compute_fft(time, voltage)
    i_freq, i_amp = compute_fft(time, current)

    # Ignore DC when searching for the dominant frequency.
    v_index = np.argmax(v_amp[1:]) + 1
    i_index = np.argmax(i_amp[1:]) + 1

    voltage_dominant_freq = v_freq[v_index]
    current_dominant_freq = i_freq[i_index]

    # Plot the single-sided amplitude spectra.
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7))

    axes[0].plot(v_freq, v_amp)
    axes[0].set_title(f"{label} - Voltage FFT")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Peak amplitude (V)")
    axes[0].set_xlim(0, 500)
    axes[0].grid(True)

    axes[1].plot(i_freq, i_amp * 1000)
    axes[1].set_title(f"{label} - Current FFT")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Peak amplitude (mA)")
    axes[1].set_xlim(0, 500)
    axes[1].grid(True)

    fig.tight_layout()

    output_image = FIGURES_DIR / (
        Path(filename).stem + "_fft.png"
    )

    fig.savefig(output_image, dpi=180)
    plt.close(fig)

    return {
        "scenario": label,
        "voltage_dominant_frequency_hz": voltage_dominant_freq,
        "current_dominant_frequency_hz": current_dominant_freq,
        "voltage_peak_amplitude_v": v_amp[v_index],
        "current_peak_amplitude_a": i_amp[i_index],
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    print("\nAI ELECTRICAL FAULT DETECTION SYSTEM")
    print("FFT FREQUENCY ANALYSIS")
    print("=" * 78)

    print(
        f"{'SCENARIO':<25}"
        f"{'V FREQ (Hz)':>13}"
        f"{'I FREQ (Hz)':>13}"
        f"{'V PEAK (V)':>13}"
        f"{'I PEAK (mA)':>14}"
    )
    print("-" * 78)

    for filename, label in SCENARIOS.items():
        result = analyze_scenario(filename, label)
        results.append(result)

        print(
            f"{label:<25}"
            f"{result['voltage_dominant_frequency_hz']:>13.2f}"
            f"{result['current_dominant_frequency_hz']:>13.2f}"
            f"{result['voltage_peak_amplitude_v']:>13.4f}"
            f"{result['current_peak_amplitude_a'] * 1000:>14.4f}"
        )

    print("=" * 78)

    output_csv = OUTPUT_DIR / "fft_features.csv"

    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "scenario",
                "voltage_dominant_frequency_hz",
                "current_dominant_frequency_hz",
                "voltage_peak_amplitude_v",
                "current_peak_amplitude_a",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nCSV saved to: {output_csv}")
    print(f"FFT figures saved to: {FIGURES_DIR}")
    print("FFT analysis completed successfully.")


if __name__ == "__main__":
    main()
