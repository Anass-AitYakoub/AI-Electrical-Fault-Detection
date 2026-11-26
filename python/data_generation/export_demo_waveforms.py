from pathlib import Path
import csv

import numpy as np
from PyLTSpice import RawRead


# ============================================================
# AI-BASED ELECTRICAL FAULT DETECTION SYSTEM
# Export LTspice Waveforms to Portable CSV Files
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

VALIDATION_DIR = ROOT / "data" / "validation"
DEMO_DIR = ROOT / "data" / "demo"

METADATA_FILE = VALIDATION_DIR / "validation_metadata.csv"

# Use a uniform sampling rate to reduce file sizes.
SAMPLING_RATE = 2000
START_TIME = 0.1
END_TIME = 0.2


def export_waveform(simulation_id):
    """Export a validation waveform to a lightweight CSV."""

    raw_file = VALIDATION_DIR / f"{simulation_id}.raw"

    if not raw_file.is_file():
        raise FileNotFoundError(
            f"Missing LTspice RAW file: {raw_file}"
        )

    raw = RawRead(str(raw_file))

    time = np.asarray(
        raw.get_trace("time").get_wave(0),
        dtype=float,
    )

    voltage = np.asarray(
        raw.get_trace("V(n001)").get_wave(0),
        dtype=float,
    )

    # Match the sign convention used by the dashboard.
    current = -np.asarray(
        raw.get_trace("I(R1)").get_wave(0),
        dtype=float,
    )

    if not (
        len(time) == len(voltage) == len(current)
    ):
        raise ValueError(
            f"Signal length mismatch: {simulation_id}"
        )

    if not (
        np.all(np.isfinite(time))
        and np.all(np.isfinite(voltage))
        and np.all(np.isfinite(current))
    ):
        raise ValueError(
            f"Invalid waveform data: {simulation_id}"
        )

    if not np.all(np.diff(time) > 0):
        raise ValueError(
            f"Invalid time values: {simulation_id}"
        )

    if time[0] > START_TIME or time[-1] < END_TIME:
        raise ValueError(
            f"Incomplete waveform: {simulation_id}"
        )

    sample_count = int(
        round((END_TIME - START_TIME) * SAMPLING_RATE)
    ) + 1

    uniform_time = np.linspace(
        START_TIME,
        END_TIME,
        sample_count,
    )

    uniform_voltage = np.interp(
        uniform_time,
        time,
        voltage,
    )

    uniform_current = np.interp(
        uniform_time,
        time,
        current,
    )

    output_file = DEMO_DIR / f"{simulation_id}.csv"

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "time_s",
            "voltage_v",
            "current_a",
        ])

        for t, v, i in zip(
            uniform_time,
            uniform_voltage,
            uniform_current,
        ):
            writer.writerow([
                f"{t:.7f}",
                f"{v:.9g}",
                f"{i:.9g}",
            ])

    return output_file


def main():
    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    if not METADATA_FILE.is_file():
        raise FileNotFoundError(METADATA_FILE)

    with METADATA_FILE.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:
        simulations = list(csv.DictReader(file))

    if len(simulations) != 60:
        raise ValueError(
            f"Expected 60 validation simulations, "
            f"found {len(simulations)}"
        )

    print("\nAI ELECTRICAL FAULT DETECTION SYSTEM")
    print("PORTABLE DEMO WAVEFORM EXPORT")
    print("=" * 65)

    for index, simulation in enumerate(
        simulations,
        start=1,
    ):
        simulation_id = simulation["simulation_id"]

        output_file = export_waveform(simulation_id)

        print(
            f"[{index:02d}/{len(simulations)}] "
            f"{output_file.name}",
            flush=True,
        )

    files = list(DEMO_DIR.glob("val_*.csv"))

    total_size = sum(
        file.stat().st_size for file in files
    ) / (1024 * 1024)

    print("=" * 65)
    print(f"SUCCESS: {len(files)} waveform CSV files exported")
    print(f"Total demo dataset size: {total_size:.2f} MB")
    print(f"Output directory: {DEMO_DIR}")


if __name__ == "__main__":
    main()
