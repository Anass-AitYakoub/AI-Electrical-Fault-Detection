
from pathlib import Path
import numpy as np
from PyLTSpice import RawRead

# ============================================================
# AI-BASED ELECTRICAL FAULT DETECTION SYSTEM
# Test: Read LTspice RAW Simulation Data
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = (
    PROJECT_ROOT
    / "data"
    / "generated"
    / "dataset"
    / "normal_001.raw"
)


def main():
    print("\nLTSPICE RAW FILE READER")
    print("=" * 50)

    if not RAW_FILE.is_file():
        raise FileNotFoundError(RAW_FILE)

    raw = RawRead(str(RAW_FILE))

    # Show available signal names
    print("Available signals:")
    for name in raw.get_trace_names():
        print(f"  - {name}")

    # Read transient simulation data
    time = np.asarray(
        raw.get_trace("time").get_wave(0),
        dtype=float,
    )

    voltage = np.asarray(
        raw.get_trace("V(n001)").get_wave(0),
        dtype=float,
    )

    current = np.asarray(
        raw.get_trace("I(R1)").get_wave(0),
        dtype=float,
    )

    if not (
        len(time) == len(voltage) == len(current)
    ):
        raise ValueError("Signal lengths do not match.")

    print("\nSimulation details:")
    print(f"File: {RAW_FILE.name}")
    print(f"Samples: {len(time)}")
    print(f"Start time: {time[0]:.9f} s")
    print(f"End time: {time[-1]:.6f} s")

    print("\nFirst five samples:")
    print(f"{'TIME (s)':>15} {'VOLTAGE (V)':>15} {'CURRENT (A)':>15}")

    for index in range(min(5, len(time))):
        print(
            f"{time[index]:>15.9e} "
            f"{voltage[index]:>15.6e} "
            f"{current[index]:>15.6e}"
        )

    print("\nRAW data read successfully!")


if __name__ == "__main__":
    main()
