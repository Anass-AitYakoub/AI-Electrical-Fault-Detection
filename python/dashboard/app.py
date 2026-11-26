
from pathlib import Path
import csv
import pickle

import numpy as np
import plotly.graph_objects as go
import streamlit as st

try:
    from PyLTSpice import RawRead
except ImportError:
    RawRead = None


# ============================================================
# AI-BASED ELECTRICAL FAULT DETECTION SYSTEM
# Interactive Dashboard with Portable Demo Mode
#
# LTspice | Python | NumPy | Random Forest | Plotly
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_FILE = ROOT / "models" / "custom_random_forest.pkl"

VALIDATION_DIR = ROOT / "data" / "validation"
DEMO_DIR = ROOT / "data" / "demo"

FEATURES_FILE = VALIDATION_DIR / "validation_features.csv"
METADATA_FILE = VALIDATION_DIR / "validation_metadata.csv"

NORMAL_REFERENCE_ID = "val_normal_001"


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Electrical Fault Detection",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_resource
def load_model():
    """
    Load the locally trained custom Random Forest model.
    Only load trusted pickle files.
    """
    with MODEL_FILE.open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_features():
    with FEATURES_FILE.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        return list(csv.DictReader(file))


@st.cache_data
def load_metadata():
    with METADATA_FILE.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        return {
            row["simulation_id"]: row
            for row in csv.DictReader(file)
        }


def verify_simulation_id(simulation_id):
    if (
        not simulation_id.startswith("val_")
        or Path(simulation_id).name != simulation_id
        or "/" in simulation_id
        or "\\" in simulation_id
    ):
        raise ValueError("Invalid simulation identifier.")


# ============================================================
# WAVEFORM DATA SOURCES
# ============================================================

def read_demo_csv(csv_file):
    """
    Read portable waveform data without LTspice.
    """

    time = []
    voltage = []
    current = []

    with csv_file.open(
        "r", newline="", encoding="utf-8"
    ) as file:
        reader = csv.DictReader(file)

        required = {
            "time_s",
            "voltage_v",
            "current_a",
        }

        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                f"Invalid demo CSV columns: {csv_file.name}"
            )

        for row in reader:
            time.append(float(row["time_s"]))
            voltage.append(float(row["voltage_v"]))
            current.append(float(row["current_a"]))

    time = np.asarray(time, dtype=float)
    voltage = np.asarray(voltage, dtype=float)
    current = np.asarray(current, dtype=float)

    return time, voltage, current


def read_ltspice_raw(raw_file):
    """
    Read complete LTspice waveform data.
    """

    if RawRead is None:
        raise ImportError(
            "PyLTSpice is not installed or could not be imported."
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

    current = -np.asarray(
        raw.get_trace("I(R1)").get_wave(0),
        dtype=float,
    )

    return time, voltage, current


def validate_waveform(time, voltage, current):
    if not (
        len(time) == len(voltage) == len(current)
    ):
        raise ValueError("Waveform lengths do not match.")

    if len(time) < 2:
        raise ValueError("Insufficient waveform samples.")

    if not (
        np.all(np.isfinite(time))
        and np.all(np.isfinite(voltage))
        and np.all(np.isfinite(current))
    ):
        raise ValueError("Invalid waveform values.")

    if not np.all(np.diff(time) > 0):
        raise ValueError("Waveform time must be increasing.")


@st.cache_data(show_spinner=False)
def load_waveforms(simulation_id, prefer_raw=True):
    """
    Load RAW files when available.
    Otherwise load the portable demonstration CSV.

    Returns:
        time, voltage, current, source
    """

    verify_simulation_id(simulation_id)

    raw_file = VALIDATION_DIR / f"{simulation_id}.raw"
    demo_file = DEMO_DIR / f"{simulation_id}.csv"

    if prefer_raw and raw_file.is_file() and RawRead is not None:
        try:
            time, voltage, current = read_ltspice_raw(
                raw_file
            )

            validate_waveform(time, voltage, current)

            return time, voltage, current, "LTspice RAW"

        except Exception:
            # Fall back to the portable CSV when available.
            if not demo_file.is_file():
                raise

    if demo_file.is_file():
        time, voltage, current = read_demo_csv(
            demo_file
        )

        validate_waveform(time, voltage, current)

        return time, voltage, current, "Portable CSV"

    raise FileNotFoundError(
        f"No waveform data found for {simulation_id}. "
        f"Expected RAW or demo CSV."
    )


# ============================================================
# CUSTOM RANDOM FOREST
# ============================================================

def predict_tree(tree, sample):
    node = tree

    while "feature" in node:
        feature = int(node["feature"])
        threshold = float(node["threshold"])

        if sample[feature] <= threshold:
            node = node["left"]
        else:
            node = node["right"]

    return int(node["prediction"])


def predict_forest(model, sample):
    classes = list(model["classes"])

    votes = np.zeros(len(classes), dtype=int)

    for tree in model["trees"]:
        class_id = predict_tree(tree, sample)
        votes[class_id] += 1

    prediction_id = int(np.argmax(votes))

    return classes[prediction_id], votes, classes


# ============================================================
# GRAPH FUNCTIONS
# ============================================================

def waveform_chart(time, signal, title, unit, color):
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=time * 1000,
            y=signal,
            mode="lines",
            name=title,
            line=dict(color=color, width=2),
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Time (ms)",
        yaxis_title=unit,
        height=350,
        hovermode="x",
        template="plotly_dark",
        margin=dict(l=30, r=30, t=55, b=30),
    )

    return fig


def vote_chart(classes, votes):
    percentages = votes / votes.sum() * 100

    fig = go.Figure(
        go.Bar(
            x=classes,
            y=percentages,
            marker_color="#368CF0",
            text=[
                f"{value:.1f}%"
                for value in percentages
            ],
            textposition="auto",
        )
    )

    fig.update_layout(
        title="Random Forest Voting Distribution",
        xaxis_title="Electrical Condition",
        yaxis_title="Tree Votes (%)",
        yaxis_range=[0, 110],
        height=400,
        template="plotly_dark",
        margin=dict(l=30, r=30, t=60, b=90),
    )

    return fig


def comparison_chart(
    normal_time,
    normal_signal,
    fault_time,
    fault_signal,
    title,
    unit,
):
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=normal_time * 1000,
            y=normal_signal,
            mode="lines",
            name="Normal Reference",
            line=dict(color="#21C78B", width=2),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=fault_time * 1000,
            y=fault_signal,
            mode="lines",
            name="Selected Simulation",
            line=dict(color="#FF8B45", width=2),
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Time (ms)",
        yaxis_title=unit,
        height=400,
        hovermode="x unified",
        template="plotly_dark",
        legend=dict(orientation="h", y=1.12),
        margin=dict(l=30, r=30, t=75, b=30),
    )

    return fig


# ============================================================
# FEATURE COMPARISON
# ============================================================

def display_feature_comparison(normal_row, selected_row):
    st.markdown("### Electrical Measurement Comparison")

    comparison_features = [
        ("Voltage RMS", "voltage_rms_v", "V", 1),
        ("Current RMS", "current_rms_a", "mA", 1000),
        ("Active Power", "active_power_w", "W", 1),
        ("Power Factor", "power_factor", "", 1),
    ]

    for label, key, unit, multiplier in comparison_features:

        normal_value = float(normal_row[key]) * multiplier
        selected_value = float(selected_row[key]) * multiplier

        difference = selected_value - normal_value

        if abs(normal_value) > 1e-12:
            percent_change = (
                difference / abs(normal_value) * 100
            )
            percent_text = f"{percent_change:+.2f}%"
        else:
            percent_text = "N/A"

        unit_text = f" {unit}" if unit else ""

        col1, col2, col3 = st.columns(3)

        col1.metric(
            f"Normal - {label}",
            f"{normal_value:.4f}{unit_text}",
        )

        col2.metric(
            f"Selected - {label}",
            f"{selected_value:.4f}{unit_text}",
        )

        col3.metric(
            f"Relative Change - {label}",
            percent_text,
        )

        st.divider()


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    # --------------------------------------------------------
    # HEADER
    # --------------------------------------------------------

    st.title("⚡ AI-Based Electrical Fault Detection System")

    st.caption(
        "Electrical Engineering Portfolio Project | "
        "LTspice · Python · NumPy · Machine Learning · Streamlit"
    )

    st.info(
        "This educational dashboard analyzes simulated RLC "
        "circuit data. It is not a physical electrical "
        "protection device."
    )

    # --------------------------------------------------------
    # LOAD PROJECT DATA
    # --------------------------------------------------------

    try:
        model = load_model()
        rows = load_features()
        metadata = load_metadata()

    except Exception as exc:
        st.error(f"Unable to load project data: {exc}")
        st.stop()

    if not rows:
        st.error("Validation feature dataset is empty.")
        st.stop()

    feature_names = list(model["features"])

    # --------------------------------------------------------
    # SIDEBAR CONTROLS
    # --------------------------------------------------------

    st.sidebar.title("⚙️ Simulation Controls")

    scenarios = sorted({
        row["scenario"] for row in rows
    })

    selected_scenario = st.sidebar.selectbox(
        "Electrical Condition",
        scenarios,
    )

    filtered_rows = [
        row for row in rows
        if row["scenario"] == selected_scenario
    ]

    simulation_ids = [
        row["simulation_id"]
        for row in filtered_rows
    ]

    selected_id = st.sidebar.selectbox(
        "Select Simulation",
        simulation_ids,
    )

    selected_row = next(
        row for row in filtered_rows
        if row["simulation_id"] == selected_id
    )

    st.sidebar.divider()

    use_raw = st.sidebar.checkbox(
        "Prefer LTspice RAW files",
        value=True,
        help=(
            "Use high-resolution local RAW data when available. "
            "Otherwise use portable demonstration CSV files."
        ),
    )

    st.sidebar.markdown("### Model Information")

    st.sidebar.write("**Algorithm:** Custom Random Forest")
    st.sidebar.write(f"**Decision Trees:** {len(model['trees'])}")
    st.sidebar.write(f"**Electrical Features:** {len(feature_names)}")
    st.sidebar.write(f"**Fault Classes:** {len(model['classes'])}")

    st.sidebar.divider()

    st.sidebar.caption(
        "Model trained on 600 simulated electrical conditions. "
        "Current dashboard examples use the 60-sample "
        "validation dataset."
    )

    # --------------------------------------------------------
    # AI PREDICTION
    # --------------------------------------------------------

    try:
        sample = np.asarray(
            [
                float(selected_row[name])
                for name in feature_names
            ],
            dtype=np.float64,
        )

        if not np.isfinite(sample).all():
            raise ValueError("Invalid feature values.")

        prediction, votes, classes = predict_forest(
            model, sample
        )

    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.stop()

    actual = selected_row["scenario"]
    correct = prediction == actual

    # --------------------------------------------------------
    # MEASUREMENT SUMMARY
    # --------------------------------------------------------

    st.subheader("Electrical Measurements")

    voltage_rms = float(selected_row["voltage_rms_v"])
    current_rms = float(selected_row["current_rms_a"])
    active_power = float(selected_row["active_power_w"])
    power_factor = float(selected_row["power_factor"])

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Voltage RMS", f"{voltage_rms:.3f} V")
    col2.metric("Current RMS", f"{current_rms * 1000:.3f} mA")
    col3.metric("Active Power", f"{active_power:.4f} W")
    col4.metric("Power Factor", f"{power_factor:.4f}")

    st.divider()

    # --------------------------------------------------------
    # CLASSIFICATION SUMMARY
    # --------------------------------------------------------

    st.subheader("AI Fault Classification")

    pred_col, ref_col = st.columns(2)

    with pred_col:
        if prediction == "Normal":
            st.success(f"AI Prediction: {prediction}")
        else:
            st.warning(f"AI Prediction: {prediction}")

    with ref_col:
        st.write(f"**Simulation Label:** {actual}")

        if correct:
            st.success("Prediction matches simulation label")
        else:
            st.error("Prediction differs from simulation label")

    st.caption(
        "Tree voting results do not represent calibrated "
        "diagnostic probabilities."
    )

    # --------------------------------------------------------
    # TABS
    # --------------------------------------------------------

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Waveforms",
        "🧠 AI Analysis",
        "🔬 Electrical Features",
        "📋 Simulation Details",
        "⚖️ Normal vs Fault",
    ])

    # ========================================================
    # TAB 1 - WAVEFORMS
    # ========================================================

    with tab1:
        st.subheader("LTspice Voltage and Current Waveforms")

        try:
            time, voltage, current, source = load_waveforms(
                selected_id, prefer_raw=use_raw
            )

            st.caption(f"Waveform source: {source}")

            mask = time >= 0.1

            time_view = time[mask]
            voltage_view = voltage[mask]
            current_view = current[mask]

            voltage_fig = waveform_chart(
                time_view,
                voltage_view,
                "Voltage Waveform",
                "Voltage (V)",
                "#368CF0",
            )

            st.plotly_chart(
                voltage_fig,
                width="stretch",
            )

            current_fig = waveform_chart(
                time_view,
                current_view * 1000,
                "Current Waveform",
                "Current (mA)",
                "#E3A34B",
            )

            st.plotly_chart(
                current_fig,
                width="stretch",
            )

            if source == "Portable CSV":
                st.info(
                    "Demo mode: waveforms were loaded from "
                    "portable CSV files exported from LTspice. "
                    "No LTspice installation is required."
                )

        except Exception as exc:
            st.error(f"Unable to load waveforms: {exc}")

    # ========================================================
    # TAB 2 - AI ANALYSIS
    # ========================================================

    with tab2:
        st.subheader("Custom Random Forest Analysis")

        total_votes = int(votes.sum())
        winning_votes = int(votes.max())

        vote_share = winning_votes / total_votes * 100

        col1, col2 = st.columns(2)

        col1.metric(
            "Winning Tree Votes",
            f"{winning_votes}/{total_votes}",
        )

        col2.metric(
            "Winning Vote Share",
            f"{vote_share:.1f}%",
        )

        st.plotly_chart(
            vote_chart(classes, votes),
            width="stretch",
        )

        st.caption(
            "Vote share describes agreement across the "
            "decision trees, not probability of correctness."
        )

    # ========================================================
    # TAB 3 - ELECTRICAL FEATURES
    # ========================================================

    with tab3:
        st.subheader("Extracted Electrical Features")

        feature_labels = {
            "voltage_rms_v": "Voltage RMS (V)",
            "current_rms_a": "Current RMS (A)",
            "active_power_w": "Active Power (W)",
            "apparent_power_va": "Apparent Power (VA)",
            "power_factor": "Power Factor",
            "voltage_peak_v": "Voltage Peak (V)",
            "current_peak_a": "Current Peak (A)",
            "voltage_60hz_amplitude_v":
                "Voltage 60 Hz Amplitude (V)",
            "current_60hz_amplitude_a":
                "Current 60 Hz Amplitude (A)",
        }

        for feature in feature_names:
            value = float(selected_row[feature])

            label = feature_labels.get(feature, feature)

            st.write(f"**{label}:** {value:.6g}")

        st.caption(
            "These features were computed using the "
            "original high-resolution simulation signals."
        )

    # ========================================================
    # TAB 4 - SIMULATION DETAILS
    # ========================================================

    with tab4:
        st.subheader("LTspice Simulation Parameters")

        details = metadata.get(selected_id, {})

        if details:
            st.write(f"**Simulation ID:** {selected_id}")
            st.write(f"**Scenario:** {actual}")

            st.write(
                "**Supply Voltage:** "
                f"{float(details['voltage_rms']):.3f} V RMS"
            )

            st.write(
                "**Frequency:** "
                f"{float(details['frequency_hz']):.3f} Hz"
            )

            st.write(
                "**Resistance:** "
                f"{float(details['resistance_ohm']):.4g} Ω"
            )

            st.write(
                "**Inductance:** "
                f"{float(details['inductance_h']) * 1000:.3f} mH"
            )

            st.write(
                "**Capacitance:** "
                f"{float(details['capacitance_f']) * 1e6:.3f} µF"
            )

        else:
            st.warning("Simulation metadata unavailable.")

    # ========================================================
    # TAB 5 - NORMAL VS FAULT
    # ========================================================

    with tab5:
        st.subheader("Normal vs Fault Comparison")

        st.write(
            "Compare the selected electrical condition "
            "against a reference normal simulation."
        )

        normal_row = next(
            (
                row for row in rows
                if row["simulation_id"] == NORMAL_REFERENCE_ID
            ),
            None,
        )

        if normal_row is None:
            st.error("Normal reference simulation not found.")

        else:
            st.caption(
                f"Reference: {NORMAL_REFERENCE_ID} | "
                f"Selected: {selected_id}"
            )

            if selected_id == NORMAL_REFERENCE_ID:
                st.info(
                    "The selected simulation is identical "
                    "to the normal reference."
                )

            display_feature_comparison(
                normal_row, selected_row
            )

            st.markdown("### Voltage and Current Comparison")

            try:
                normal_t, normal_v, normal_i, normal_source = (
                    load_waveforms(
                        NORMAL_REFERENCE_ID,
                        prefer_raw=use_raw,
                    )
                )

                fault_t, fault_v, fault_i, fault_source = (
                    load_waveforms(
                        selected_id,
                        prefer_raw=use_raw,
                    )
                )

                normal_mask = normal_t >= 0.1
                fault_mask = fault_t >= 0.1

                normal_t = normal_t[normal_mask]
                normal_v = normal_v[normal_mask]
                normal_i = normal_i[normal_mask]

                fault_t = fault_t[fault_mask]
                fault_v = fault_v[fault_mask]
                fault_i = fault_i[fault_mask]

                st.caption(
                    f"Normal source: {normal_source} | "
                    f"Selected source: {fault_source}"
                )

                voltage_fig = comparison_chart(
                    normal_t,
                    normal_v,
                    fault_t,
                    fault_v,
                    "Voltage: Normal vs Selected Simulation",
                    "Voltage (V)",
                )

                st.plotly_chart(
                    voltage_fig,
                    width="stretch",
                )

                current_fig = comparison_chart(
                    normal_t,
                    normal_i * 1000,
                    fault_t,
                    fault_i * 1000,
                    "Current: Normal vs Selected Simulation",
                    "Current (mA)",
                )

                st.plotly_chart(
                    current_fig,
                    width="stretch",
                )

                st.caption(
                    "Signals are aligned by simulation time. "
                    "Different frequencies and phases can "
                    "affect their visual alignment."
                )

            except Exception as exc:
                st.error(
                    f"Unable to compare waveforms: {exc}"
                )

    # ========================================================
    # FOOTER
    # ========================================================

    st.divider()

    st.caption(
        "AI-Based Electrical Fault Detection System | "
        "Simulation-Based Engineering Project | "
        "Custom NumPy Random Forest"
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()
