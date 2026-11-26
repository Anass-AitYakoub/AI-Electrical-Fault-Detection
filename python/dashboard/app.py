
from pathlib import Path
import csv
import pickle

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PyLTSpice import RawRead


# ============================================================
# AI-BASED ELECTRICAL FAULT DETECTION SYSTEM
# Interactive Streamlit Dashboard
#
# LTspice | Python | NumPy | Random Forest | Plotly
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_FILE = ROOT / "models" / "custom_random_forest.pkl"

VALIDATION_DIR = ROOT / "data" / "validation"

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
    Load the locally trained Random Forest model.

    Important: pickle files must come from trusted sources.
    """
    with MODEL_FILE.open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_features():
    with FEATURES_FILE.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:
        return list(csv.DictReader(file))


@st.cache_data
def load_metadata():
    with METADATA_FILE.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:
        return {
            row["simulation_id"]: row
            for row in csv.DictReader(file)
        }


@st.cache_data
def load_waveforms(simulation_id):
    """
    Read voltage and current directly from LTspice RAW files.
    """

    if (
        Path(simulation_id).name != simulation_id
        or not simulation_id.startswith("val_")
    ):
        raise ValueError("Invalid simulation ID")

    raw_file = VALIDATION_DIR / f"{simulation_id}.raw"

    if not raw_file.is_file():
        raise FileNotFoundError(raw_file)

    raw = RawRead(str(raw_file))

    time = np.asarray(
        raw.get_trace("time").get_wave(0),
        dtype=float,
    )

    voltage = np.asarray(
        raw.get_trace("V(n001)").get_wave(0),
        dtype=float,
    )

    # Match the current sign convention used for training.
    current = -np.asarray(
        raw.get_trace("I(R1)").get_wave(0),
        dtype=float,
    )

    return time, voltage, current


# ============================================================
# CUSTOM RANDOM FOREST
# ============================================================

def predict_tree(tree, sample):
    """
    Traverse a custom decision tree.
    """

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
    """
    Predict using majority voting across all trees.
    """

    classes = list(model["classes"])
    n_classes = len(classes)

    votes = np.zeros(n_classes, dtype=int)

    for tree in model["trees"]:
        class_id = predict_tree(tree, sample)
        votes[class_id] += 1

    winning_class = int(np.argmax(votes))

    return classes[winning_class], votes, classes


# ============================================================
# PLOTTING FUNCTIONS
# ============================================================

def waveform_chart(
    time,
    signal,
    title,
    unit,
    color,
):
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=time * 1000,
            y=signal,
            mode="lines",
            name=title,
            line=dict(
                color=color,
                width=2,
            ),
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Time (ms)",
        yaxis_title=unit,
        height=350,
        margin=dict(
            l=30,
            r=30,
            t=55,
            b=30,
        ),
        hovermode="x",
        template="plotly_dark",
    )

    return fig


def vote_chart(classes, votes):
    percentages = votes / votes.sum() * 100

    fig = go.Figure()

    fig.add_trace(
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
        margin=dict(
            l=30,
            r=30,
            t=60,
            b=90,
        ),
        template="plotly_dark",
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
    """
    Plot normal and selected operating conditions together.
    """

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=normal_time * 1000,
            y=normal_signal,
            mode="lines",
            name="Normal Reference",
            line=dict(
                color="#21C78B",
                width=2,
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=fault_time * 1000,
            y=fault_signal,
            mode="lines",
            name="Selected Simulation",
            line=dict(
                color="#FF8B45",
                width=2,
            ),
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Time (ms)",
        yaxis_title=unit,
        height=400,
        hovermode="x unified",
        legend=dict(
            orientation="h",
            y=1.12,
        ),
        margin=dict(
            l=30,
            r=30,
            t=75,
            b=30,
        ),
        template="plotly_dark",
    )

    return fig


# ============================================================
# ELECTRICAL COMPARISON
# ============================================================

def display_feature_comparison(
    normal_row,
    selected_row,
):
    st.markdown("### Electrical Measurement Comparison")

    comparison_features = [
        (
            "Voltage RMS",
            "voltage_rms_v",
            "V",
            1,
        ),
        (
            "Current RMS",
            "current_rms_a",
            "mA",
            1000,
        ),
        (
            "Active Power",
            "active_power_w",
            "W",
            1,
        ),
        (
            "Power Factor",
            "power_factor",
            "",
            1,
        ),
    ]

    for label, key, unit, multiplier in comparison_features:

        normal_value = (
            float(normal_row[key]) * multiplier
        )

        selected_value = (
            float(selected_row[key]) * multiplier
        )

        difference = selected_value - normal_value

        if abs(normal_value) > 1e-12:
            percent_change = (
                difference / abs(normal_value) * 100
            )
            percent_text = f"{percent_change:+.2f}%"
        else:
            percent_text = "N/A"

        col1, col2, col3 = st.columns(3)

        display_unit = f" {unit}" if unit else ""

        col1.metric(
            f"Normal - {label}",
            f"{normal_value:.4f}{display_unit}",
        )

        col2.metric(
            f"Selected - {label}",
            f"{selected_value:.4f}{display_unit}",
        )

        col3.metric(
            f"Relative Change - {label}",
            percent_text,
        )

        st.divider()


# ============================================================
# MAIN DASHBOARD
# ============================================================

def main():

    # --------------------------------------------------------
    # HEADER
    # --------------------------------------------------------

    st.title(
        "⚡ AI-Based Electrical Fault Detection System"
    )

    st.caption(
        "Electrical Engineering Portfolio Project | "
        "LTspice · Python · NumPy · Machine Learning · Streamlit"
    )

    st.info(
        "This dashboard analyzes simulated RLC circuit data. "
        "It is an educational and research prototype, "
        "not a real-world electrical protection device."
    )

    # --------------------------------------------------------
    # LOAD MODEL AND DATA
    # --------------------------------------------------------

    try:
        model = load_model()
        rows = load_features()
        metadata = load_metadata()

    except Exception as exc:
        st.error(f"Unable to load project data: {exc}")
        st.stop()

    if not rows:
        st.error("Validation dataset is empty.")
        st.stop()

    feature_names = model["features"]

    # --------------------------------------------------------
    # SIDEBAR
    # --------------------------------------------------------

    st.sidebar.title("⚙️ Simulation Controls")

    available_scenarios = sorted(
        set(row["scenario"] for row in rows)
    )

    selected_scenario = st.sidebar.selectbox(
        "Electrical Condition",
        available_scenarios,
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

    st.sidebar.markdown("### Model Information")

    st.sidebar.write(
        "**Algorithm:** Custom Random Forest"
    )

    st.sidebar.write(
        f"**Decision Trees:** {len(model['trees'])}"
    )

    st.sidebar.write(
        f"**Electrical Features:** {len(feature_names)}"
    )

    st.sidebar.write(
        f"**Fault Classes:** {len(model['classes'])}"
    )

    st.sidebar.divider()

    st.sidebar.caption(
        "Data source: independent LTspice "
        "validation simulations."
    )

    # --------------------------------------------------------
    # CREATE FEATURE VECTOR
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
            raise ValueError(
                "Invalid electrical feature values."
            )

        prediction, votes, classes = predict_forest(
            model,
            sample,
        )

    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.stop()

    actual = selected_row["scenario"]
    correct = prediction == actual

    # --------------------------------------------------------
    # ELECTRICAL MEASUREMENTS
    # --------------------------------------------------------

    st.subheader("Electrical Measurements")

    voltage_rms = float(
        selected_row["voltage_rms_v"]
    )

    current_rms = float(
        selected_row["current_rms_a"]
    )

    active_power = float(
        selected_row["active_power_w"]
    )

    power_factor = float(
        selected_row["power_factor"]
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Voltage RMS",
        f"{voltage_rms:.3f} V",
    )

    col2.metric(
        "Current RMS",
        f"{current_rms * 1000:.3f} mA",
    )

    col3.metric(
        "Active Power",
        f"{active_power:.4f} W",
    )

    col4.metric(
        "Power Factor",
        f"{power_factor:.4f}",
    )

    st.divider()

    # --------------------------------------------------------
    # AI CLASSIFICATION
    # --------------------------------------------------------

    st.subheader("AI Fault Classification")

    pred_col, ref_col = st.columns(2)

    with pred_col:

        if prediction == "Normal":
            st.success(
                f"AI Prediction: {prediction}"
            )
        else:
            st.warning(
                f"AI Prediction: {prediction}"
            )

    with ref_col:

        st.write(
            f"**Simulation Label:** {actual}"
        )

        if correct:
            st.success(
                "Prediction matches simulation label"
            )
        else:
            st.error(
                "Prediction differs from simulation label"
            )

    st.caption(
        "Tree votes are not calibrated probabilities "
        "and should not be interpreted as diagnostic certainty."
    )

    # --------------------------------------------------------
    # DASHBOARD TABS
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

        st.subheader(
            "LTspice Voltage and Current Waveforms"
        )

        try:
            time, voltage, current = load_waveforms(
                selected_id
            )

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
                use_container_width=True,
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
                use_container_width=True,
            )

        except Exception as exc:
            st.error(
                f"Unable to load waveforms: {exc}"
            )

    # ========================================================
    # TAB 2 - AI ANALYSIS
    # ========================================================

    with tab2:

        st.subheader(
            "Custom Random Forest Analysis"
        )

        total_votes = int(votes.sum())
        winning_votes = int(votes.max())

        vote_share = (
            winning_votes / total_votes * 100
        )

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
            use_container_width=True,
        )

        st.caption(
            "The winning vote share represents agreement "
            "among decision trees, not the probability "
            "that the prediction is correct."
        )

    # ========================================================
    # TAB 3 - ELECTRICAL FEATURES
    # ========================================================

    with tab3:

        st.subheader(
            "Extracted Electrical Features"
        )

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

            label = feature_labels.get(
                feature,
                feature,
            )

            st.write(
                f"**{label}:** {value:.6g}"
            )

    # ========================================================
    # TAB 4 - SIMULATION DETAILS
    # ========================================================

    with tab4:

        st.subheader(
            "LTspice Simulation Parameters"
        )

        details = metadata.get(
            selected_id,
            {},
        )

        if details:

            st.write(
                f"**Simulation ID:** {selected_id}"
            )

            st.write(
                f"**Scenario:** {actual}"
            )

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
            st.warning(
                "Simulation metadata unavailable."
            )

    # ========================================================
    # TAB 5 - NORMAL VS FAULT
    # ========================================================

    with tab5:

        st.subheader(
            "Normal vs Fault Comparison"
        )

        st.write(
            "Compare the selected electrical condition "
            "against a normal reference simulation."
        )

        # ----------------------------------------------------
        # FIND NORMAL REFERENCE
        # ----------------------------------------------------

        normal_row = next(
            (
                row for row in rows
                if row["simulation_id"]
                == NORMAL_REFERENCE_ID
            ),
            None,
        )

        if normal_row is None:

            st.error(
                "Normal reference simulation not found."
            )

        else:

            st.caption(
                f"Normal Reference: {NORMAL_REFERENCE_ID} "
                f"| Selected Simulation: {selected_id}"
            )

            if selected_id == NORMAL_REFERENCE_ID:
                st.info(
                    "The selected simulation is the same "
                    "as the normal reference. Both curves "
                    "will overlap."
                )

            # ------------------------------------------------
            # MEASUREMENT COMPARISON
            # ------------------------------------------------

            display_feature_comparison(
                normal_row,
                selected_row,
            )

            # ------------------------------------------------
            # WAVEFORM COMPARISON
            # ------------------------------------------------

            st.markdown(
                "### Voltage and Current Comparison"
            )

            try:

                normal_time, normal_v, normal_i = (
                    load_waveforms(NORMAL_REFERENCE_ID)
                )

                fault_time, fault_v, fault_i = (
                    load_waveforms(selected_id)
                )

                normal_mask = normal_time >= 0.1
                fault_mask = fault_time >= 0.1

                normal_time = normal_time[normal_mask]
                normal_v = normal_v[normal_mask]
                normal_i = normal_i[normal_mask]

                fault_time = fault_time[fault_mask]
                fault_v = fault_v[fault_mask]
                fault_i = fault_i[fault_mask]

                # --------------------------------------------
                # VOLTAGE COMPARISON
                # --------------------------------------------

                voltage_fig = comparison_chart(
                    normal_time,
                    normal_v,
                    fault_time,
                    fault_v,
                    "Voltage: Normal vs Selected Simulation",
                    "Voltage (V)",
                )

                st.plotly_chart(
                    voltage_fig,
                    use_container_width=True,
                )

                # --------------------------------------------
                # CURRENT COMPARISON
                # --------------------------------------------

                current_fig = comparison_chart(
                    normal_time,
                    normal_i * 1000,
                    fault_time,
                    fault_i * 1000,
                    "Current: Normal vs Selected Simulation",
                    "Current (mA)",
                )

                st.plotly_chart(
                    current_fig,
                    use_container_width=True,
                )

                st.caption(
                    "Signals are aligned by simulation time. "
                    "Different source frequencies and phase "
                    "shifts can change the relative waveform "
                    "alignment."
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
        "Simulated Data Only | "
        "Custom NumPy Random Forest"
    )


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":
    main()
