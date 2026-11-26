# AI-Based Electrical Fault Detection System

**Electrical Engineering Portfolio Project | 2026**

*LTspice · Python · NumPy · Machine Learning · Signal Processing · Streamlit · Plotly*

## Overview

The AI-Based Electrical Fault Detection System is a simulation-based electrical engineering project that combines circuit analysis, signal processing, and machine learning to identify abnormal operating conditions in an RLC circuit.

The system generates electrical waveforms using LTspice, extracts relevant electrical features, and uses a custom Random Forest classifier to identify six operating conditions.

An interactive Streamlit dashboard displays electrical measurements, waveform plots, AI predictions, and comparisons between normal and faulty operating conditions.

**Project scope:** Educational and simulation-based prototype. It is not a physical protection device or a validated industrial diagnostic system.

## Overview

[Description actuelle de ton projet]

## Dashboard Preview

![Dashboard Overview](docs/screenshots/dashboard-overview.png)

![Voltage and Current Waveforms](docs/screenshots/waveforms.png)

![AI Classification](docs/screenshots/ai-analysis.png)

![Normal vs Fault Comparison](docs/screenshots/normal-vs-fault.png)


## System Architecture

```text
LTspice RLC Circuit
        |
        v
Electrical Fault Simulations
        |
        v
Voltage and Current Waveforms
        |
        v
Python Signal Processing
(RMS, Power, Power Factor, FFT)
        |
        v
Electrical Feature Dataset
        |
        v
Custom Random Forest
        |
        v
Fault Classification
        |
        v
Streamlit Dashboard
```

## Electrical Fault Scenarios

The system classifies six operating conditions:

| Condition | Simulation Description |
|---|---|
| Normal | Reference RLC operating condition |
| Undervoltage | Reduced source voltage |
| Overload | Reduced load resistance |
| Capacitor Degradation | Reduced capacitance |
| Resistance Drift | Increased resistance |
| Open Circuit | Very high resistance representing an open circuit |

The reference circuit uses approximately 12 V RMS, 60 Hz, 100 Ω resistance, 100 mH inductance, and 47 µF capacitance.

## Signal Processing

The Python signal-processing pipeline extracts nine electrical features from simulated voltage and current waveforms:

1. Voltage RMS
2. Current RMS
3. Active Power
4. Apparent Power
5. Power Factor
6. Voltage Peak
7. Current Peak
8. Voltage Amplitude at 60 Hz
9. Current Amplitude at 60 Hz

The implementation uses NumPy for numerical calculations and FFT-based frequency analysis.

## Machine Learning Model

A custom Random Forest classifier was implemented using Python and NumPy, without relying on Scikit-learn for model training.

**Model configuration:**

- Algorithm: Random Forest
- Decision trees: 100
- Input features: 9
- Output classes: 6
- Dataset: 600 LTspice simulations
- Training samples: 480
- Test samples: 120
- Train/test split: Stratified 80/20

The model uses decision trees, bootstrap sampling, randomly selected features, Gini impurity, and majority voting.

## Model Evaluation

### Initial Test Results

| Metric | Result |
|---|---:|
| Accuracy | 100% |
| Macro Precision | 1.000 |
| Macro Recall | 1.000 |
| Macro F1-score | 1.000 |

The model correctly classified all 120 held-out simulations in the initial experiment.

### Additional Simulated Validation

A separate set of 60 simulations was generated using different component values and source frequencies ranging from 58 to 62 Hz.

| Metric | Result |
|---|---:|
| Validation Samples | 60 |
| Correct Predictions | 60 |
| Accuracy | 100% |
| Macro F1-score | 1.000 |

These results demonstrate correct classification under the tested simulated conditions.

**Limitations:** Both datasets were generated using the same basic RLC circuit topology and similar fault-generation assumptions. The reported results do not establish performance on physical equipment, noisy sensor measurements, overlapping fault conditions, or unseen circuit topologies.

## Model Robustness Evaluation

To evaluate the sensitivity of the classifier to measurement perturbations, Gaussian noise was added to the nine extracted electrical features.

The experiment used 60 simulated validation samples, six noise levels, and 100 randomized repetitions per noise level. The trained Random Forest model remained unchanged.

| Feature Noise Level | Mean Accuracy | Standard Deviation |
|---|---:|---:|
| 0% | 100.00% | 0.00% |
| 1% | 98.15% | 1.43% |
| 2% | 97.52% | 1.55% |
| 5% | 97.17% | 1.91% |
| 10% | 92.63% | 2.49% |
| 15% | 86.65% | 3.80% |

![Model Robustness Evaluation](results/robustness/robustness_accuracy.png)

**Key findings:** The classifier maintained 97.17% mean accuracy at 5% feature noise and 86.65% at 15% feature noise, demonstrating decreasing classification performance under increasingly perturbed inputs.

**Limitations:** Noise was independently applied to extracted electrical features rather than the original voltage and current waveforms. These results represent feature-space sensitivity testing and do not establish robustness to real sensor noise or physical electrical faults.


## Interactive Dashboard

The Streamlit dashboard provides five sections:

| Section | Functionality |
|---|---|
| Waveforms | Interactive LTspice voltage and current plots |
| AI Analysis | Fault classification and Random Forest tree voting |
| Electrical Features | Display of the nine extracted features |
| Simulation Details | Source voltage, frequency, resistance, inductance, and capacitance |
| Normal vs Fault | Side-by-side measurement comparisons and overlaid waveforms |

The dashboard uses the locally trained Random Forest model and the generated simulation files.

Tree vote percentages represent agreement among the decision trees, not calibrated diagnostic probabilities.

## Automated Testing

The project contains 10 automated tests implemented with Python's built-in `unittest` framework.

The tests cover dataset sizes, feature structure, fault labels, model structure, numeric validity, electrical consistency, tree predictions, voting, and regression checks against the validation dataset.

**Local test result: 10/10 passed.**

GitHub Actions is configured to run the tests on pushes and pull requests targeting `main`. The remote workflow must be verified after publication.

## Technologies

| Category | Technologies |
|---|---|
| Circuit Simulation | LTspice |
| Programming | Python |
| Numerical Computing | NumPy |
| Signal Processing | RMS, FFT, Power Analysis |
| Machine Learning | Custom Random Forest |
| Visualization | Plotly, Matplotlib |
| Dashboard | Streamlit |
| Testing | unittest |
| Version Control | Git, GitHub |
| CI/CD | GitHub Actions |

## Installation

Clone the repository:

```bash
git clone https://github.com/Anass-AitYakoub/AI-Electrical-Fault-Detection.git
cd AI-Electrical-Fault-Detection
```

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the automated tests:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```


### Running the Dashboard

The Streamlit dashboard includes a portable demonstration mode.

The repository contains 60 lightweight waveform CSV files
exported from LTspice. These files allow users to explore
electrical signals and AI predictions without installing LTspice.

Launch the application:

```bash
python -m streamlit run python/dashboard/app.py
```

The dashboard opens locally at:

http://localhost:8501

Use the sidebar to select an electrical fault scenario
and one of the available validation simulations.

By default, the dashboard prefers local LTspice RAW files
when available. If RAW files are missing, it automatically
loads the portable CSV waveforms from `data/demo/`.

To test the portable demonstration mode explicitly,
uncheck **Prefer LTspice RAW files** in the sidebar.

The dashboard provides five interactive sections:

- Waveforms
- AI Analysis
- Electrical Features
- Simulation Details
- Normal vs Fault

**Note:** The application analyzes simulated electrical
conditions. It is not intended for safety-critical fault
detection or physical electrical protection.

## Repository Organization

```text
AI-Electrical-Fault-Detection/
├── .github/
│   └── workflows/
│       └── tests.yml
├── data/
│   ├── processed/
│   ├── raw/
│   └── validation/
├── ltspice/
├── models/
│   └── custom_random_forest.pkl
├── python/
│   ├── dashboard/
│   │   └── app.py
│   ├── data_generation/
│   ├── machine_learning/
│   └── signal_processing/
├── results/
│   ├── figures/
│   └── validation/
├── tests/
│   └── test_fault_detection.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Future Improvements

- Evaluate classification performance with measurement noise.
- Investigate overlapping and simultaneous faults.
- Test additional electrical circuit topologies.
- Compare the custom classifier against standard machine learning implementations.
- Improve portability of the LTspice simulation pipeline.
- Explore real hardware voltage and current measurement integration.

## Engineering Skills Demonstrated

This project demonstrates the integration of electrical circuit simulation, numerical signal processing, machine learning, software testing, and interactive data visualization into a complete engineering workflow.

It also demonstrates experience with automated data generation, reproducible evaluation, modular Python programming, Git version control, and continuous integration.

## Disclaimer

This project is designed for educational and portfolio purposes. The reported machine learning results are based on synthetic LTspice simulations. The software must not be relied upon for safety-critical electrical fault detection or protection.