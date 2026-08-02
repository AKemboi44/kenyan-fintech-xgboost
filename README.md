# 🇰🇪 Kenyan FinTech Credit Risk Underwriting Pipeline (XGBoost)

An production-grade, configuration-driven machine learning repository designed to evaluate mobile money default risks within the Kenyan digital lending space (simulating indicators found in platforms like M-Pesa, Fuliza, and Tala).

This project uses an optimized **XGBoost (eXtreme Gradient Boosting)** binary classification model coupled with a memory-efficient streamed data pipeline to assess risk based on wallet velocity, overdraft cycles, and loan profiles.

---

## 📂 Project Architecture Layout

The codebase implements a structured `src/` layout pattern to ensure a clean separation of concerns between data extraction, modeling, operational runs, and automated unit testing frameworks:

```text
kenyan-fintech-xgboost/
│
├── src/                           # 🌟 Source Roots (Marked as Sources Root in PyCharm)
│   └── fintech_credit/
│       ├── __init__.py            # Exposes the directory as an importable package
│       ├── config_loader.py       # Centrally reads and processes configuration metrics
│       ├── pipeline.py            # Streamed data engine simulating Kenyan transaction cycles
│       └── model.py               # Houses structural XGBoost parameter definitions
│
├── tests/                         # 🧪 Test Sources Root (Marked as Test Sources Root)
│   ├── __init__.py
│   └── test_model.py              # PyTest test cases ensuring system stability
│
├── config.yaml                    # 🔧 Central YAML settings configuration blueprint
├── main.py                        # Operational app runner entrypoint execution script
├── analyze_features.py            # Post-training terminal text feature ranking analyzer 
├── visualize_features.py          # Render engine script creating presentation bar plots
└── requirements.txt               # Documented application package dependencies list
```

---

## 🚀 Core Features

1. **Memory-Lean Data Streaming:** Uses Python generators inside `pipeline.py` to yield data chunks incrementally rather than saturating system memory.
2. **Dynamic Configuration Layer (`config.yaml`):** Allows easy tuning of structural elements (like dataset constraints and learning rates) without modifying code directly.
3. **Model Interpretability:** Provides scripts to extract and visually plot internal feature weights using custom humanized labels.

---

## 🛠️ Installation & Setup Guide

Follow these sequential instructions to initialize the environment smoothly inside **PyCharm Studio**:

### 1. Synchronize the Package Dependencies
Open the integrated PyCharm Terminal panel (`Alt + F12` or `Option + F12`) and install the required locked version dependencies:
```bash
pip install -r requirements.txt
```

### 2. Configure PyCharm Directory Roots
To prevent `ModuleNotFoundError` compilation crashes, explicit root marking is required:
* Right-click the **`src/`** directory folder $\rightarrow$ **Mark Directory As** $\rightarrow$ **Sources Root**.
* Right-click the **`tests/`** directory folder $\rightarrow$ **Mark Directory As** $\rightarrow$ **Test Sources Root**.

### 3. Establish the Testing Framework Runner
* Open PyCharm Settings/Preferences (`Ctrl + Alt + S` or `Cmd + ,`).
* Navigate to **Tools** $\rightarrow$ **Integrated Tools** $\rightarrow$ **Testing**.
* Switch the **Default test runner** selection from *Autodetect* over to **pytest**.

---

## 💻 Execution Procedures

### Run Automated Validation Check
Before executing data operations, verify model initialization values match the YAML configuration file:
* Open `tests/test_model.py`.
* Click the **Green Play Arrow** in the left gutter and select **Run 'pytest for test_model...'**.

### Run the End-to-End Pipeline
Execute the baseline data generation, splitting, training, and evaluation lifecycle loop:
* Open `main.py`.
* Click the **Green Play Arrow** at the bottom next to the execution block and select **Run 'main'**.

### Run Feature Importance Extraction Reports
Evaluate what financial habits are driving the model's credit risk decisions:
* **Terminal Text Table Breakdown:** Open and execute `analyze_features.py` to see ranked percentages.
* **Graphical Bar Chart:** Open and execute `visualize_features.py` to open an interactive visualization plot.

---

## ⚙️ Configuration Adjustments

To experiment with different scenarios, simply adjust the parameters inside **`config.yaml`**:

```yaml
data_pipeline:
  batch_size: 2000      # Size of incoming customer chunks processed in each batch loop
  total_records: 10000  # Total population baseline count evaluated by the pipeline
  test_size: 0.2        # Data validation fraction held back to score model generalization

model_hyperparameters:
  n_estimators: 50      # Depth of sequential tree estimators built during training
  learning_rate: 0.05   # Step size scaling adjustment used to mitigate overfitting risks
  max_depth: 5          # Tree depth ceiling constraint limit limits tree complexity
  random_state: 42      # Static lock seed ensuring matching reproducibility metrics
```
