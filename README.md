# IndusDiag-X: Explainable Hybrid AI System for Induction Motor Fault Diagnosis

IndusDiag-X is an explainable hybrid diagnostic platform that couples a data-driven **Random Forest classifier** with a first-principles **SWI-Prolog expert reasoning system** for three-phase induction motor stator inter-turn short-circuit (ITSC) diagnosis.

---

## 1. System Architecture

```
                       +-----------------------------------+
                       |    Raw Stator Current Signals     |
                       |    [Ia, Ib, Ic] (3-Phase, CSV)    |
                       +-----------------+-----------------+
                                         |
                                         v
                       +-----------------------------------+
                       |   Feature Extraction Pipeline     |
                       |  - RMS, Mean, Peak, P2P, Crest    |
                       |  - IEEE Imbalance Ratio & Ratios  |
                       |  - Pairwise Differences (AB,BC,CA)|
                       |  - Spectral THD Estimates         |
                       +--------+-----------------+--------+
                                |                 |
            +-------------------+                 +-------------------+
            | (35-dim feature vector)               | (Real electrical features)
            v                                       v
+-----------------------+               +-----------------------+
|  Random Forest Model  |               |   SWI-Prolog Expert   |
| (Supervised Learning) |               |  (Physical Rule Base) |
+-----------+-----------+               +-----------+-----------+
            |                                       |
            | Predicted Class                       | Inferred Pattern &
            | & Estimated Confidence                | Triggered Rules
            |                                       |
            +-------------------+-------------------+
                                |
                                v
               +---------------------------------+
               |    Hybrid Decision Fusion       |
               | - Concordance Check             |
               | - Conflict & Risk Detection     |
               | - Explainable Trace Generation  |
               +----------------+----------------+
                                |
                                v
               +---------------------------------+
               |  Streamlit Interactive UI       |
               | (Waveforms, Evidence, Metrics)  |
               +---------------------------------+
```

---

## 2. Directory Structure

```
IndusDiag-X/
│
├── dataset/
│   └── Cropped_Signals_SF (Dataset)/
│       └── Cropped_Signals_SF/
│           ├── SC_HLT/              # Healthy balanced baseline (5 recordings)
│           ├── SC_A1_B0_C0/ ...     # Phase A short circuit (levels 1 to 4)
│           ├── SC_A0_B1_C0/ ...     # Phase B short circuit (levels 1 to 4)
│           └── SC_A0_B0_C1/ ...     # Phase C short circuit (levels 1 to 4)
│
├── models/
│   ├── random_forest_model.joblib   # Serialized Random Forest model
│   ├── model_metadata.json          # Feature order, class mappings, & CV metrics
│   └── confusion_matrix.png         # Group-aware cross-validation confusion matrix
│
├── src/
│   ├── data_loader.py               # Discovers and validates 3-phase CSV recordings
│   ├── feature_extraction.py        # Computes 35 physical and statistical features
│   ├── train_model.py               # GroupKFold CV training & baseline comparison
│   ├── diagnosis.pl                 # SWI-Prolog knowledge base with diagnostic rules
│   ├── prolog_interface.py         # Subprocess bridge executing Prolog queries
│   ├── hybrid.py                    # Decision fusion layer & conflict resolution
│   └── app.py                       # Streamlit web user interface
│
├── tests/
│   └── test_indusdiag.py            # Automated unit and integration test suite
│
├── requirements.txt                 # Project dependencies
└── README.md                        # Documentation and defense guide
```

---

## 3. Windows Setup & Installation

### Step 1: Prerequisites
- **Python**: Python 3.10 to 3.14 (Verified on Python 3.14).
- **SWI-Prolog**: Install SWI-Prolog from [swi-prolog.org](https://www.swi-prolog.org/download/stable) and ensure `swipl` is added to your Windows `PATH`.

Verify SWI-Prolog in PowerShell:
```powershell
swipl --version
# Expected: SWI-Prolog version 10.x.x for x64-win64
```

### Step 2: Virtual Environment (Optional but recommended)
Open PowerShell in the project directory:
```powershell
cd "c:\Users\Onkar Yogi\OneDrive\Documents\College Documents\IndusDiag-X"
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies
```powershell
pip install -r requirements.txt
```

---

## 4. Execution Commands

### 1. Run Automated Test Suite
```powershell
python -m unittest tests/test_indusdiag.py
```
*Expected: 8/8 tests pass (100% OK).*

### 2. Train and Evaluate the Classifier
```powershell
python src/train_model.py
```
Outputs model weights to `models/random_forest_model.joblib` and metrics to `models/model_metadata.json`.

### 3. Launch Streamlit Web UI
```powershell
python -m streamlit run src/app.py
```
Open your browser at `http://localhost:8501`.

---

## 5. Experimental Results & Benchmarks

All models were evaluated using **Leave-One-Repetition-Out Group Cross-Validation (5 folds)** across the 65 recordings to ensure crops from the same experimental run do not leak across train and test splits:

| Model | Evaluation Strategy | Accuracy | Macro F1-Score |
|---|---|---|---|
| **Dummy Baseline (Most Frequent)** | 5-Fold Group CV | 7.69% (±0.00%) | 0.011 |
| **Logistic Regression (Standardized)** | 5-Fold Group CV | 63.08% (±20.29%) | 0.561 |
| **Random Forest (IndusDiag-X)** | **5-Fold Group CV** | **89.23% (±7.84%)** | **0.861** |

### Top Predictive Features Identified by Random Forest:
1. `diff_ca_rms`: Pairwise RMS difference between Phase C and Phase A (importance: 0.0630)
2. `ratio_ia_avg`: Normalized Phase A current to 3-phase average (importance: 0.0580)
3. `ib_rms`: Phase B Root-Mean-Square current (importance: 0.0532)
4. `ratio_ic_avg`: Normalized Phase C current to 3-phase average (importance: 0.0527)
5. `current_imbalance_ratio`: IEEE percentage current imbalance (importance: 0.0437)

---

## 6. Communication between Python & Prolog

- **Mechanism**: Python (`src/prolog_interface.py`) invokes `swipl` using a clean `subprocess.run` query passing real computed floating-point features:
  ```prolog
  diagnose(ImbalanceRatio, Ia_rms, Ib_rms, Ic_rms, I_avg, Diff_AB, Diff_BC, Diff_CA, THD, Cond, Phase, Sev, Rules).
  ```
- **Windows Path Handling**: File paths are normalized with forward slashes for Prolog compatibility.
- **Traceability**: Prolog returns structured terms containing:
  - Macro Condition (`HEALTHY` vs `ITSC_FAULT_SUSPECTED`)
  - Suspected Phase (`PHASE_A`, `PHASE_B`, `PHASE_C`, or `NONE`)
  - Severity Band (`SEVERITY_0_NORMAL`, `SEVERITY_1_MODERATE`, `SEVERITY_2_SUBSTANTIAL`, `SEVERITY_3_4_CRITICAL`)
  - Rule IDs that fired (`rule_balanced_healthy`, `rule_imbalance_anomaly`, `rule_phase_a_divergence`, etc.)

---

## 7. Hybrid Decision Policy

The system explicitly reports alignment or disagreement between data-driven and physical models:

1. **Concordant Healthy (`CONCORDANT_HEALTHY`)**: Both models agree the motor is normal and current imbalance is $\le 5.5\%$.
2. **Concordant Fault (`CONCORDANT_FAULT`)**: Both models agree an ITSC fault exists and agree on the affected phase.
3. **Phase Discrepancy (`PHASE_DISCREPANCY`)**: Both detect an ITSC fault, but diverge on phase localization.
4. **Discordant Conflict (`DISCORDANT_FALSE_ALARM_RISK` or `DISCORDANT_MISSED_FAULT_RISK`)**:
   - ML predicts fault but physical currents are strictly balanced.
   - ML predicts healthy but significant current imbalance ($> 5.5\%$) is observed.

---

## 8. Limitations & Defense Notes

1. **Dataset Scope**: The ITSC benchmark contains 65 recordings under steady-state unloaded conditions. It evaluates winding short-circuits but does not include broken rotor bars or bearing faults.
2. **Small Sample Size**: While Leave-One-Repetition-Out cross-validation was used to prevent data leakage, training on 65 samples means high statistical variance across folds (accuracy standard deviation $\pm 7.8\%$).
3. **Hybrid Complementarity**: Combining ML with Prolog does not magically increase raw accuracy; rather, it introduces **fault transparency, explainable evidence, and safety against silent false positives**.
