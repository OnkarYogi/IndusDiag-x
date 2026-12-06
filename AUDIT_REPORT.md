# IndusDiag-X: Comprehensive Implementation Audit & Verification Report

**Project Title:** IndusDiag-X: An Explainable Hybrid AI System for Induction Motor Fault Diagnosis  
**Evaluation Date:** October 12, 2026  
**Auditor:** Senior AI & Knowledge-Based Systems Engineer  
**System Environment:** Windows (x64), Python 3.14.0, SWI-Prolog version 10.0.2, Streamlit 1.65.0, scikit-learn 1.9.1  

---

## 1. Executive Summary & Verification Matrix

An exhaustive, independent verification and audit of the **IndusDiag-X** codebase, raw dataset files, machine learning pipeline, SWI-Prolog expert system, and Streamlit user interface was conducted.

| Verification Item | Prior Claim | Verified Reality | Evidence & Audit Finding | Status |
|---|---|---|---|---|
| **1. Prolog Arity** | Mentioned `diagnose/12` | Verified: `diagnose/13` | Predicate in `diagnosis.pl` has 9 input features + 4 output variables = 13 arguments. Subprocess queries pass 13 arguments. Documentation updated. | **PASS** |
| **2. Grouping & Leakage** | Grouped by repetition | Verified: Repetition $1 \dots 5$ | Group extracted via `re.match` on filename suffix `_00[1-5].csv`. Each of the 5 groups has exactly 13 recordings (1 per class). No crops co-occur across splits. | **PASS** |
| **3. End-to-End Walkthrough** | Illustrative numbers | Verified: Real execution | Tested on real file `SC_A3_B0_C0_001.csv`. True label: `SC_A3_B0_C0` (Sev 3). Imbalance: 21.57%. RF: 77.0%. Prolog: `ITSC_FAULT_SUSPECTED`, `PHASE_A`. Hybrid: `CONCORDANT_FAULT`. | **PASS** |
| **4. Test Suite Count** | 8 tests vs 10 tests | Verified: 10 tests | Suite expanded from 8 to 10 tests (added Phase Discrepancy + Headless Streamlit AppTest). 10/10 run in 1.57s with 100% pass rate. | **PASS** |
| **5. Streamlit Verification** | Interactive UI | Verified: Headless AppTest | Tested dropdown file switching, dynamic metric updates, custom 3-phase CSV upload, and malformed CSV error handling headlessly via `AppTest`. Full browser interaction not executed. | **PASS (Clarified)** |
| **6. Metric Reproduction** | RF: 89.23%, F1: 0.861 | Verified: Exact reproduction | 5-Fold Group CV: Folds [0.9231, 0.8462, 1.0000, 0.9231, 0.7692]. Mean Acc = 89.23% (pop std = 0.0784, sample std = 0.0877). Fold-mean Macro-F1 = 0.8615; Pooled Macro-F1 = 0.8897. | **PASS** |

---

## 2. Item 1 — Verification of Prolog Predicate Arity (`diagnose/13`)

### Actual Code Definition (`src/diagnosis.pl`, lines 31–40):
```prolog
diagnose(Imbalance, Ia, Ib, Ic, Iavg, DiffAB, DiffBC, DiffCA, THD,
         Condition, Phase, Severity, Rules) :-
    validate_inputs(Imbalance, Ia, Ib, Ic, Iavg),
    evaluate_condition(Imbalance, Ia, Ib, Ic, Iavg, Condition, R1),
    evaluate_phase(Condition, Ia, Ib, Ic, DiffAB, DiffBC, DiffCA, Phase, R2),
    evaluate_severity(Condition, Imbalance, Severity, R3),
    evaluate_harmonics(THD, R4),
    flatten([R1, R2, R3, R4], Rules).
```

### Argument Inventory:
1. `Imbalance`: Float (IEEE current imbalance percentage) — **Input**
2. `Ia`: Float (Phase A RMS current in Amperes) — **Input**
3. `Ib`: Float (Phase B RMS current in Amperes) — **Input**
4. `Ic`: Float (Phase C RMS current in Amperes) — **Input**
5. `Iavg`: Float (Mean 3-phase RMS current) — **Input**
6. `DiffAB`: Float ($|I_a - I_b|$) — **Input**
7. `DiffBC`: Float ($|I_b - I_c|$) — **Input**
8. `DiffCA`: Float ($|I_c - I_a|$) — **Input**
9. `THD`: Float (Max estimated harmonic distortion ratio) — **Input**
10. `Condition`: Atom (`HEALTHY`, `ITSC_FAULT_SUSPECTED`, `INCONCLUSIVE`) — **Output**
11. `Phase`: Atom (`NONE`, `PHASE_A`, `PHASE_B`, `PHASE_C`, `UNRESOLVED_PHASE`) — **Output**
12. `Severity`: Atom (`SEVERITY_0_NORMAL`, `SEVERITY_1_MODERATE`, `SEVERITY_2_SUBSTANTIAL`, `SEVERITY_3_4_CRITICAL`) — **Output**
13. `Rules`: List of atoms (IDs of fired rules) — **Output**

**Exact Arity:** **13** (`diagnose/13`).  
*Audit Finding:* The earlier audit report referred to `diagnose/12` due to counting outputs as 3 instead of 4 (treating `Rules` as metadata). The underlying code in `src/diagnosis.pl` and Python subprocess construction in `src/prolog_interface.py` always used all 13 arguments. The documentation in this report and `README.md` has been corrected to `diagnose/13`.

### Live CLI Query Verification:
```powershell
swipl -s src/diagnosis.pl -g "predicate_property(diagnose(_,_,_,_,_,_,_,_,_,_,_,_,_), Property), writeln(Property), fail ; halt."
# Output confirms: number_of_clauses(1), line_count(32), interpreted, static
```

---

## 3. Item 2 — Verification of Cross-Validation Grouping & Data Leakage

### A. Group Extraction Implementation
In `src/data_loader.py` (lines 115–125):
```python
match = re.match(r"(SC_[A-Za-z0-9_]+)_(\d+)\.csv$", filename)
if match:
    class_code = match.group(1)
    rep = int(match.group(2)) # extracts 1, 2, 3, 4, 5
```
In `src/train_model.py` (lines 69, 79–90):
```python
groups = df["repetition"].values  # repetitions 1..5
logo = LeaveOneGroupOut()
for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups=groups), 1):
    ...
```

### B. Distribution of Recordings Across Groups
Cross-tabulation across the dataset confirmed:
- **Group 1:** Exactly 13 recordings (1 from each of the 13 classes)
- **Group 2:** Exactly 13 recordings (1 from each of the 13 classes)
- **Group 3:** Exactly 13 recordings (1 from each of the 13 classes)
- **Group 4:** Exactly 13 recordings (1 from each of the 13 classes)
- **Group 5:** Exactly 13 recordings (1 from each of the 13 classes)
- **Total:** Exactly $5 \times 13 = 65$ recordings.

### C. Independence & Leakage Verification
From the testbed documentation in the official repository (`ibarram/ITSC`):
> *"The electrical current signals of the 3 phases were acquired using a transducer-type split-core current transformer SCT013 model connected to a NI-9215 Series I/O module. Five repetitions were performed for each severity level per phase and the healthy state, giving a total of [5x13=65] measurement files."*

1. **Independent Trials:** The 5 repetitions correspond to distinct experimental trials on the testbed.
2. **Crop Characteristics:** The raw recording was 5 seconds (5000 samples). The dataset authors cropped a single 1-second steady-state window (1000 samples) per trial. Because each CSV file represents an independent trial, **there are no multiple overlapping crops taken from the same 5-second file**.
3. **Strict Partitioning:** In Fold $k$, Group $k$ (13 recordings) is withheld as the test set, while the remaining 4 groups (52 recordings) form the training set. No recording from trial $k$ ever enters the training split.
4. **Conclusion on Leakage:** There is zero data leakage across folds.

---

## 4. Item 3 — Real End-to-End Walkthrough Execution (`SC_A3_B0_C0_001.csv`)

Executed live on Windows using `src/data_loader.py`, `src/feature_extraction.py`, and `src/hybrid.py`:

```
Target File: dataset\Cropped_Signals_SF (Dataset)\Cropped_Signals_SF\SC_A3_B0_C0\SC_A3_B0_C0_001.csv
Ground Truth:
  - Class Code: SC_A3_B0_C0
  - Condition: ITSC_FAULT
  - Affected Phase: Phase_A
  - Fault Severity: Level 3 (30% shorted turns)
  - Repetition Group: 1
  - Samples: 1000 samples x 3 channels

Real Computed Feature Values:
  - Ia RMS: 2.7362 A
  - Ib RMS: 2.8499 A
  - Ic RMS: 1.9772 A
  - Average RMS: 2.5211 A
  - Current Imbalance Ratio: 21.5737 %
  - Diff AB RMS: 0.1137 A
  - Diff BC RMS: 0.8727 A
  - Diff CA RMS: 0.7590 A
  - Max THD Estimate: 0.0294

Machine Learning Prediction (Random Forest):
  - Predicted Class: SC_A3_B0_C0 (Correct match to ground truth)
  - Inferred Condition: ITSC_FAULT
  - Inferred Phase: Phase_A
  - Severity: Level 3
  - Model Estimated Probability: 77.0%

SWI-Prolog Expert Evidence:
  - Condition: ITSC_FAULT_SUSPECTED
  - Localized Phase: PHASE_A
  - Severity Band: SEVERITY_3_4_CRITICAL
  - Rules Triggered:
      1. rule_imbalance_anomaly (Imbalance 21.57% > 5.5%)
      2. rule_phase_a_divergence (Ia=2.74, Ib=2.85 >= Ic=1.98 AND DiffCA=0.76 > 0.25 AND DiffBC=0.87 > 0.25)
      3. rule_severity_critical (Imbalance 21.57% > 20.0%)
      4. rule_thd_normal (THD 0.029 <= 0.25)

Hybrid Decision Fusion Outcome:
  - Decision Status: CONCORDANT_FAULT
  - Final Condition: ITSC_FAULT (Phase_A)
  - Is Concordant: True
  - User Explanation: Consensus: ITSC fault detected on Phase_A. Random Forest predicted class 'SC_A3_B0_C0' with 77.0% confidence. Prolog validated winding asymmetry on PHASE_A with imbalance ratio 21.57% (SEVERITY_3_4_CRITICAL). Rules fired: ['rule_imbalance_anomaly', 'rule_phase_a_divergence', 'rule_severity_critical', 'rule_thd_normal'].
```

---

## 5. Item 4 — Verification of Test Suite Counts & Contents

The earlier interim report mentioned 8 tests, while the full audit suite contains **10 tests**. The additional 2 tests were added during Phase 7 to verify Phase Discrepancy handling and headless Streamlit execution.

### Exact Test Inventory (`tests/test_indusdiag.py`):
1. `test_01_dataset_discovery_and_structure`: Verifies dataset discovery and confirms exactly 65 recordings across 13 classes with shape $(1000, 3)$ and finite floats.
2. `test_02_feature_extraction_completeness_and_determinism`: Verifies all 35 features are computed deterministically matching `FEATURE_COLUMNS`.
3. `test_03_prolog_availability_and_basic_query`: Verifies `swipl` availability and healthy predicate evaluation.
4. `test_04_prolog_fault_detection_rule`: Verifies Prolog triggers fault and phase rules on elevated imbalance.
5. `test_05_hybrid_concordant_healthy`: Tests that a real healthy recording yields `CONCORDANT_HEALTHY`.
6. `test_06_hybrid_concordant_fault`: Tests that a real fault recording yields `CONCORDANT_FAULT`.
7. `test_07_hybrid_conflict_handling`: Tests conflict resolution when ML predicts Healthy while Prolog detects elevated imbalance (`DISCORDANT_MISSED_FAULT_RISK`).
8. `test_08_error_handling_malformed_input`: Verifies that invalid array shapes throw an explicit `ValueError`.
9. `test_09_hybrid_phase_discrepancy`: Tests that diverging phase localization between ML and Prolog produces `PHASE_DISCREPANCY`.
10. `test_10_streamlit_app_headless_execution`: Verifies that the Streamlit app loads and renders without exceptions using `streamlit.testing.v1.AppTest`.

### Execution Command & Result:
```powershell
python -m unittest discover -s tests -v
```
**Outcome:**
```
Ran 10 tests in 1.569s
OK
```

---

## 6. Item 5 — Streamlit UI Verification Scope & Distinction

### What Was Tested (Automated Headless Verification via `AppTest`):
1. **App Initialization:** Loaded `src/app.py` via `streamlit.testing.v1.AppTest`. Verified 0 Python exceptions, successful caching of `IndusDiagHybridSystem`, and correct rendering of headers, sidebar, metrics, and tabs.
2. **Dynamic Dataset Selection:** Programmatically selected `SC_HLT_001.csv` from the sidebar dropdown. Verified that waveforms, feature metrics ($I_a, I_b, I_c$, Imbalance), and the final banner updated dynamically to `CONCORDANT_HEALTHY`.
3. **Custom CSV File Upload:** Uploaded an in-memory synthetic 3-phase CSV $(1000, 3)$. Verified successful parsing, feature extraction, and concordant healthy output.
4. **Input Validation & Error Handling:** Uploaded a 2-channel malformed CSV $(100, 2)$. Verified that the sidebar caught the error and rendered: `"CSV must contain exactly 3 columns (Ia, Ib, Ic), got 2."` without crashing.

### What Was NOT Tested (Browser Interaction Limitation):
- **Visual Browser Rendering:** A live graphical web browser (e.g. Chrome/Edge) was not spawned via automated browser drivers (Selenium/Playwright). Visual canvas CSS rendering, window resizing, and browser-specific font layouts were not inspected visually.
- **Manual Web Server Launch:** The user can launch the actual server at any time using:
  ```powershell
  python -m streamlit run src/app.py
  ```

---

## 7. Item 6 — Independent Metric Reproduction & Calculation Conventions

Re-executing `src/train_model.py` and running independent fold analysis from scratch produced:

### Fold-by-Fold Performance (Random Forest):
- **Fold 1** (Test Group 1): Accuracy = $0.9231$ ($12/13$ correct), Macro-F1 = $0.8974$
- **Fold 2** (Test Group 2): Accuracy = $0.8462$ ($11/13$ correct), Macro-F1 = $0.8077$
- **Fold 3** (Test Group 3): Accuracy = $1.0000$ ($13/13$ correct), Macro-F1 = $1.0000$
- **Fold 4** (Test Group 4): Accuracy = $0.9231$ ($12/13$ correct), Macro-F1 = $0.8974$
- **Fold 5** (Test Group 5): Accuracy = $0.7692$ ($10/13$ correct), Macro-F1 = $0.7051$

### Exact Calculation Methods:
1. **Mean Accuracy:**  
   $$\text{Mean Acc} = \frac{0.9231 + 0.8462 + 1.0000 + 0.9231 + 0.7692}{5} = \mathbf{0.8923}\ (89.23\%)$$
2. **Standard Deviation:**  
   - Population standard deviation ($\text{ddof}=0$ as reported by `np.std` in Python): $\mathbf{0.0784}$ ($7.84\%$).
   - Sample standard deviation ($\text{ddof}=1$, $N-1$ degrees of freedom): $\mathbf{0.0877}$ ($8.77\%$).
3. **Macro-F1 Metric Conventions:**  
   - **Mean of Fold Macro-F1 Scores:**  
     $$\frac{0.8974 + 0.8077 + 1.0000 + 0.8974 + 0.7051}{5} = \mathbf{0.8615}$$
     *(This is the value stored in `model_metadata.json` as `mean_macro_f1`).*
   - **Pooled Out-Of-Fold Macro-F1:**  
     Computing Macro-F1 over the concatenated 65 predictions: $\mathbf{0.8897}$.
4. **Baseline Comparisons (Same 5-Fold Group CV):**  
   - **Dummy Baseline (Most Frequent):** Accuracy = $\mathbf{0.0769}\ (7.69\% \pm 0.00\%)$, Macro-F1 = $0.011$.
   - **Logistic Regression (Standardized):** Accuracy = $\mathbf{0.6308}\ (63.08\% \pm 20.29\%)$, Macro-F1 = $0.5615$.

---

## 8. Summary of Outstanding Claims to Avoid in College Defense

1. **Avoid Claiming Universal IEEE 5.5% Rule:** Clarify that 5.5% is an **empirical threshold** derived from the ITSC dataset under balanced supply, though informed by NEMA/IEEE unbalance concepts.
2. **Avoid Claiming That Hybrid Improves Accuracy:** State clearly that Random Forest provides high classification granularity (89.23%), while Prolog provides **physical plausibility checks and explainable rule traces**.
3. **Acknowledge Small Dataset Variance:** With only 5 trials per class, misclassifying 1 sample changes a fold's accuracy by $7.69\%$, explaining the fold spread between $76.92\%$ and $100.00\%$.
