# IndusDiag-X: Complete Project Learning Guide & Technical Defense Manual

**Author / Maintainer:** Senior Machine-Learning & Knowledge-Based Systems Engineer  
**Target Audience:** 3rd Year B.Tech Computer Science Student (IndusDiag-X Mini-Project Defense)  
**System Specifications:** Windows x64 | Python 3.14 | SWI-Prolog 10.0.2 | Streamlit 1.65.0 | scikit-learn 1.9.1  

---

## Table of Contents
1. [Executive Summary & Problem Statement](#1-executive-summary--problem-statement)
2. [End-to-End System Architecture](#2-end-to-end-system-architecture)
3. [Source Code Anatomy & Call Sequences](#3-source-code-anatomy--call-sequences)
4. [Dataset Physics, Math & Feature Extraction](#4-dataset-physics-math--feature-extraction)
5. [Machine Learning Pipeline & Leakage-Free Cross-Validation](#5-machine-learning-pipeline--leakage-free-cross-validation)
6. [The SWI-Prolog Expert Knowledge Base (`diagnose/13`)](#6-the-swi-prolog-expert-knowledge-base-diagnose13)
7. [Hybrid Fusion Layer & Conflict Resolution](#7-hybrid-fusion-layer--conflict-resolution)
8. [Comprehensive Streamlit UI User Manual](#8-comprehensive-streamlit-ui-user-manual)
9. [Automated Verification Suite & Test Rationale](#9-automated-verification-suite--test-rationale)
10. [University Presentation Scripts & 22 Faculty Viva Q&As](#10-university-presentation-scripts--22-faculty-viva-qas)
11. [One-Page Technical Reference Sheet](#11-one-page-technical-reference-sheet)

---

## 1. Executive Summary & Problem Statement

### 1.1 What Problem Are We Solving?
Three-phase squirrel-cage induction motors are fundamental electrical machines used throughout industry. In literature, stator winding insulation failure is recognized as one of the leading electrical failure modes (often cited alongside bearing and mechanical defects).

A **Stator Inter-Turn Short-Circuit (ITSC)** begins when thermal aging, voltage surges, or vibration break down the insulation between adjacent copper turns of a single phase winding coil:
- The shorted turns form a closed electrical loop.
- Time-varying magnetic flux induces circulating currents within this loop.
- In machine failure physics, these circulating currents generate severe localized resistive heating. If unmitigated, the fault degrades adjacent insulation, propagating into phase-to-phase or phase-to-ground faults.
- **Important Physical Scope:** Our dataset does not contain temperature sensors; all diagnostic inferences are based purely on three-phase stator current waveforms.

### 1.2 Why Does a Stator Fault Change Phase Current Measurements?
Under normal conditions, a symmetric 3-phase stator winding exhibits balanced internal impedances ($Z_A \approx Z_B \approx Z_C$). Balanced supply voltages therefore yield balanced, symmetric phase currents separated by $120^\circ$.

When an ITSC occurs in Phase $A$:
1. The effective number of active turns $N_A$ is reduced.
2. The phase impedance and self-inductance decrease.
3. Mutual inductances between phases become asymmetrical.
4. **Current Imbalance:** Line currents diverge from symmetry. The affected phase and magnetically coupled phases experience altered RMS current magnitudes.
5. **Harmonics:** Asymmetry distorts the stator magnetomotive force (MMF), introducing harmonic and non-fundamental spectral components.

### 1.3 What Are the System Inputs and Final Outputs?
- **System Input:** A 3-column CSV recording $[I_a, I_b, I_c]$ containing 1000 instantaneous current samples acquired at $1\text{ kHz}$ from split-core current transducers (1 second of steady-state motor operation at 60 Hz).
- **System Output:** 
  1. A fine-grained **Machine Learning Classification** predicting one of 13 experimental classes (phase and severity level $1\dots4$).
  2. A physical **SWI-Prolog Expert Evaluation** (`Condition`, localized `Phase`, and `RulesFired`).
  3. An advisory **Hybrid Diagnostic Status Banner** (`CONCORDANT_HEALTHY`, `CONCORDANT_FAULT`, `PHASE_DISCREPANCY`, or `DISCORDANT_FALSE_ALARM_RISK`) accompanied by natural-language physical explanations.
- **Advisory Role vs Actuation:** The software is purely an **advisory decision-support tool**. It does not trip physical circuit breakers or actuate switchgear; it assists maintenance operators by surfacing evidence and flagging potential false alarms.

### 1.4 Why a Hybrid of ML and Knowledge-Based Prolog?
- **The Black-Box Dilemma:** A standalone Random Forest can predict a specific fault class with high empirical accuracy, but it cannot explain its electrical reasoning to an engineer. In addition, statistical classifiers can produce confident false predictions when presented with sensor anomalies or borderline data.
- **The Pure Rule-Based Dilemma:** A classical rule-based system using simple scalar thresholds struggles to differentiate fine-grained severity classes (e.g., distinguishing 10% from 20% shorted turns) because multi-dimensional signal interactions are non-linear.
- **The IndusDiag-X Solution:** Random Forest provides fine-grained pattern recognition, while SWI-Prolog acts as an independent physical sanity check grounded in electrical current balance. When both agree, confidence is high; when they diverge, the system explicitly reports the discrepancy.

---

## 2. End-to-End System Architecture

```mermaid
flowchart TD
    subgraph Data Layer
        A["Raw Stator Current Recording<br>CSV: 1000 rows x 3 columns [Ia, Ib, Ic]"] --> B["data_loader.py<br>load_single_recording()"]
        B --> C["Validation & Ground Truth Parsing<br>Shape check (1000, 3), Non-NaN check"]
    end

    subgraph Feature Extraction Layer
        C --> D["feature_extraction.py<br>extract_features_from_signals()"]
        D --> E["35-Dimensional Feature Dictionary<br>Time-domain stats, Imbalance, RMS diffs, THD"]
    end

    subgraph Dual Pathway Diagnostic Layer
        E -->|Flattened Vector in FEATURE_COLUMNS order| F["train_model.py / Model Weights<br>RandomForestClassifier.predict()"]
        E -->|9 Physical Scalar Arguments| G["prolog_interface.py<br>query_prolog_diagnostic() via subprocess"]
        G --> H["diagnosis.pl (SWI-Prolog)<br>diagnose/13 Predicate Execution"]
    end

    subgraph Decision Fusion Layer
        F -->|Class Code, Phase, Severity, Confidence| I["hybrid.py<br>IndusDiagHybridSystem._fuse_decisions()"]
        H -->|Condition, Phase, Severity Band, Rules Fired| I
        I --> J["Decision Status & Narrative Explanation<br>CONCORDANT vs DISCORDANT vs DISCREPANCY"]
    end

    subgraph Presentation Layer
        J --> K["app.py (Streamlit Web Dashboard)<br>Waveform Plots, Component Metrics, Rule Badges"]
    end
```

### End-to-End Operational Flow
1. A recording file (e.g. `SC_A3_B0_C0_001.csv`) is chosen in the UI or loaded from disk.
2. `data_loader.py` validates that the file has 3 numeric columns and 1000 rows, returning a NumPy float64 array of instantaneous currents.
3. `feature_extraction.py` processes $[I_a, I_b, I_c]$ to compute 35 features: phase RMS values, standard deviations, peaks, crest factors, skewness, kurtosis, percentage current imbalance, normalized phase ratios, pairwise RMS differences, and FFT-based THD estimates.
4. **Parallel Branch 1 (Machine Learning):** The 35 features are assembled into a $(1, 35)$ array and fed to the serialized Random Forest classifier, predicting `SC_A3_B0_C0` with an estimated tree voting probability of $77.0\%$.
5. **Parallel Branch 2 (Knowledge Base):** Nine physical scalars (`ImbalanceRatio`, $I_a$, $I_b$, $I_c$, $I_{avg}$, $\Delta_{ab}$, $\Delta_{bc}$, $\Delta_{ca}$, $\text{THD}$) are sent to SWI-Prolog via `swipl`. Prolog fires physical rules checking whether current imbalance exceeds $5.5\%$ and which phase current diverges.
6. **Decision Fusion (`hybrid.py`):** The hybrid layer compares the ML condition and localized phase with Prolog. Because both detected an ITSC fault and both localized Phase A, it generates a `CONCORDANT_FAULT` decision status.
7. **Streamlit UI:** The web dashboard renders agreement banners, displays the 60 Hz current waveform, lists the exact Prolog rule atoms, and visualizes the model candidate probability distribution.

---

## 3. Source Code Anatomy & Call Sequences

### 3.1 File Responsibility Matrix

| File Path | Core Purpose | Key Functions / Classes | Inputs & Outputs | Interacting Modules | What Fails if Removed? |
|---|---|---|---|---|---|
| `src/data_loader.py` | Discovers files, validates shapes/numbers, parses metadata. | `load_single_recording()`<br>`load_entire_dataset()`<br>`find_dataset_root()` | Input: Filepath string.<br>Output: `(signals: np.ndarray, meta: dict)`. | Called by `train_model.py`, `hybrid.py`, `app.py`, `tests`. | Dataset loading fails; no raw recordings can enter the system. |
| `src/feature_extraction.py` | Computes statistical, physical imbalance, and spectral features. | `extract_features_from_signals()`<br>`extract_feature_vector()`<br>`_compute_phase_stats()`<br>`_compute_spectral_thd()` | Input: `signals: np.ndarray (N, 3)`.<br>Output: `dict` of 35 features or `np.ndarray (35,)`. | Called by `train_model.py`, `hybrid.py`, `tests`. | Entire feature pipeline breaks; ML and Prolog receive no inputs. |
| `src/train_model.py` | Trains RF, runs GroupKFold CV, exports metadata and plots. | `evaluate_models()`<br>`build_feature_dataset()` | Input: Extracted feature DataFrame.<br>Output: Saves `.joblib`, `.json`, `.png`. | Offline pipeline; outputs consumed by `hybrid.py` and `app.py`. | No trained ML weights or offline performance benchmarks exist. |
| `src/diagnosis.pl` | SWI-Prolog first-principles electrical diagnostic rules. | Predicate: `diagnose/13`<br>`evaluate_condition/7`<br>`evaluate_phase/9`<br>`evaluate_severity/4` | Input: 9 electrical floats.<br>Output: 4 Prolog atoms/lists. | Invoked by `prolog_interface.py` via `swipl`. | Expert reasoning fails; system reduces to a black-box ML model. |
| `src/prolog_interface.py` | Subprocess bridge between Python and SWI-Prolog executable. | `query_prolog_diagnostic()`<br>`check_swipl_installed()` | Input: 9 Python floats.<br>Output: Structured `dict` with parsed rules. | Called by `hybrid.py`, `tests`. | Python cannot execute Prolog; physical verification unavailable. |
| `src/hybrid.py` | Core hybrid integration, decision fusion, and explanation logic. | `IndusDiagHybridSystem`<br>`diagnose_recording()`<br>`_fuse_decisions()` | Input: Signal array and metadata.<br>Output: Nested diagnostic dictionary. | Called by `app.py` and `tests`. | Cannot fuse predictions with rules; no concordant/conflict verdicts. |
| `src/app.py` | Streamlit interactive web user interface. | Streamlit procedural script with `@st.cache_resource`. | Input: User file selection/upload.<br>Output: Interactive browser dashboard. | Entry point for users; calls `data_loader`, `hybrid`, `prolog`. | Interactive dashboard unavailable; system only runs via CLI. |
| `tests/test_indusdiag.py` | Automated unit, integration, and UI verification suite. | `TestIndusDiagX` (10 test methods). | Input: Real dataset and synthetic signals.<br>Output: Pass/Fail assertion reports. | Independent verification script. | Cannot automatically verify pipeline regression or environment sanity. |

### 3.2 Exact Runtime Call Sequence in Streamlit (`src/app.py`)

When a user selects a recording in the sidebar:
1. `app.py` line 77: Calls `data_loader.load_single_recording(selected_path)` $\implies$ returns `signals` $(1000, 3)$ and `metadata`.
2. `app.py` line 113: Calls `system.diagnose_recording(signals, metadata)` on the cached `IndusDiagHybridSystem` instance.
3. Inside `hybrid.py` line 52: Calls `feature_extraction.extract_features_from_signals(signals)` $\implies$ returns dictionary of 35 features.
4. Inside `hybrid.py` line 56: Assembles `feat_vector = np.array([[features[c] for c in FEATURE_COLUMNS]])`.
5. Inside `hybrid.py` line 57: Calls `self.rf_model.predict(feat_vector)` and `self.rf_model.predict_proba(feat_vector)`.
6. Inside `hybrid.py` line 67: Calls `prolog_interface.query_prolog_diagnostic(...)` passing the 9 computed scalar values.
7. Inside `prolog_interface.py` line 84: Spawns `swipl -q -s src/diagnosis.pl -g "diagnose(...), format(...), halt."`.
8. Inside `prolog_interface.py` line 140: RegEx parses stdout `RESULT:Cond=...;Phase=...;Sev=...;Rules=[...]`.
9. Inside `hybrid.py` line 80: Calls `self._fuse_decisions(...)` comparing ML outputs and Prolog evidence.
10. `app.py` lines 121–223: Unpacks the dictionary and dynamically renders the agreement banner, metrics, Matplotlib waveforms, and probability charts.

---

## 4. Dataset Physics, Math & Feature Extraction

### 4.1 Key Definitions (Terminology Grounding)
- **Raw Recording:** An individual CSV file containing logged sensor measurements over a continuous observation interval.
- **Signal Channel:** One physical measurement stream (Phase $A$, $B$, or $C$ line current).
- **Sample:** A single discrete-time measurement value $x[n]$ at sample instant $t_n = n / f_s$.
- **Feature Vector:** A 1D numerical array of engineered scalar descriptors extracted from a multi-sample recording window.
- **Class Label:** The ground-truth operational category assigned by the experimental testbed (e.g. `SC_A3_B0_C0`).
- **Model Prediction:** The category estimated by a machine learning classifier when evaluated on a feature vector.

### 4.2 The ITSC Dataset Layout
The dataset originates from the University of Guanajuato, Mexico (`ibarram/ITSC`, published in *Measurement*, 2023):
- **Motor:** Baldor CM3542 0.75 hp, 208–230/460 V, 60 Hz, 4-pole, squirrel-cage induction motor (59 turns per pole, double-star connection, nominal 3 A current at 230 VAC).
- **Operating State:** Steady-state operation without mechanical load (unloaded testbed).
- **Acquisition Hardware:** Split-core current transformers (SCT013) sampled simultaneously at $f_s = 1000\text{ Hz}$ through an NI-9215 module.
- **Cropped Signals:** 1-second cropped windows ($N = 1000$ samples per channel) capturing exactly 60 electrical cycles at 60 Hz ($1000\text{ samples} / 60\text{ cycles} \approx 16.67\text{ samples/cycle}$).
- **Folder and File Taxonomy:**
  - `SC_HLT`: Healthy motor (5 trial repetitions: `SC_HLT_001.csv` to `SC_HLT_005.csv`).
  - `SC_A[X]_B[Y]_C[Z]`: Inter-turn short circuit where $[X, Y, Z] \in \{0, 1, 2, 3, 4\}$ denotes severity per phase:
    - `0`: Healthy winding (0 turns shorted).
    - `1`: Level 1 fault (10% turns shorted).
    - `2`: Level 2 fault (20% turns shorted).
    - `3`: Level 3 fault (30% turns shorted).
    - `4`: Level 4 fault (40% turns shorted).
  - Total Files: 1 healthy class + 12 single-phase fault classes (4 levels $\times$ 3 phases) = **13 classes $\times$ 5 repetitions = 65 files**.

### 4.3 Exact Feature Implementation & Mathematical Formulas

In `src/feature_extraction.py`, features are computed from the discrete instantaneous sequence $x[n]$ for $n = 0, \dots, N-1$ with $N = 1000$:

#### A. RMS Current
$$I_{rms} = \sqrt{\frac{1}{N} \sum_{n=0}^{N-1} (x[n])^2}$$
*Code:* `np.sqrt(np.mean(phase_signal ** 2))` (line 51).  
*Physical Meaning:* Effective heating current in Amperes. Shorted turns decrease winding impedance, causing RMS current in that phase to rise.

#### B. Mean and Standard Deviation
$$\mu = \frac{1}{N} \sum_{n=0}^{N-1} x[n], \quad \sigma = \sqrt{\frac{1}{N-1} \sum_{n=0}^{N-1} (x[n] - \mu)^2}$$
*Code:* `np.mean(phase_signal)` and `np.std(phase_signal, ddof=1)` (lines 49–50).

#### C. Peak, Peak-to-Peak, and Crest Factor
$$I_{peak} = \max_n |x[n]|, \quad I_{p2p} = \max_n(x[n]) - \min_n(x[n]), \quad C_f = \frac{I_{peak}}{I_{rms}}$$
*Code:* Lines 52–54.

#### D. Three-Phase Average RMS Current
$$I_{avg} = \frac{I_{a,rms} + I_{b,rms} + I_{c,rms}}{3}$$
*Code:* `np.mean([ia_rms, ib_rms, ic_rms])` (line 135).

#### E. Percentage Current Imbalance
$$\text{Imbalance} = \left( \frac{\max\big(|I_{a,rms} - I_{avg}|,\, |I_{b,rms} - I_{avg}|,\, |I_{c,rms} - I_{avg}|\big)}{I_{avg}} \right) \times 100\%$$
*Code:* `(max_dev / i_avg) * 100.0` (line 141).  
*Standards Attribution Note:* This is the standard maximum-deviation percentage unbalance formula commonly used in power engineering and motor testing (analogous to the voltage unbalance formula in NEMA MG-1 and IEEE Std 141). **However, neither IEEE Std 112 nor NEMA MG-1 codifies 5.5% as an official statutory current threshold.** That 5.5% cutoff is an **empirical, data-derived boundary** chosen from observations on this specific testbed.

#### F. Pairwise RMS Differences
$$\Delta_{ab} = |I_{a,rms} - I_{b,rms}|, \quad \Delta_{bc} = |I_{b,rms} - I_{c,rms}|, \quad \Delta_{ca} = |I_{c,rms} - I_{a,rms}|$$
*Code:* Lines 151–153.

#### G. Total Harmonic Distortion (THD) Estimate
In `_compute_spectral_thd()` (lines 70–101):
1. DC offset is subtracted: $x_{ac}[n] = x[n] - \mu$.
2. Real-valued FFT is computed: $X[k] = \text{RFFT}(x_{ac}[n])$ for $k = 0, \dots, 500$.
3. With $N = 1000$ and $f_s = 1000\text{ Hz}$, frequency resolution is $\Delta f = \frac{f_s}{N} = 1\text{ Hz}$.
4. The $60\text{ Hz}$ power line fundamental frequency falls exactly at bin index $k_0 = 60$.
5. The peak bin is identified: $k_{fund} = \arg\max_{k \ge 1} |X[k]|$, with amplitude $A_{fund} = |X[k_{fund}]|$.
6. To account for window spectral leakage, a window of $\pm 2$ bins ($58\dots62\text{ Hz}$) around $k_{fund}$ is masked.
7. The remaining non-DC bins are summed to estimate harmonic energy:
$$\text{THD}_{est} = \frac{\sqrt{\sum_{k \notin [k_{fund}-2,\, k_{fund}+2],\, k \ge 1} |X[k]|^2}}{|X[k_{fund}]|}$$
*Limitations of this Estimate:* Because this calculation sums all spectral bins outside the fundamental window (including high-frequency noise and non-integer spectral components) rather than isolating discrete integer harmonics ($120\text{ Hz}, 180\text{ Hz}, \dots$), it represents a **broadband non-fundamental energy ratio** rather than an IEC-standard discrete harmonic summation.

---

## 5. Machine Learning Pipeline & Leakage-Free Cross-Validation

### 5.1 Training Pipeline Configuration
In `src/train_model.py`:
- **Model:** `RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)`
- **Input Matrix $X$:** $(65\text{ samples}, 35\text{ features})$.
- **Target Vector $y$:** Label-encoded class identifiers across all 13 categories ($0\dots12$).
- **Ensemble Decision Logic:** 100 bootstrap-aggregated decision trees evaluate feature subsets using Gini impurity. Final predictions represent majority votes; probabilities represent voting fractions across the 100 trees.

### 5.2 Group-Aware Cross-Validation (Preventing Data Leakage)
In standard K-fold cross-validation, samples are shuffled randomly. However, when multiple trials come from the same physical machine setup, random shuffling causes **data leakage** because crops from the same experimental run appear in both training and test sets, artificially inflating test scores.

To prevent this, `src/train_model.py` uses `LeaveOneGroupOut` grouped strictly by trial repetition ($1\dots5$):

```
Fold 1: Train on Groups [2, 3, 4, 5] (52 recordings)  --> Test on Group 1 (13 recordings)
Fold 2: Train on Groups [1, 3, 4, 5] (52 recordings)  --> Test on Group 2 (13 recordings)
Fold 3: Train on Groups [1, 2, 4, 5] (52 recordings)  --> Test on Group 3 (13 recordings)
Fold 4: Train on Groups [1, 2, 3, 5] (52 recordings)  --> Test on Group 4 (13 recordings)
Fold 5: Train on Groups [1, 2, 3, 4] (52 recordings)  --> Test on Group 5 (13 recordings)
```

Each test fold contains exactly one recording from each of the 13 classes. No recording from trial $k$ ever leaks into the training partition for Fold $k$.

### 5.3 Actual Evaluation Results & Baseline Comparison

```
+----------------------------------------+-------------------+----------------------+
| Model Architecture                     | 5-Fold Group Acc  | Macro-F1 (Fold-Mean) |
+----------------------------------------+-------------------+----------------------+
| Dummy Baseline (Most Frequent Class)   |  7.69% (+/- 0.0%) | 0.011                |
| Logistic Regression (Standardized)     | 63.08% (+/- 20.3%)| 0.561                |
| Random Forest (IndusDiag-X)            | 89.23% (+/- 7.84%)| 0.861                |
+----------------------------------------+-------------------+----------------------+
```

- **Fold Accuracies for Random Forest:**  
  Fold 1: $92.31\%$ (12/13), Fold 2: $84.62\%$ (11/13), Fold 3: $100.0\%$ (13/13), Fold 4: $92.31\%$ (12/13), Fold 5: $76.92\%$ (10/13).
- **Macro-F1 Distinction:**
  - Fold-mean Macro-F1 = $\mathbf{0.8615}$ (the arithmetic average of the Macro-F1 scores computed on each of the 5 folds).
  - Pooled Out-Of-Fold Macro-F1 = $\mathbf{0.8897}$ (computing Macro-F1 across all 65 predictions concatenated together).

---

## 6. The SWI-Prolog Expert Knowledge Base (`diagnose/13`)

### 6.1 Predicate Signature & Argument Ordering
The knowledge base in `src/diagnosis.pl` exposes the top-level predicate:
```prolog
diagnose(Imbalance, Ia, Ib, Ic, Iavg, DiffAB, DiffBC, DiffCA, THD,
         Condition, Phase, Severity, Rules).
```
- **Inputs (1 to 9):** Numerical floating-point features computed by Python.
- **Outputs (10 to 13):** Unified diagnostic atoms and the list of fired rule IDs.

### 6.2 The Rule Base Audit Table

| Rule Atom | Internal Logic & Threshold | Diagnostic Conclusion | Electrical Justification & Limitations |
|---|---|---|---|
| `rule_balanced_healthy` | $\text{Imbalance} \le 5.5\%$ | `Condition = 'HEALTHY'` | **Empirical threshold.** Healthy motors on balanced supply exhibit $< 5\%$ unbalance. *Limitation:* Very subtle high-resistance shorted turns may remain under 5.5%. |
| `rule_imbalance_anomaly` | $\text{Imbalance} > 5.5\%$ | `Condition = 'ITSC_FAULT_SUSPECTED'` | Asymmetric winding impedance creates line imbalance. *Limitation:* Does not distinguish supply voltage unbalance from true winding faults. |
| `rule_phase_a_divergence` | $I_a, I_b \ge I_c \land \Delta_{ca} > 0.25 \land \Delta_{bc} > 0.25$ | `Phase = 'PHASE_A'` | On this double-star unloaded testbed, Phase A ITSC elevates $I_a$ and $I_b$ while $I_c$ remains lower. *Limitation:* Testbed-specific coupling; not a universal generalized machine law. |
| `rule_phase_b_divergence` | $I_b, I_c \ge I_a \land \Delta_{ab} > 0.25 \land \Delta_{ca} > 0.25$ | `Phase = 'PHASE_B'` | On this testbed, Phase B ITSC elevates $I_b$ and $I_c$ while $I_a$ remains lower. *Limitation:* Testbed-specific coupling. |
| `rule_phase_c_divergence` | $I_a, I_c \ge I_b \land \Delta_{ab} > 0.25 \land \Delta_{bc} > 0.25$ | `Phase = 'PHASE_C'` | On this testbed, Phase C ITSC elevates $I_a$ and $I_c$ while $I_b$ remains lower. *Limitation:* Testbed-specific coupling. |
| `rule_phase_unresolved` | Imbalance $> 5.5\%$ but no phase pattern reaches $> 0.25\text{ A}$ | `Phase = 'UNRESOLVED_PHASE'` | **Fail-safe.** Prevents erroneous phase assignment when inter-phase divergence is weak (e.g. Level 1 faults). |
| `rule_phase_balanced` | Condition is `'HEALTHY'` | `Phase = 'NONE'` | Normal balanced operation. |
| `rule_severity_zero` | Condition is `'HEALTHY'` | `Severity = 'SEVERITY_0_NORMAL'` | Baseline operating state. |
| `rule_severity_moderate` | $5.5\% < \text{Imbalance} \le 12.0\%$ | `Severity = 'SEVERITY_1_MODERATE'` | Data-derived empirical band corresponding to 10% shorted turns. |
| `rule_severity_substantial`| $12.0\% < \text{Imbalance} \le 20.0\%$ | `Severity = 'SEVERITY_2_SUBSTANTIAL'` | Data-derived empirical band corresponding to 20% shorted turns. |
| `rule_severity_critical` | $\text{Imbalance} > 20.0\%$ | `Severity = 'SEVERITY_3_4_CRITICAL'` | Data-derived empirical band corresponding to 30%–40% shorted turns. |
| `rule_thd_normal` | $\text{THD} \le 0.25$ | Fired atom | Harmonic distortion within expected non-linear transducer limits. |

### 6.3 Deep Dive on Phase Localization Logic
Why does the Phase A rule require $I_a \ge I_c$ and $I_b \ge I_c$?
- In the Baldor CM3542 motor with a double-star stator connection, an inter-turn short on Phase A reduces Phase A impedance, drawing higher line current.
- Due to mutual inductive coupling and neutral-point shift under unloaded delta/star supply, the line currents redistributing through Phase B also rise, while Phase C carries a reduced return share.
- Average measured values across all 20 Phase A fault recordings:
  $$\text{Phase A Faults: } I_a = 2.71\text{ A},\; I_b = 2.90\text{ A},\; I_c = 1.92\text{ A}$$
- Therefore, $I_a$ and $I_b$ are both distinctly greater than $I_c$, causing $\Delta_{ca} = |I_c - I_a| = 0.78\text{ A}$ and $\Delta_{bc} = |I_b - I_c| = 0.98\text{ A}$ to exceed $0.25\text{ A}$.
- **Defense Note:** You must clarify to faculty that **this divergence pattern reflects the empirical magnetic circuit and winding connection of this specific motor testbed**. It should not be presented as a universal electrical law for all induction motors under all connection topologies.

---

## 7. Hybrid Fusion Layer & Conflict Resolution

### 7.1 How `_fuse_decisions()` Evaluates Concordance
In `src/hybrid.py` (lines 172–185):
```python
if ml_condition == "ITSC_FAULT" and prolog_cond == "ITSC_FAULT_SUSPECTED" and ml_phase == prolog_mapped_phase:
    return {
        "decision_status": "CONCORDANT_FAULT",
        "final_condition": f"ITSC_FAULT ({ml_phase})",
        "is_concordant": True,
        ...
    }
```

#### What Fields Are Actually Compared?
1. **Condition:** `ml_condition == "ITSC_FAULT"` vs `prolog_cond == "ITSC_FAULT_SUSPECTED"`.
2. **Phase:** `ml_phase == prolog_mapped_phase` (e.g. `Phase_A` matches `PHASE_A`).

#### What Fields Can Disagree Without Changing Status?
- **Severity Level:** The Random Forest predicts fine-grained severity classes (`SC_A1_B0_C0` = Level 1, `SC_A2_B0_C0` = Level 2, etc.). Prolog outputs broad empirical severity bands (`SEVERITY_1_MODERATE`, `SEVERITY_2_SUBSTANTIAL`, `SEVERITY_3_4_CRITICAL`).
- **Important Design Rationale:** The code **deliberately does not require severity matching for concordance**. Because the expert system's severity thresholds are provisional empirical bands, requiring exact severity agreement would trigger false discrepancies on early incipient faults. The narrative explanation displays both severity estimates side by side for the operator to inspect.

### 7.2 Decision Status Matrix

| Condition | Random Forest Output | Prolog Expert Evidence | Decision Status Code | Narrative User Explanation |
|---|---|---|---|---|
| **Consensus Healthy** | `HEALTHY` (`SC_HLT`) | `HEALTHY` (Imbalance $\le 5.5\%$) | `CONCORDANT_HEALTHY` | Consensus: Motor operates under normal balanced conditions. ML and Prolog agree. Imbalance $\le 5.5\%$. |
| **Consensus Fault** | `ITSC_FAULT` on Phase $P$ | `ITSC_FAULT_SUSPECTED` on Phase $P$ | `CONCORDANT_FAULT` | Consensus: ITSC fault detected on Phase $P$. High confidence; physical rules validate ML prediction. |
| **Phase Discrepancy** | `ITSC_FAULT` on Phase $P_{ML}$ | `ITSC_FAULT_SUSPECTED` on Phase $P_{PL} \neq P_{ML}$ | `PHASE_DISCREPANCY` | Both detect fault, but diverge on phase localization. Winding inspection required on both phases. |
| **Potential False Alarm**| `ITSC_FAULT` predicted | `HEALTHY` (Imbalance $\le 5.5\%$) | `DISCORDANT_FALSE_ALARM_RISK` | Conflict: ML flagged a fault, but physical currents remain within balanced limits. Potential false alarm. |
| **Potential False Negative**| `HEALTHY` predicted | `ITSC_FAULT_SUSPECTED` ($> 5.5\%$) | `DISCORDANT_MISSED_FAULT_RISK` | Conflict: ML predicted healthy, but physical current imbalance exceeds $5.5\%$. Immediate inspection needed. |

---

## 8. Comprehensive Streamlit UI User Manual

### 8.1 Visual Screen Layout & Component Inventory

When you launch `python -m streamlit run src/app.py`, the interface renders in two columns (Sidebar and Main Dashboard):

```
+---------------------------------------+--------------------------------------------------------------+
| SIDEBAR CONTROLS                      | MAIN DIAGNOSTIC DASHBOARD                                    |
|                                       |                                                              |
| [1] Data Source Selector              | [4] Title & Subheader                                        |
|     (o) Select from ITSC Dataset      |     IndusDiag-X: Explainable Hybrid AI Fault Diagnosis       |
|     ( ) Upload Custom CSV File        |                                                              |
|                                       | [5] Section 1: Hybrid Diagnostic Outcome (Colored Banner)    |
| [2] Choose Recording Dropdown         |     [ Green / Orange / Red Status Card with Explanation ]    |
|     [ SC_A3_B0_C0_001.csv       v]    |                                                              |
|                                       | [6] Section 2: Dual Pathway Evidence (Side-by-Side Columns)  |
| [3] Ground Truth Metadata Card        |     +---------------------------+--------------------------+ |
|     - Ground Truth: SC_A3_B0_C0       |     | Machine Learning (RF)     | SWI-Prolog Expert System | |
|     - Condition: ITSC_FAULT           |     | - Predicted Class Metric  | - Condition Metric       | |
|     - Phase: Phase_A                  |     | - Condition & Phase Text  | - Phase & Severity Text  | |
|     - Severity: Level 3               |     | - Probability Bar Chart   | - Fired Rule Atom Badges | |
|                                       |     +---------------------------+--------------------------+ |
|                                       |                                                              |
|                                       | [7] Section 3: Tabs (Waveforms | Features | Offline CV)       |
|                                       |     - Tab 1: Current Waveforms (First 200 Samples Plot)      |
|                                       |     - Tab 2: Physical Features (6 Metric Boxes)              |
|                                       |     - Tab 3: Model Evaluation Benchmarks (CV Heatmap & Stats)|
+---------------------------------------+--------------------------------------------------------------+
```

### 8.2 Component Interpretation Guide

1. **Sidebar Data Source Radio:** Allows toggling between the verified 65-file ITSC benchmark and custom uploaded CSVs.
2. **Sidebar Dropdown:** Selects any of the 65 dataset files. **Notice the naming format:** `SC_{FAULT}_{REPETITION}.csv`.
3. **Sidebar Ground Truth Card:** Displays the physical condition recorded in the laboratory notebook. This card is purely for user reference during demonstrations and is **never passed as an input to the ML or Prolog engines**.
4. **Hybrid Banner (Top of Dashboard):**
   - **Green Banner (`CONCORDANT_FAULT` or `CONCORDANT_HEALTHY`):** ML and Prolog reached the exact same conclusion.
   - **Orange Warning Banner (`PHASE_DISCREPANCY`):** Both detect an anomaly, but diverge on which phase is shorted.
   - **Yellow Warning Banner (`DISCORDANT_FALSE_ALARM_RISK`):** ML flags a fault that physical rules reject.
5. **Machine Learning Panel (Left Column):**
   - Displays predicted class (e.g. `SC_A3_B0_C0`) and tree voting confidence (e.g. `77.0%`).
   - Displays a bar chart showing the top 4 candidate probabilities.
6. **SWI-Prolog Panel (Right Column):**
   - Displays expert system state (`ITSC_FAULT_SUSPECTED`), current imbalance percentage, localized phase, and severity band.
   - Renders code badges showing the exact Prolog rule atoms that fired (e.g. `✔ rule_imbalance_anomaly`).
7. **Waveform Plot (Tab 1 — "Current Waveforms"):**
   - **X-Axis:** Sample Index ($0\dots200$, representing approximately the first 12 cycles of 60 Hz current).
   - **Y-Axis:** Current amplitude in Amperes ($-4.5\text{ A}$ to $+4.5\text{ A}$).
   - **Traces:** Blue ($I_a$), Orange ($I_b$), Green ($I_c$).
8. **Physical Features (Tab 2 — "Physical Features"):** Renders six metric boxes: $I_a$ RMS, $I_b$ RMS, $I_c$ RMS, Average RMS, Current Imbalance Ratio, and Max THD Ratio.
9. **Offline Evaluation Benchmarks (Tab 3 — "Model Evaluation Benchmarks"):** Displays cross-validation metrics (89.2% accuracy, 0.861 F1) and the full 13-class confusion matrix plot.

---

## 9. Automated Verification Suite & Test Rationale

The test suite in `tests/test_indusdiag.py` contains **10 automated tests** executing in $1.57\text{ seconds}$:

```powershell
python -m unittest discover -s tests -v
```

### Test Mapping Table

| Test Name | Type | Code Assertions | What It Proves | What It Does NOT Prove |
|---|---|---|---|---|
| `test_01_dataset_discovery_and_structure` | Unit | Discovers 65 files; shape $== (1000, 3)$; finite floats. | Raw files exist, have 3 channels, and contain no NaNs. | Does not prove recordings are free of electrical noise. |
| `test_02_feature_extraction_completeness` | Unit | Computes 35 features; matches `FEATURE_COLUMNS` order. | Guarantees feature vector dimensionality and determinism. | Does not prove features are optimal for non-ITSC faults. |
| `test_03_prolog_availability_and_basic_query` | Integration | Checks `swipl` on PATH; tests healthy balanced query. | Verifies SWI-Prolog executable and subprocess communication. | Does not prove all edge-case rules are sound. |
| `test_04_prolog_fault_detection_rule` | Integration | Tests unbalanced features; asserts `ITSC_FAULT_SUSPECTED`. | Verifies rule logic on elevated current imbalance. | Does not guarantee physical validity on loaded motors. |
| `test_05_hybrid_concordant_healthy` | Integration | Runs real `SC_HLT_001.csv` through full hybrid pipeline. | Verifies real healthy recording produces `CONCORDANT_HEALTHY`. | Does not prove all 5 healthy files behave identically. |
| `test_06_hybrid_concordant_fault` | Integration | Runs real `SC_A3_B0_C0_001.csv` through hybrid pipeline. | Verifies real fault recording produces `CONCORDANT_FAULT`. | Does not prove early Level 1 faults achieve consensus. |
| `test_07_hybrid_conflict_handling` | Unit | Mocks ML-Healthy vs Prolog-Fault; checks decision code. | Confirms `DISCORDANT_MISSED_FAULT_RISK` is triggered. | Does not evaluate ML retraining behavior under conflict. |
| `test_08_error_handling_malformed_input` | Unit | Passes $(500, 2)$ array; expects explicit `ValueError`. | Verifies pipeline rejects missing channels without crashing. | Does not test non-numeric corrupted strings. |
| `test_09_hybrid_phase_discrepancy` | Unit | Mocks ML-PhaseA vs Prolog-PhaseC; checks decision code. | Confirms `PHASE_DISCREPANCY` is surfaced to user. | Does not automatically re-assign physical phase. |
| `test_10_streamlit_app_headless_execution` | UI Integration | Runs `AppTest.from_file('src/app.py')`; checks 0 exceptions. | Verifies Streamlit dashboard compiles and runs headlessly. | Does not verify browser visual CSS or font rendering. |

---

## 10. University Presentation Scripts & 22 Faculty Viva Q&As

### 10.1 90-Second Viva Pitch
> *"Respected evaluators, in **IndusDiag-X**, we address the 'black-box' dilemma in AI-based induction motor fault diagnosis. While Random Forest classifiers achieve high accuracy, they cannot explain their electrical reasoning to maintenance engineers.*  
>  
> *We extract 35 physically grounded statistical, time-domain, and spectral features from three-phase stator current waveforms. These features feed two parallel engines: a Random Forest classifier that identifies fine-grained fault severity across 13 classes, and an SWI-Prolog expert system that evaluates first-principles electrical balance rules.*  
>  
> *Our hybrid decision layer compares both pathways. When both agree, it reports high-confidence consensus with full rule traceability. When they disagree—such as when an ML model predicts a fault on a motor with perfectly balanced currents—the system flags a diagnostic conflict, alerting operators to potential false alarms. On our 13-class benchmark, IndusDiag-X achieves 89.2% group-cross-validated accuracy while providing complete physical explainability."*

### 10.2 Top 5 Viva Questions & Accurate Answers

1. **Why not use Deep Learning?**  
   *Answer:* With 65 recordings, deep neural networks would overfit severely. Random Forest handles tabular features with high resistance to noise and provides interpretable feature importances.
2. **How did you prevent data leakage in cross-validation?**  
   *Answer:* We used `LeaveOneGroupOut` grouped strictly by the 5 trial repetitions. Recordings from test trial $k$ never appear in the training partition for fold $k$.
3. **Is 5.5% current imbalance a universal standard?**  
   *Answer:* No. IEEE Std 112 and NEMA MG-1 define limits for **voltage unbalance** ($<1\%$). Our 5.5% current imbalance threshold is an **empirical boundary** observed under balanced laboratory power supply on this specific testbed.
4. **Does the hybrid system improve classification accuracy over ML alone?**  
   *Answer:* No. We do not claim hybrid fusion boosts raw accuracy. Its purpose is **explainability, rule traceability, and safety against silent false positives**.
5. **What happens if a sensor breaks and readings are distorted?**  
   *Answer:* If sensor distortion causes phase imbalance, both systems may conclude an anomaly exists. Therefore, **agreement proves concordance between models, not physical ground-truth infallibility**.

---

## 11. One-Page Technical Reference Sheet

```
========================================================================================
INDUSDIAG-X: QUICK TECHNICAL CHEAT SHEET (PRINT & KEEP FOR VIVA)
========================================================================================

1. CORE METRICS & BENCHMARKS (5-Fold Group Cross-Validation):
   - Total Recordings: 65 (1000 samples x 3 channels @ 1000 Hz)
   - Verified Classes: 13 (1 Healthy + 12 ITSC Faults at 10%, 20%, 30%, 40% per phase)
   - Random Forest Accuracy: 89.23% (+/- 7.84%) | Macro-F1: 0.8615
   - Logistic Regression Baseline: 63.08% (+/- 20.29%) | Dummy Baseline: 7.69%

2. THE 35 EXTRACTED FEATURES:
   - 24 Phase Features: Mean, Std, RMS, Peak, Peak-to-Peak, Crest Factor, Skew, Kurtosis (x3 phases)
   - 8 Imbalance Features: Average RMS, Percentage Imbalance Ratio, Pairwise Diffs (AB, BC, CA),
     Normalized Ratios (Ia/avg, Ib/avg, Ic/avg)
   - 3 Spectral Features: FFT-based Total Harmonic Distortion Estimates (Ia, Ib, Ic)

3. SWI-PROLOG EXPERT SYSTEM (diagnose/13):
   - 9 Inputs: Imbalance, Ia, Ib, Ic, Iavg, DiffAB, DiffBC, DiffCA, THD
   - 4 Outputs: Condition, Phase, SeverityBand, RulesFired
   - Healthy Threshold: Imbalance <= 5.5% (Empirical boundary derived from testbed observations)
   - Fault Threshold: Imbalance > 5.5% -> ITSC_FAULT_SUSPECTED
   - Phase Localization: Pairwise divergence > 0.25 A -> PHASE_A, PHASE_B, PHASE_C

4. HYBRID DECISION OUTCOMES:
   - CONCORDANT_HEALTHY: Both agree motor is healthy (Imbalance <= 5.5%)
   - CONCORDANT_FAULT: Both agree on ITSC fault AND localize the same phase
   - PHASE_DISCREPANCY: Both detect fault, but diverge on phase localization
   - DISCORDANT_FALSE_ALARM_RISK: ML flags fault, but physical imbalance <= 5.5%
   - DISCORDANT_MISSED_FAULT_RISK: ML flags healthy, but physical imbalance > 5.5%

5. COMMANDS TO OPERATE:
   - Run Tests: python -m unittest discover -s tests -v (10 tests, 100% pass)
   - Retrain/Evaluate: python src/train_model.py
   - Launch Web UI: python -m streamlit run src/app.py (http://localhost:8501)
========================================================================================
```
