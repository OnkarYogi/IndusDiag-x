# IndusDiag-X: Learning Guide Corrections & Verification Audit

**Document:** `LEARNING_GUIDE_CORRECTIONS.md`  
**Purpose:** Technical audit of claims in `PROJECT_LEARNING_GUIDE.md` against actual implementation in `src/`, test results, IEEE standards, and Streamlit UI.  
**Auditor:** Senior Machine-Learning & Knowledge-Based Systems Engineer  
**Status:** Verification Complete — All Discrepancies Cataloged & Reconciled  

---

## 1. Issue-by-Issue Audit Table

| Issue No. | Topic / Claim | Evidence Checked | Technical Conclusion | Documentation Update Made |
|---|---|---|---|---|
| **1** | **IEEE Standards Attribution** | `src/feature_extraction.py` (lines 138–141), `IEEE Std 112`, `IEEE Std 141`, `NEMA MG-1`. | Formula is standard percentage unbalance $\frac{\max\|I_p - I_{avg}\|}{I_{avg}} \times 100\%$. However, IEEE Std 112 and NEMA MG-1 define limits for **voltage unbalance** ($< 1\%$). The **5.5% current unbalance threshold is purely empirical**, derived from the ITSC dataset. | Removed claims of a codified "IEEE 5.5% threshold". Attributed formula to standard unbalance definitions and explicitly labeled 5.5% as an empirical testbed boundary. |
| **2** | **Severity Fusion in `hybrid.py`** | `src/hybrid.py` (lines 172–185, `_fuse_decisions()`). | Concordance is decided solely by: `ml_condition == "ITSC_FAULT" and prolog_cond == "ITSC_FAULT_SUSPECTED" and ml_phase == prolog_mapped_phase`. **Severity level is NOT compared for concordance.** RF can output Level 1 and Prolog can output `SEVERITY_2_SUBSTANTIAL` without changing status from `CONCORDANT_FAULT`. | Documented that `decision_status` evaluates condition and localized phase only. Severity differences are surfaced in the narrative text and metrics, but do not trigger a discrepancy. |
| **3** | **Phase Localization Logic** | `src/diagnosis.pl` (lines 70–90), experimental dataset averages across all 65 files. | In ITSC, turn faults in a double-star/unloaded motor testbed cause asymmetric mutual coupling. When Phase A shorts, measured line currents show $I_a, I_b \ge I_c$. The Prolog rule requires $I_a, I_b \ge I_c$ and $\Delta_{ca}, \Delta_{bc} > 0.25\text{ A}$. This reflects the empirical behavior of this specific motor testbed, but is **not a universal generalized motor law**. | Explained the exact motor coupling phenomenon in the ITSC testbed. Documented why this rule is motor- and testbed-specific, noting that general delta/star or loaded motors exhibit different current distribution. |
| **4** | **Healthy Diagnosis & Safety Claims** | `src/hybrid.py` (lines 157–170), electrical fault physics. | A result of `CONCORDANT_HEALTHY` means **no inter-turn winding asymmetry was detected exceeding 5.5%**. It does NOT prove the motor has no broken rotor bars, bearing faults, or insulation degradation. The software is purely advisory and does **not actuate physical circuit breakers or prevent shutdowns**. | Replaced all language claiming "prevents motor shutdowns" with "advisory decision-support system that alerts operators and flags potential false alarms." |
| **5** | **Feature Equations & THD Implementation** | `src/feature_extraction.py` (lines 70–101, 138–154), FFT bin allocation. | $N = 1000$, $f_s = 1000\text{ Hz} \implies \Delta f = 1\text{ Hz}$. 60 Hz fundamental is at bin index 60. The THD window masks bins $60 \pm 2$ ($58\dots62\text{ Hz}$) to prevent spectral leakage, summing all remaining non-DC bins. | Corrected the mathematical formula to match code: $\text{THD}_{est} = \frac{\sqrt{\sum_{k \notin [k_0 - 2, k_0 + 2]} \|X[k]\|^2}}{\|X[k_0]\|}$. Explained that this is a broad-band non-fundamental ratio, not a classic harmonic-only sum. |
| **6** | **Streamlit UI Layout & Tabs** | `src/app.py` (lines 62–224), `streamlit.testing.v1.AppTest`. | `src/app.py` uses: Sidebar (Radio: "Select from ITSC Dataset" / "Upload Custom CSV File", Dropdown, Ground Truth Info card); Main (Title, Section 1: Hybrid banner, Section 2: ML vs Prolog 2-column metrics & bars, Section 3: 3 tabs: "Current Waveforms", "Physical Features", "Model Evaluation Benchmarks"). | Aligned UI walkthrough with exact component keys, tab names, and visual layout. |
| **7** | **Physical & Environmental Claims** | Dataset publication (*Measurement*, 2023), `README.md` from `ibarram/ITSC`. | The testbed was operated at steady state without mechanical load at ambient temperature. Claims of "$250^\circ\text{C}$ hotspot temperature" are theoretical ITSC failure physics, not sensor measurements from this testbed. | Clarified that the dataset contains no temperature sensors. Distinguished general machine failure theory from the actual measured current data. |
| **8** | **Model Evaluation Status** | `src/train_model.py`, `models/model_metadata.json`, `AUDIT_REPORT.md`. | 5-Fold Group CV metrics (RF: 89.23%, Logistic Regression: 63.08%, Dummy: 7.69%) were independently reproduced by executing `train_model.py` and `test_indusdiag.py`. | Retained verified metrics and clearly stated they represent 5-fold Leave-One-Repetition-Out group cross-validation on the 65-file benchmark. |

---

## 2. Summary of Documentation Action Taken
1. Created `LEARNING_GUIDE_CORRECTIONS.md` (this file).
2. Updated `PROJECT_LEARNING_GUIDE.md` to reflect these exact findings across Sections 1, 4, 5, 6, 7, 8, and 10.
