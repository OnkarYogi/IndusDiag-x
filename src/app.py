"""
IndusDiag-X Web Application
===========================
Streamlit user interface for explainable hybrid induction motor fault diagnosis.
Allows selecting existing dataset recordings or uploading custom 3-phase CSV files.
Displays:
1. Signal Visualizations (Waveforms & Phase Currents)
2. Machine Learning Classifier Outputs & Class Probabilities
3. SWI-Prolog Expert System Inferences & Triggered Rules
4. Hybrid Concordance / Conflict Resolution & Explanations
5. Offline Cross-Validation Evaluation Benchmarks
"""

import os
import sys
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

# Add src to path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from data_loader import load_single_recording, find_dataset_root, CLASS_MAPPING
from hybrid import IndusDiagHybridSystem
from prolog_interface import check_swipl_installed

st.set_page_config(
    page_title="IndusDiag-X | Hybrid AI Motor Diagnosis",
    page_icon="⚡",
    layout="wide"
)

# Header & Introduction
st.title("⚡ IndusDiag-X: Explainable Hybrid AI Fault Diagnosis")
st.markdown("""
**An Explainable Hybrid System for Induction Motor Inter-Turn Short-Circuit (ITSC) Diagnosis**  
*Combines Supervised Random Forest Machine Learning with SWI-Prolog First-Principles Physical Reasoning.*
""")

# Initialize Hybrid System
@st.cache_resource
def get_hybrid_system():
    try:
        return IndusDiagHybridSystem(
            model_path="models/random_forest_model.joblib",
            metadata_path="models/model_metadata.json"
        )
    except Exception as e:
        st.error(f"Failed to load trained model: {e}. Please ensure `python src/train_model.py` was executed.")
        return None

system = get_hybrid_system()

# Check SWI-Prolog environment
swipl_available = check_swipl_installed()
if not swipl_available:
    st.warning("⚠️ **SWI-Prolog is not found on system PATH.** Prolog rules will run in degraded/mock mode.")

# Sidebar: Recording Selection
st.sidebar.header("📁 Select Stator Current Recording")
input_mode = st.sidebar.radio("Data Source:", ["Select from ITSC Dataset", "Upload Custom CSV File"])

signals = None
metadata = None

if input_mode == "Select from ITSC Dataset":
    try:
        root_dir = find_dataset_root()
        all_csvs = sorted(glob.glob(os.path.join(root_dir, "**", "SC_*.csv"), recursive=True))
        file_options = {os.path.basename(p): p for p in all_csvs if not os.path.basename(p).startswith("._")}
        
        selected_file_name = st.sidebar.selectbox("Choose Recording:", list(file_options.keys()))
        selected_path = file_options[selected_file_name]
        
        signals, metadata = load_single_recording(selected_path)
        st.sidebar.success(f"Loaded: `{selected_file_name}`")
        st.sidebar.info(
            f"**Ground Truth:** {metadata['class_code']}\n\n"
            f"- Condition: {metadata['condition']}\n"
            f"- Phase: {metadata['fault_phase']}\n"
            f"- Severity: {metadata['severity']}"
        )
    except Exception as e:
        st.sidebar.error(f"Error accessing dataset: {e}")

else:
    uploaded_file = st.sidebar.file_uploader("Upload 3-Phase CSV (No Header, [Ia, Ib, Ic]):", type=["csv"])
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file, header=None)
            if df.shape[1] != 3:
                st.sidebar.error(f"CSV must contain exactly 3 columns (Ia, Ib, Ic), got {df.shape[1]}.")
            else:
                signals = df.to_numpy(dtype=np.float64)
                metadata = {
                    "filename": uploaded_file.name,
                    "class_code": "Uploaded (Unknown)",
                    "condition": "UNKNOWN",
                    "fault_phase": "UNKNOWN",
                    "severity": -1,
                    "description": "User uploaded current recording"
                }
                st.sidebar.success(f"Loaded uploaded file ({signals.shape[0]} samples)")
        except Exception as e:
            st.sidebar.error(f"Error reading uploaded file: {e}")

# Main Diagnostic Dashboard
if signals is not None and system is not None:
    # Run Complete Hybrid Diagnosis
    with st.spinner("Running Hybrid Diagnostic Pipeline (ML + Prolog)..."):
        diag_result = system.diagnose_recording(signals, metadata)

    ml = diag_result["ml_prediction"]
    pl = diag_result["prolog_evidence"]
    fusion = diag_result["fusion"]
    feats = diag_result["features_summary"]

    # Section 1: Final Hybrid Decision Banner
    st.subheader("1. ⚖️ Hybrid Diagnostic Outcome")
    
    status = fusion["decision_status"]
    if "CONCORDANT" in status:
        st.success(f"### ✅ {fusion['decision_status']} — {fusion['final_condition']}")
    elif "DISCORDANT" in status or "DISCREPANCY" in status:
        st.warning(f"### ⚠️ {fusion['decision_status']} — {fusion['final_condition']}")
    else:
        st.info(f"### ℹ️ {fusion['decision_status']} — {fusion['final_condition']}")

    st.markdown(f"**Explanation:** {fusion['explanation']}")
    if fusion.get("warning"):
        st.warning(f"**Action Notice:** {fusion['warning']}")

    st.divider()

    # Section 2: Side-by-Side Component Evidence
    st.subheader("2. 🔍 Dual Pathway Component Evidence")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🤖 Data-Driven Pathway (Random Forest)")
        st.metric(
            label="Predicted Class",
            value=ml["class_code"],
            delta=f"{ml['confidence_estimate']*100:.1f}% Model Confidence"
        )
        st.markdown(f"- **Inferred Condition:** `{ml['condition']}`")
        st.markdown(f"- **Affected Phase:** `{ml['fault_phase']}`")
        st.markdown(f"- **Fault Severity:** `Level {ml['severity']}`")

        # Top-3 class probability breakdown
        sorted_probs = sorted(ml["class_probabilities"].items(), key=lambda x: x[1], reverse=True)[:4]
        st.caption("Class Probability Distribution (Top Estimates):")
        prob_df = pd.DataFrame(sorted_probs, columns=["Class", "Estimated Probability"])
        st.bar_chart(prob_df.set_index("Class"))

    with col2:
        st.markdown("### 📜 Knowledge-Based Pathway (SWI-Prolog)")
        st.metric(
            label="Expert System State",
            value=pl.get("condition", "N/A"),
            delta=f"Imbalance: {feats['current_imbalance_ratio']:.2f}%"
        )
        st.markdown(f"- **Localized Phase:** `{pl.get('phase', 'N/A')}`")
        st.markdown(f"- **Severity Band:** `{pl.get('severity_band', 'N/A')}`")
        
        st.markdown("**Rules Fired in Knowledge Base:**")
        rules = pl.get("rules_fired", [])
        if rules:
            for r in rules:
                st.code(f"✔ {r}", language="prolog")
        else:
            st.write("No active fault rules triggered.")

    st.divider()

    # Section 3: Signal Visualization & Physical Metrics
    st.subheader("3. 📊 Current Waveforms & Feature Signatures")
    tab_wave, tab_feats, tab_eval = st.tabs(["Current Waveforms", "Physical Features", "Model Evaluation Benchmarks"])

    with tab_wave:
        fig, ax = plt.subplots(figsize=(10, 3.5))
        samples_to_plot = min(len(signals), 200)  # show first ~12 cycles
        ax.plot(signals[:samples_to_plot, 0], label="Phase A (Ia)", color="#1f77b4", alpha=0.85)
        ax.plot(signals[:samples_to_plot, 1], label="Phase B (Ib)", color="#ff7f0e", alpha=0.85)
        ax.plot(signals[:samples_to_plot, 2], label="Phase C (Ic)", color="#2ca02c", alpha=0.85)
        ax.set_title(f"3-Phase Stator Current Recordings (First {samples_to_plot} Samples)")
        ax.set_xlabel("Sample Index")
        ax.set_ylabel("Current (A)")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper right")
        st.pyplot(fig)
        plt.close()

    with tab_feats:
        fcol1, fcol2, fcol3 = st.columns(3)
        fcol1.metric("Ia RMS", f"{feats['ia_rms']:.3f} A")
        fcol2.metric("Ib RMS", f"{feats['ib_rms']:.3f} A")
        fcol3.metric("Ic RMS", f"{feats['ic_rms']:.3f} A")

        fcol4, fcol5, fcol6 = st.columns(3)
        fcol4.metric("Average RMS", f"{feats['i_rms_avg']:.3f} A")
        fcol5.metric("Current Imbalance", f"{feats['current_imbalance_ratio']:.2f} %")
        fcol6.metric("Max THD Ratio", f"{feats['thd_max']:.3f}")

    with tab_eval:
        st.markdown("### 📈 Offline Model Cross-Validation Results")
        try:
            with open("models/model_metadata.json", "r") as mf:
                mdata = json.load(mf)["results"]
            
            ecol1, ecol2, ecol3 = st.columns(3)
            ecol1.metric("Random Forest Accuracy", f"{mdata['random_forest']['mean_accuracy']*100:.1f}%", f"+/- {mdata['random_forest']['std_accuracy']*100:.1f}%")
            ecol2.metric("Random Forest Macro F1", f"{mdata['random_forest']['mean_macro_f1']:.3f}")
            ecol3.metric("Logistic Regression Baseline", f"{mdata['logistic_regression']['mean_accuracy']*100:.1f}%")

            st.caption("Evaluation Strategy: 5-Fold Group-Aware Cross-Validation (Leave-One-Repetition-Out) across all 65 recordings.")
            if os.path.exists("models/confusion_matrix.png"):
                st.image("models/confusion_matrix.png", caption="Group-Aware Cross-Validation Confusion Matrix", width=650)
        except Exception as e:
            st.info(f"Could not load evaluation benchmark metrics: {e}")

else:
    st.info("👈 Please select a recording from the left sidebar to start diagnostic analysis.")
