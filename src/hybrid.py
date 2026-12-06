"""
IndusDiag-X Hybrid Integration Layer
====================================
Combines the Random Forest machine-learning predictions with rule-based diagnostic
evidence from SWI-Prolog.

Hybrid Policy:
--------------
1. AGREEMENT:
   - ML and Prolog agree on the macroscopic condition (e.g., both conclude Healthy,
     or both conclude Fault on the same Phase).
   - High diagnostic confidence supported by empirical evidence and physical rule matching.
2. PARTIAL AGREEMENT / PHASE CONFLICT:
   - ML and Prolog both identify an ITSC fault, but diverge on the specific phase localization.
   - Status flagged as 'PHASE_DISAGREEMENT' with both perspectives clearly presented.
3. CONFLICT:
   - ML predicts a Fault while Prolog reports Healthy (Normal balance < 5.5%), OR
   - ML predicts Healthy while Prolog detects elevated current imbalance.
   - Transparently flagged as 'DIAGNOSTIC_CONFLICT'.
4. INSUFFICIENT EVIDENCE / DEGRADED INPUT:
   - Signal features are incomplete, missing, or Prolog engine is unavailable.
   - Reports 'INSUFFICIENT_EVIDENCE' or 'RULE_ENGINE_UNAVAILABLE'.
"""

import os
import json
import joblib
import numpy as np
from typing import Dict, Any, Optional

from feature_extraction import extract_features_from_signals, FEATURE_COLUMNS
from prolog_interface import query_prolog_diagnostic, check_swipl_installed


class IndusDiagHybridSystem:
    def __init__(self, model_path: str = "models/random_forest_model.joblib",
                 metadata_path: str = "models/model_metadata.json"):
        self.model_path = model_path
        self.metadata_path = metadata_path
        self.rf_model = None
        self.metadata = None
        self._load_artifacts()

    def _load_artifacts(self):
        """Loads serialized Random Forest model and metadata."""
        if not os.path.exists(self.model_path) or not os.path.exists(self.metadata_path):
            raise FileNotFoundError(
                f"Model or metadata not found at '{self.model_path}'. "
                "Please run `python src/train_model.py` first."
            )
        self.rf_model = joblib.load(self.model_path)
        with open(self.metadata_path, "r") as f:
            self.metadata = json.load(f)

    def diagnose_recording(self, signals: np.ndarray, ground_truth_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Executes complete hybrid diagnostic workflow on a 3-phase signal array (N, 3).
        """
        # 1. Feature Extraction
        features = extract_features_from_signals(signals)

        # 2. Random Forest Inference
        feat_vector = np.array([[features[c] for c in FEATURE_COLUMNS]], dtype=np.float64)
        rf_pred_idx = int(self.rf_model.predict(feat_vector)[0])
        rf_pred_class = self.metadata["class_names"][rf_pred_idx]
        rf_proba = self.rf_model.predict_proba(feat_vector)[0]
        rf_confidence = float(np.max(rf_proba))

        # Class details from metadata
        class_info = self.metadata["class_mapping"].get(rf_pred_class, {})
        ml_condition = class_info.get("condition", "UNKNOWN")
        ml_phase = class_info.get("phase", "UNKNOWN")
        ml_severity = class_info.get("severity", -1)

        # 3. SWI-Prolog Inference
        thd_max = max(features["ia_thd_est"], features["ib_thd_est"], features["ic_thd_est"])
        prolog_res = query_prolog_diagnostic(
            imbalance_ratio=features["current_imbalance_ratio"],
            ia_rms=features["ia_rms"],
            ib_rms=features["ib_rms"],
            ic_rms=features["ic_rms"],
            i_avg=features["i_rms_avg"],
            diff_ab=features["diff_ab_rms"],
            diff_bc=features["diff_bc_rms"],
            diff_ca=features["diff_ca_rms"],
            thd_max=thd_max
        )

        # 4. Hybrid Decision Policy & Fusion
        fusion = self._fuse_decisions(
            ml_pred_class=rf_pred_class,
            ml_condition=ml_condition,
            ml_phase=ml_phase,
            ml_severity=ml_severity,
            ml_confidence=rf_confidence,
            prolog_res=prolog_res,
            features=features
        )

        return {
            "ml_prediction": {
                "class_code": rf_pred_class,
                "condition": ml_condition,
                "fault_phase": ml_phase,
                "severity": ml_severity,
                "confidence_estimate": rf_confidence,
                "class_probabilities": {
                    cls_name: float(prob)
                    for cls_name, prob in zip(self.metadata["class_names"], rf_proba)
                }
            },
            "prolog_evidence": prolog_res,
            "fusion": fusion,
            "features_summary": {
                "ia_rms": features["ia_rms"],
                "ib_rms": features["ib_rms"],
                "ic_rms": features["ic_rms"],
                "i_rms_avg": features["i_rms_avg"],
                "current_imbalance_ratio": features["current_imbalance_ratio"],
                "diff_ab_rms": features["diff_ab_rms"],
                "diff_bc_rms": features["diff_bc_rms"],
                "diff_ca_rms": features["diff_ca_rms"],
                "thd_max": thd_max
            },
            "ground_truth": ground_truth_meta
        }

    def _fuse_decisions(self, ml_pred_class: str, ml_condition: str, ml_phase: str,
                        ml_severity: int, ml_confidence: float,
                        prolog_res: Dict[str, Any], features: Dict[str, float]) -> Dict[str, Any]:
        """Compares ML prediction with Prolog expert reasoning."""
        if prolog_res.get("status") != "SUCCESS":
            return {
                "decision_status": "PROLOG_UNAVAILABLE",
                "final_condition": ml_condition,
                "explanation": (
                    f"ML classified condition as '{ml_pred_class}' ({ml_confidence*100:.1f}% estimated confidence), "
                    f"but Prolog rule evaluation was unavailable: {prolog_res.get('error')}"
                ),
                "is_concordant": False,
                "warning": "Prolog expert validation skipped due to execution error."
            }

        prolog_cond = prolog_res["condition"]
        prolog_phase = prolog_res["phase"]
        rules = prolog_res["rules_fired"]

        # Map phase format for comparison
        phase_map = {
            "PHASE_A": "Phase_A",
            "PHASE_B": "Phase_B",
            "PHASE_C": "Phase_C",
            "NONE": "None"
        }
        prolog_mapped_phase = phase_map.get(prolog_phase, "UNKNOWN")

        # Scenario 1: Both agree Healthy
        if ml_condition == "HEALTHY" and prolog_cond == "HEALTHY":
            return {
                "decision_status": "CONCORDANT_HEALTHY",
                "final_condition": "HEALTHY",
                "is_concordant": True,
                "explanation": (
                    f"Consensus: Motor operates under normal balanced conditions. "
                    f"Random Forest classified as Healthy ({ml_confidence*100:.1f}%). "
                    f"Prolog verified balance with current imbalance of {features['current_imbalance_ratio']:.2f}% "
                    f"(<= 5.5% empirical threshold aligned with NEMA/IEEE unbalance guidelines). Rules fired: {rules}."
                ),
                "warning": None
            }

        # Scenario 2: Both agree Fault and Phase matches
        if ml_condition == "ITSC_FAULT" and prolog_cond == "ITSC_FAULT_SUSPECTED" and ml_phase == prolog_mapped_phase:
            return {
                "decision_status": "CONCORDANT_FAULT",
                "final_condition": f"ITSC_FAULT ({ml_phase})",
                "is_concordant": True,
                "explanation": (
                    f"Consensus: ITSC fault detected on {ml_phase}. "
                    f"Random Forest predicted class '{ml_pred_class}' with {ml_confidence*100:.1f}% confidence. "
                    f"Prolog validated winding asymmetry on {prolog_phase} with imbalance ratio "
                    f"{features['current_imbalance_ratio']:.2f}% ({prolog_res['severity_band']}). "
                    f"Rules fired: {rules}."
                ),
                "warning": None
            }

        # Scenario 3: Both detect Fault, but Phase localization differs
        if ml_condition == "ITSC_FAULT" and prolog_cond == "ITSC_FAULT_SUSPECTED" and ml_phase != prolog_mapped_phase:
            return {
                "decision_status": "PHASE_DISCREPANCY",
                "final_condition": "ITSC_FAULT (UNCERTAIN_PHASE)",
                "is_concordant": False,
                "explanation": (
                    f"Both systems confirm an abnormal ITSC condition (Imbalance: {features['current_imbalance_ratio']:.2f}%), "
                    f"but diverge on phase localization. ML predicts {ml_phase} (Class: {ml_pred_class}), "
                    f"whereas Prolog rules localized {prolog_phase} based on pairwise RMS divergence. "
                    f"Rules fired: {rules}."
                ),
                "warning": "Inspect physical windings on both suspected phases."
            }

        # Scenario 4: ML predicts Fault, but Prolog finds Balanced / Healthy
        if ml_condition == "ITSC_FAULT" and prolog_cond == "HEALTHY":
            return {
                "decision_status": "DISCORDANT_FALSE_ALARM_RISK",
                "final_condition": "UNCERTAIN_ANOMALY",
                "is_concordant": False,
                "explanation": (
                    f"Disagreement: ML predicted fault '{ml_pred_class}', but physical current imbalance "
                    f"is only {features['current_imbalance_ratio']:.2f}%, which satisfies healthy balanced criteria (<= 5.5%). "
                    f"Potential ML false alarm or borderline sub-threshold anomaly. Rules fired: {rules}."
                ),
                "warning": "ML prediction not supported by physical rule criteria."
            }

        # Scenario 5: ML predicts Healthy, but Prolog finds High Imbalance
        if ml_condition == "HEALTHY" and prolog_cond == "ITSC_FAULT_SUSPECTED":
            return {
                "decision_status": "DISCORDANT_MISSED_FAULT_RISK",
                "final_condition": "SUSPECTED_FAULT_NEEDS_INSPECTION",
                "is_concordant": False,
                "explanation": (
                    f"Disagreement: ML classified recording as Healthy, but physical current imbalance "
                    f"is {features['current_imbalance_ratio']:.2f}% (exceeds healthy threshold > 5.5%). "
                    f"Prolog fired {rules}. Potential ML false negative."
                ),
                "warning": "Physical imbalance observed despite healthy ML prediction."
            }

        # Scenario 6: Inconclusive
        return {
            "decision_status": "INCONCLUSIVE",
            "final_condition": "INCONCLUSIVE",
            "is_concordant": False,
            "explanation": f"Diagnostic evidence inconclusive. ML: {ml_pred_class}, Prolog: {prolog_cond}. Rules fired: {rules}.",
            "warning": "Unresolved diagnostic state."
        }


if __name__ == "__main__":
    from data_loader import load_single_recording, find_dataset_root
    import glob, os

    root = find_dataset_root()
    system = IndusDiagHybridSystem()

    print("Testing Hybrid System on sample files...")
    # Test healthy
    hlt_file = glob.glob(os.path.join(root, "SC_HLT", "*.csv"))[0]
    sig_hlt, meta_hlt = load_single_recording(hlt_file)
    res_hlt = system.diagnose_recording(sig_hlt, meta_hlt)
    print(f"\n[Test 1] {meta_hlt['filename']}:")
    print(f"  ML Pred: {res_hlt['ml_prediction']['class_code']} ({res_hlt['ml_prediction']['confidence_estimate']:.2f})")
    print(f"  Prolog:  {res_hlt['prolog_evidence']['condition']} - {res_hlt['prolog_evidence']['rules_fired']}")
    print(f"  Fusion:  {res_hlt['fusion']['decision_status']}")
    print(f"  Note:    {res_hlt['fusion']['explanation']}")

    # Test fault
    fault_file = glob.glob(os.path.join(root, "SC_A3_B0_C0", "*.csv"))[0]
    sig_f, meta_f = load_single_recording(fault_file)
    res_f = system.diagnose_recording(sig_f, meta_f)
    print(f"\n[Test 2] {meta_f['filename']}:")
    print(f"  ML Pred: {res_f['ml_prediction']['class_code']} ({res_f['ml_prediction']['confidence_estimate']:.2f})")
    print(f"  Prolog:  {res_f['prolog_evidence']['condition']} - {res_f['prolog_evidence']['rules_fired']}")
    print(f"  Fusion:  {res_f['fusion']['decision_status']}")
    print(f"  Note:    {res_f['fusion']['explanation']}")
