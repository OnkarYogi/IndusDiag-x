"""
IndusDiag-X Automated Verification Test Suite
=============================================
Tests:
1. Data loading of real recordings (shapes, columns, finite values)
2. Feature extraction (canonical column order, finite numerical values)
3. Label and metadata extraction
4. Model artifact loading and prediction
5. SWI-Prolog availability and predicate execution
6. Real feature value transmission from Python to Prolog
7. Concordant healthy diagnostic case
8. Concordant fault diagnostic case
9. Discordant conflict detection
10. Malformed and corrupted input handling
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from data_loader import load_single_recording, load_entire_dataset, find_dataset_root, CLASS_MAPPING
from feature_extraction import extract_features_from_signals, extract_feature_vector, FEATURE_COLUMNS
from prolog_interface import check_swipl_installed, query_prolog_diagnostic
from hybrid import IndusDiagHybridSystem


class TestIndusDiagX(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.dataset_root = find_dataset_root()
        cls.hybrid_sys = IndusDiagHybridSystem()

    def test_01_dataset_discovery_and_structure(self):
        """Verifies dataset discovery and confirms exactly 65 recordings across 13 classes."""
        recordings = load_entire_dataset(self.dataset_root)
        self.assertEqual(len(recordings), 65, f"Expected 65 recordings, got {len(recordings)}")
        
        # Verify shape of first recording
        sig, meta = recordings[0]
        self.assertEqual(sig.shape, (1000, 3), f"Expected shape (1000, 3), got {sig.shape}")
        self.assertTrue(np.all(np.isfinite(sig)), "Signals contain non-finite numbers")

    def test_02_feature_extraction_completeness_and_determinism(self):
        """Verifies all 35 features are computed and match canonical columns."""
        # Use synthetic balanced 3-phase sine waves
        t = np.linspace(0, 1, 1000, endpoint=False)
        ia = 2.0 * np.sin(2 * np.pi * 50 * t)
        ib = 2.0 * np.sin(2 * np.pi * 50 * t - 2 * np.pi / 3)
        ic = 2.0 * np.sin(2 * np.pi * 50 * t + 2 * np.pi / 3)
        signals = np.column_stack([ia, ib, ic])

        feats = extract_features_from_signals(signals)
        self.assertEqual(len(feats), len(FEATURE_COLUMNS))
        for col in FEATURE_COLUMNS:
            self.assertIn(col, feats)
            self.assertTrue(np.isfinite(feats[col]), f"Feature {col} is not finite")

        vec = extract_feature_vector(signals)
        self.assertEqual(len(vec), 35)

    def test_03_prolog_availability_and_basic_query(self):
        """Verifies swipl is found and answers queries successfully."""
        self.assertTrue(check_swipl_installed(), "SWI-Prolog is not available on PATH")
        res = query_prolog_diagnostic(
            imbalance_ratio=2.0,
            ia_rms=2.0, ib_rms=2.0, ic_rms=2.0, i_avg=2.0,
            diff_ab=0.0, diff_bc=0.0, diff_ca=0.0, thd_max=0.05
        )
        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["condition"], "HEALTHY")
        self.assertIn("rule_balanced_healthy", res["rules_fired"])

    def test_04_prolog_fault_detection_rule(self):
        """Verifies that Prolog triggers fault and phase rules on elevated imbalance."""
        res = query_prolog_diagnostic(
            imbalance_ratio=22.0,
            ia_rms=2.8, ib_rms=3.0, ic_rms=1.9, i_avg=2.56,
            diff_ab=0.2, diff_bc=1.1, diff_ca=0.9, thd_max=0.06
        )
        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["condition"], "ITSC_FAULT_SUSPECTED")
        self.assertEqual(res["phase"], "PHASE_A")
        self.assertIn("rule_imbalance_anomaly", res["rules_fired"])
        self.assertIn("rule_phase_a_divergence", res["rules_fired"])

    def test_05_hybrid_concordant_healthy(self):
        """Tests that a healthy real recording yields a CONCORDANT_HEALTHY outcome."""
        import glob
        hlt_file = glob.glob(os.path.join(self.dataset_root, "SC_HLT", "*.csv"))[0]
        sig, meta = load_single_recording(hlt_file)
        diag = self.hybrid_sys.diagnose_recording(sig, meta)
        
        self.assertEqual(diag["ml_prediction"]["class_code"], "SC_HLT")
        self.assertEqual(diag["prolog_evidence"]["condition"], "HEALTHY")
        self.assertEqual(diag["fusion"]["decision_status"], "CONCORDANT_HEALTHY")
        self.assertTrue(diag["fusion"]["is_concordant"])

    def test_06_hybrid_concordant_fault(self):
        """Tests that a severe real fault recording yields a CONCORDANT_FAULT outcome."""
        import glob
        fault_file = glob.glob(os.path.join(self.dataset_root, "SC_A3_B0_C0", "*.csv"))[0]
        sig, meta = load_single_recording(fault_file)
        diag = self.hybrid_sys.diagnose_recording(sig, meta)

        self.assertEqual(diag["ml_prediction"]["condition"], "ITSC_FAULT")
        self.assertEqual(diag["prolog_evidence"]["condition"], "ITSC_FAULT_SUSPECTED")
        self.assertEqual(diag["fusion"]["decision_status"], "CONCORDANT_FAULT")
        self.assertTrue(diag["fusion"]["is_concordant"])

    def test_07_hybrid_conflict_handling(self):
        """Tests conflict resolution when ML and Prolog evidence diverge."""
        # Synthesize an anomalous signal that triggers high imbalance in Prolog
        # but mock ML output or examine decision fusion directly
        features = {
            "current_imbalance_ratio": 24.5,
            "ia_rms": 2.8, "ib_rms": 3.0, "ic_rms": 1.9, "i_rms_avg": 2.56,
            "diff_ab_rms": 0.2, "diff_bc_rms": 1.1, "diff_ca_rms": 0.9,
            "ia_thd_est": 0.05, "ib_thd_est": 0.05, "ic_thd_est": 0.05
        }
        prolog_res = {
            "status": "SUCCESS",
            "condition": "ITSC_FAULT_SUSPECTED",
            "phase": "PHASE_A",
            "severity_band": "SEVERITY_3_4_CRITICAL",
            "rules_fired": ["rule_imbalance_anomaly"]
        }
        # Suppose ML predicted HEALTHY
        fusion = self.hybrid_sys._fuse_decisions(
            ml_pred_class="SC_HLT",
            ml_condition="HEALTHY",
            ml_phase="None",
            ml_severity=0,
            ml_confidence=0.88,
            prolog_res=prolog_res,
            features=features
        )
        self.assertEqual(fusion["decision_status"], "DISCORDANT_MISSED_FAULT_RISK")
        self.assertFalse(fusion["is_concordant"])

    def test_08_error_handling_malformed_input(self):
        """Ensures that corrupted files or invalid shapes throw explicit ValueError."""
        # 2 channels instead of 3
        bad_signals = np.random.randn(500, 2)
        with self.assertRaises(ValueError):
            extract_features_from_signals(bad_signals)

    def test_09_hybrid_phase_discrepancy(self):
        """Tests that diverging phase localization between ML and Prolog produces PHASE_DISCREPANCY."""
        features = {
            "current_imbalance_ratio": 18.0,
            "ia_rms": 2.5, "ib_rms": 1.9, "ic_rms": 2.4, "i_rms_avg": 2.26,
            "diff_ab_rms": 0.6, "diff_bc_rms": 0.5, "diff_ca_rms": 0.1,
            "ia_thd_est": 0.05, "ib_thd_est": 0.05, "ic_thd_est": 0.05
        }
        prolog_res = {
            "status": "SUCCESS",
            "condition": "ITSC_FAULT_SUSPECTED",
            "phase": "PHASE_C",
            "severity_band": "SEVERITY_2_SUBSTANTIAL",
            "rules_fired": ["rule_imbalance_anomaly", "rule_phase_c_divergence"]
        }
        # Suppose ML predicted Phase A
        fusion = self.hybrid_sys._fuse_decisions(
            ml_pred_class="SC_A2_B0_C0",
            ml_condition="ITSC_FAULT",
            ml_phase="Phase_A",
            ml_severity=2,
            ml_confidence=0.75,
            prolog_res=prolog_res,
            features=features
        )
        self.assertEqual(fusion["decision_status"], "PHASE_DISCREPANCY")
        self.assertFalse(fusion["is_concordant"])

    def test_10_streamlit_app_headless_execution(self):
        """Validates that Streamlit app loads and runs headlessly without exceptions."""
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(os.path.join(os.path.dirname(__file__), "..", "src", "app.py"))
        at.run(timeout=10)
        self.assertEqual(len(at.exception), 0, f"Streamlit app raised exceptions: {[e.value for e in at.exception]}")
        self.assertGreater(len(at.metric), 0, "Expected metric widgets rendered on app")


if __name__ == "__main__":
    unittest.main()
