"""
IndusDiag-X Data Loader
=======================
Discovers and loads 3-phase induction motor current recordings from the ITSC dataset.
Validates file integrity, column shapes, missing values, and metadata.
"""

import os
import re
import glob
from typing import List, Dict, Tuple, Optional
import pandas as pd
import numpy as np


# The 13 verified experimental condition categories in ITSC
CLASS_MAPPING = {
    "SC_HLT": {
        "condition": "HEALTHY",
        "phase": "None",
        "severity": 0,
        "description": "Healthy balanced baseline (0 shorted turns)"
    },
    "SC_A1_B0_C0": {
        "condition": "ITSC_FAULT",
        "phase": "Phase_A",
        "severity": 1,
        "description": "Phase A short circuit - Severity level 1"
    },
    "SC_A2_B0_C0": {
        "condition": "ITSC_FAULT",
        "phase": "Phase_A",
        "severity": 2,
        "description": "Phase A short circuit - Severity level 2"
    },
    "SC_A3_B0_C0": {
        "condition": "ITSC_FAULT",
        "phase": "Phase_A",
        "severity": 3,
        "description": "Phase A short circuit - Severity level 3"
    },
    "SC_A4_B0_C0": {
        "condition": "ITSC_FAULT",
        "phase": "Phase_A",
        "severity": 4,
        "description": "Phase A short circuit - Severity level 4"
    },
    "SC_A0_B1_C0": {
        "condition": "ITSC_FAULT",
        "phase": "Phase_B",
        "severity": 1,
        "description": "Phase B short circuit - Severity level 1"
    },
    "SC_A0_B2_C0": {
        "condition": "ITSC_FAULT",
        "phase": "Phase_B",
        "severity": 2,
        "description": "Phase B short circuit - Severity level 2"
    },
    "SC_A0_B3_C0": {
        "condition": "ITSC_FAULT",
        "phase": "Phase_B",
        "severity": 3,
        "description": "Phase B short circuit - Severity level 3"
    },
    "SC_A0_B4_C0": {
        "condition": "ITSC_FAULT",
        "phase": "Phase_B",
        "severity": 4,
        "description": "Phase B short circuit - Severity level 4"
    },
    "SC_A0_B0_C1": {
        "condition": "ITSC_FAULT",
        "phase": "Phase_C",
        "severity": 1,
        "description": "Phase C short circuit - Severity level 1"
    },
    "SC_A0_B0_C2": {
        "condition": "ITSC_FAULT",
        "phase": "Phase_C",
        "severity": 2,
        "description": "Phase C short circuit - Severity level 2"
    },
    "SC_A0_B0_C3": {
        "condition": "ITSC_FAULT",
        "phase": "Phase_C",
        "severity": 3,
        "description": "Phase C short circuit - Severity level 3"
    },
    "SC_A0_B0_C4": {
        "condition": "ITSC_FAULT",
        "phase": "Phase_C",
        "severity": 4,
        "description": "Phase C short circuit - Severity level 4"
    },
}


def find_dataset_root(search_dir: str = "dataset") -> str:
    """
    Search recursively for the directory containing the 'SC_HLT' subfolder or files.
    Returns the directory path that directly holds the class folders.
    """
    if not os.path.exists(search_dir):
        # Fallback to checking root or subdirectories
        if os.path.exists("Cropped_Signals_SF"):
            return "Cropped_Signals_SF"
        raise FileNotFoundError(f"Base search directory '{search_dir}' not found.")

    for root, dirs, _ in os.walk(search_dir):
        if "SC_HLT" in dirs:
            return root

    raise FileNotFoundError(
        f"Could not locate ITSC dataset folder containing 'SC_HLT' in '{search_dir}'."
    )


def load_single_recording(file_path: str) -> Tuple[np.ndarray, Dict[str, any]]:
    """
    Load a single 3-phase current CSV recording.
    The recording format has no header row and contains 3 columns [Ia, Ib, Ic].
    
    Returns:
        signals: np.ndarray of shape (N, 3) representing [Ia, Ib, Ic]
        metadata: Dict with filename, class_code, repetition, condition, phase, severity
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Recording file not found: {file_path}")

    filename = os.path.basename(file_path)
    # Parse class code and repetition
    # Filename format: SC_{CLASS}_{REP}.csv e.g. SC_HLT_001.csv or SC_A0_B0_C1_001.csv
    match = re.match(r"(SC_[A-Za-z0-9_]+)_(\d+)\.csv$", filename)
    if not match:
        # Fallback to parent directory as class code
        parent_dir = os.path.basename(os.path.dirname(file_path))
        class_code = parent_dir
        rep = 0
    else:
        class_code = match.group(1)
        rep = int(match.group(2))

    if class_code not in CLASS_MAPPING:
        # Attempt to map from folder if filename differed
        parent_dir = os.path.basename(os.path.dirname(file_path))
        if parent_dir in CLASS_MAPPING:
            class_code = parent_dir

    try:
        # header=None is critical because raw files have no header row
        df = pd.read_csv(file_path, header=None)
    except Exception as e:
        raise ValueError(f"Corrupted or unreadable CSV '{file_path}': {e}")

    if df.shape[1] != 3:
        raise ValueError(
            f"Expected exactly 3 current channels [Ia, Ib, Ic], but file '{file_path}' has {df.shape[1]} columns."
        )

    # Check for NaNs or Infinite values
    if df.isnull().values.any():
        raise ValueError(f"Recording '{file_path}' contains missing or NaN values.")

    signals = df.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(signals)):
        raise ValueError(f"Recording '{file_path}' contains non-finite numerical values.")

    meta = {
        "file_path": os.path.abspath(file_path),
        "filename": filename,
        "class_code": class_code,
        "repetition": rep,
        "condition": CLASS_MAPPING.get(class_code, {}).get("condition", "UNKNOWN"),
        "fault_phase": CLASS_MAPPING.get(class_code, {}).get("phase", "UNKNOWN"),
        "severity": CLASS_MAPPING.get(class_code, {}).get("severity", -1),
        "description": CLASS_MAPPING.get(class_code, {}).get("description", "Unknown class"),
        "samples": signals.shape[0],
    }

    return signals, meta


def load_entire_dataset(dataset_root: Optional[str] = None) -> List[Tuple[np.ndarray, Dict[str, any]]]:
    """
    Scans the dataset directory and loads all verified CSV recordings.
    Returns a list of tuples: (signals, metadata).
    """
    if dataset_root is None:
        dataset_root = find_dataset_root()

    pattern = os.path.join(dataset_root, "**", "SC_*.csv")
    csv_files = glob.glob(pattern, recursive=True)

    if not csv_files:
        raise FileNotFoundError(f"No recordings matching pattern '{pattern}' found.")

    recordings = []
    skipped = []

    for file_path in sorted(csv_files):
        # Skip macOS hidden metadata if any
        if "__MACOSX" in file_path or os.path.basename(file_path).startswith("._"):
            continue

        try:
            signals, meta = load_single_recording(file_path)
            recordings.append((signals, meta))
        except Exception as e:
            skipped.append((file_path, str(e)))

    if skipped:
        print(f"Warning: Skipped {len(skipped)} files due to loading errors:")
        for path, err in skipped:
            print(f"  {os.path.basename(path)}: {err}")

    return recordings


if __name__ == "__main__":
    print("Testing data loader...")
    root = find_dataset_root()
    print(f"Dataset root identified at: {root}")
    recs = load_entire_dataset(root)
    print(f"Successfully loaded {len(recs)} recordings.")
    first_sig, first_meta = recs[0]
    print(f"Sample 0: {first_meta['filename']} -> Shape {first_sig.shape}, Class: {first_meta['class_code']}")
