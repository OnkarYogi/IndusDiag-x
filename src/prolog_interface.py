"""
IndusDiag-X Prolog Interface Module
===================================
Executes SWI-Prolog diagnostic queries via a secure, cross-platform subprocess call.
Handles path normalization, input sanitization, error reporting, and result parsing.
"""

import os
import shutil
import subprocess
import re
from typing import Dict, Any, List, Optional


def check_swipl_installed() -> bool:
    """Checks whether the swipl executable is present on PATH."""
    return shutil.which("swipl") is not None


def query_prolog_diagnostic(
    imbalance_ratio: float,
    ia_rms: float,
    ib_rms: float,
    ic_rms: float,
    i_avg: float,
    diff_ab: float,
    diff_bc: float,
    diff_ca: float,
    thd_max: float,
    pl_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Executes the Prolog diagnose predicate using real numerical features.
    
    Returns:
        Dict containing:
            - status: 'SUCCESS' or 'ERROR'
            - condition: e.g., 'HEALTHY', 'ITSC_FAULT_SUSPECTED'
            - phase: e.g., 'NONE', 'PHASE_A', 'PHASE_B', 'PHASE_C', 'UNRESOLVED_PHASE'
            - severity_band: e.g., 'SEVERITY_0_NORMAL', 'SEVERITY_1_MODERATE', etc.
            - rules_fired: List of rule atom strings
            - raw_output: String from stdout
            - error: Error message if failed
    """
    if not check_swipl_installed():
        return {
            "status": "ERROR",
            "condition": "UNAVAILABLE",
            "phase": "UNKNOWN",
            "severity_band": "UNKNOWN",
            "rules_fired": [],
            "raw_output": "",
            "error": "SWI-Prolog executable ('swipl') was not found on PATH. Please install SWI-Prolog."
        }

    if pl_path is None:
        # Default to src/diagnosis.pl relative to project root or current module
        curr_dir = os.path.dirname(os.path.abspath(__file__))
        pl_path = os.path.join(curr_dir, "diagnosis.pl")

    if not os.path.exists(pl_path):
        return {
            "status": "ERROR",
            "condition": "FILE_NOT_FOUND",
            "phase": "UNKNOWN",
            "severity_band": "UNKNOWN",
            "rules_fired": [],
            "raw_output": "",
            "error": f"Prolog knowledge base file not found at: {pl_path}"
        }

    # Normalize file path for SWI-Prolog (must use forward slashes on Windows)
    clean_pl_path = os.path.abspath(pl_path).replace("\\", "/")

    # Format numeric terms cleanly
    query_goal = (
        f"diagnose({imbalance_ratio:.4f}, {ia_rms:.4f}, {ib_rms:.4f}, {ic_rms:.4f}, "
        f"{i_avg:.4f}, {diff_ab:.4f}, {diff_bc:.4f}, {diff_ca:.4f}, {thd_max:.4f}, "
        f"Cond, Phase, Sev, Rules), "
        f"format('RESULT:Cond=~w;Phase=~w;Sev=~w;Rules=~w~n', [Cond, Phase, Sev, Rules]), "
        f"halt."
    )

    cmd = [
        "swipl",
        "-q",
        "-s", clean_pl_path,
        "-g", query_goal
    ]

    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10
        )
    except subprocess.TimeoutExpired:
        return {
            "status": "ERROR",
            "condition": "TIMEOUT",
            "phase": "UNKNOWN",
            "severity_band": "UNKNOWN",
            "rules_fired": [],
            "raw_output": "",
            "error": "Prolog inference timed out after 10 seconds."
        }
    except Exception as e:
        return {
            "status": "ERROR",
            "condition": "EXECUTION_ERROR",
            "phase": "UNKNOWN",
            "severity_band": "UNKNOWN",
            "rules_fired": [],
            "raw_output": "",
            "error": f"Failed to invoke swipl process: {e}"
        }

    if proc.returncode != 0:
        return {
            "status": "ERROR",
            "condition": "EXECUTION_ERROR",
            "phase": "UNKNOWN",
            "severity_band": "UNKNOWN",
            "rules_fired": [],
            "raw_output": proc.stdout,
            "error": f"Prolog exited with code {proc.returncode}. Stderr: {proc.stderr.strip()}"
        }

    stdout_text = proc.stdout.strip()
    match = re.search(r"RESULT:Cond=([^;]+);Phase=([^;]+);Sev=([^;]+);Rules=\[(.*)\]", stdout_text)

    if not match:
        return {
            "status": "ERROR",
            "condition": "PARSE_ERROR",
            "phase": "UNKNOWN",
            "severity_band": "UNKNOWN",
            "rules_fired": [],
            "raw_output": stdout_text,
            "error": f"Unable to parse structured diagnostic result from Prolog output: '{stdout_text}'"
        }

    cond_str = match.group(1).strip()
    phase_str = match.group(2).strip()
    sev_str = match.group(3).strip()
    rules_raw = match.group(4).strip()

    rules_list = [r.strip() for r in rules_raw.split(",") if r.strip()] if rules_raw else []

    return {
        "status": "SUCCESS",
        "condition": cond_str,
        "phase": phase_str,
        "severity_band": sev_str,
        "rules_fired": rules_list,
        "raw_output": stdout_text,
        "error": None
    }


if __name__ == "__main__":
    print(f"Checking swipl availability: {check_swipl_installed()}")
    res = query_prolog_diagnostic(
        imbalance_ratio=18.5,
        ia_rms=2.5,
        ib_rms=1.9,
        ic_rms=2.4,
        i_avg=2.26,
        diff_ab=0.6,
        diff_bc=0.5,
        diff_ca=0.1,
        thd_max=0.08
    )
    print("Prolog Diagnostic Result:")
    for k, v in res.items():
        print(f"  {k}: {v}")
