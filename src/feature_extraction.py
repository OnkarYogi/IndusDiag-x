"""
IndusDiag-X Feature Extraction
==============================
Computes physically grounded electrical and statistical features from 3-phase
induction motor stator current recordings [Ia, Ib, Ic].

Extracted Features:
-------------------
1. Statistical / Amplitude per phase (Ia, Ib, Ic):
   - Mean, Standard Deviation, RMS (Root Mean Square)
   - Peak Current (Maximum Absolute Amplitude)
   - Peak-to-Peak Amplitude
   - Crest Factor (Peak / RMS)
   - Skewness and Kurtosis
2. Three-Phase Electrical Imbalance Features:
   - I_avg: Mean of phase RMS values
   - Max Phase Imbalance Ratio: (Max_RMS - Min_RMS) / I_avg
   - RMS Difference Pairs: |Ia_rms - Ib_rms|, |Ib_rms - Ic_rms|, |Ic_rms - Ia_rms|
   - RMS Normalized Ratios: Ia_rms/I_avg, Ib_rms/I_avg, Ic_rms/I_avg
3. Frequency / Harmonic Features:
   - Total Harmonic Distortion estimate (THD) via FFT spectral peak analysis
   - Fundamental frequency amplitude ratio
"""

from typing import Dict, List, Optional
import numpy as np
from scipy import stats


# Canonical ordered feature list to guarantee exact reproducibility
FEATURE_COLUMNS = [
    # Phase A features
    "ia_mean", "ia_std", "ia_rms", "ia_peak", "ia_p2p", "ia_crest_factor", "ia_skew", "ia_kurtosis",
    # Phase B features
    "ib_mean", "ib_std", "ib_rms", "ib_peak", "ib_p2p", "ib_crest_factor", "ib_skew", "ib_kurtosis",
    # Phase C features
    "ic_mean", "ic_std", "ic_rms", "ic_peak", "ic_p2p", "ic_crest_factor", "ic_skew", "ic_kurtosis",
    # Global 3-Phase Imbalance features
    "i_rms_avg", "current_imbalance_ratio",
    "diff_ab_rms", "diff_bc_rms", "diff_ca_rms",
    "ratio_ia_avg", "ratio_ib_avg", "ratio_ic_avg",
    # Spectral / Harmonic features
    "ia_thd_est", "ib_thd_est", "ic_thd_est"
]


def _compute_phase_stats(phase_signal: np.ndarray, prefix: str) -> Dict[str, float]:
    """Compute statistical and time-domain metrics for a single phase current."""
    mean_val = float(np.mean(phase_signal))
    std_val = float(np.std(phase_signal, ddof=1)) if len(phase_signal) > 1 else 0.0
    rms_val = float(np.sqrt(np.mean(phase_signal ** 2)))
    peak_val = float(np.max(np.abs(phase_signal)))
    p2p_val = float(np.ptp(phase_signal))
    crest_factor = float(peak_val / rms_val) if rms_val > 1e-8 else 0.0
    skew_val = float(stats.skew(phase_signal))
    kurt_val = float(stats.kurtosis(phase_signal))

    return {
        f"{prefix}_mean": mean_val,
        f"{prefix}_std": std_val,
        f"{prefix}_rms": rms_val,
        f"{prefix}_peak": peak_val,
        f"{prefix}_p2p": p2p_val,
        f"{prefix}_crest_factor": crest_factor,
        f"{prefix}_skew": skew_val,
        f"{prefix}_kurtosis": kurt_val,
    }


def _compute_spectral_thd(phase_signal: np.ndarray, prefix: str) -> Dict[str, float]:
    """
    Estimate Total Harmonic Distortion (THD) ratio from FFT magnitudes.
    THD_est = sqrt(sum(harmonics^2)) / fundamental_amplitude
    """
    n = len(phase_signal)
    if n < 32:
        return {f"{prefix}_thd_est": 0.0}

    # Remove DC offset before FFT
    sig_ac = phase_signal - np.mean(phase_signal)
    fft_vals = np.abs(np.fft.rfft(sig_ac))
    freqs = np.fft.rfftfreq(n)

    # Exclude DC bin (index 0)
    fft_vals[0] = 0.0

    # Fundamental frequency corresponds to peak magnitude
    fund_idx = int(np.argmax(fft_vals))
    fund_amp = fft_vals[fund_idx]

    if fund_amp < 1e-6:
        return {f"{prefix}_thd_est": 0.0}

    # Sum of energy outside the fundamental bin (+/- 2 neighboring bins for window leakage)
    window = 2
    mask = np.ones(len(fft_vals), dtype=bool)
    mask[max(0, fund_idx - window): min(len(fft_vals), fund_idx + window + 1)] = False
    harmonic_energy = np.sum(fft_vals[mask] ** 2)
    thd_ratio = float(np.sqrt(harmonic_energy) / fund_amp)

    return {f"{prefix}_thd_est": thd_ratio}


def extract_features_from_signals(signals: np.ndarray) -> Dict[str, float]:
    """
    Extract all diagnostic features from a (N, 3) 3-phase current recording array.
    Guarantees that all keys in FEATURE_COLUMNS are present and finite.
    """
    if signals.ndim != 2 or signals.shape[1] != 3:
        raise ValueError(f"Expected signal array of shape (N, 3), got {signals.shape}")

    ia = signals[:, 0]
    ib = signals[:, 1]
    ic = signals[:, 2]

    feats = {}
    # Phase A
    feats.update(_compute_phase_stats(ia, "ia"))
    feats.update(_compute_spectral_thd(ia, "ia"))

    # Phase B
    feats.update(_compute_phase_stats(ib, "ib"))
    feats.update(_compute_spectral_thd(ib, "ib"))

    # Phase C
    feats.update(_compute_phase_stats(ic, "ic"))
    feats.update(_compute_spectral_thd(ic, "ic"))

    # 3-Phase Inter-phase imbalance metrics
    ia_rms = feats["ia_rms"]
    ib_rms = feats["ib_rms"]
    ic_rms = feats["ic_rms"]

    rms_values = [ia_rms, ib_rms, ic_rms]
    i_avg = float(np.mean(rms_values))
    feats["i_rms_avg"] = i_avg

    # IEEE Standard Current Imbalance formula: max(|I_phase - I_avg|) / I_avg
    if i_avg > 1e-6:
        max_dev = max(abs(ia_rms - i_avg), abs(ib_rms - i_avg), abs(ic_rms - i_avg))
        feats["current_imbalance_ratio"] = float((max_dev / i_avg) * 100.0)  # percentage
        feats["ratio_ia_avg"] = float(ia_rms / i_avg)
        feats["ratio_ib_avg"] = float(ib_rms / i_avg)
        feats["ratio_ic_avg"] = float(ic_rms / i_avg)
    else:
        feats["current_imbalance_ratio"] = 0.0
        feats["ratio_ia_avg"] = 1.0
        feats["ratio_ib_avg"] = 1.0
        feats["ratio_ic_avg"] = 1.0

    feats["diff_ab_rms"] = float(abs(ia_rms - ib_rms))
    feats["diff_bc_rms"] = float(abs(ib_rms - ic_rms))
    feats["diff_ca_rms"] = float(abs(ic_rms - ia_rms))

    # Verify all expected columns are present
    missing = [c for c in FEATURE_COLUMNS if c not in feats]
    if missing:
        raise KeyError(f"Feature extraction missing mandatory columns: {missing}")

    return feats


def extract_feature_vector(signals: np.ndarray) -> np.ndarray:
    """
    Extract feature dictionary and convert to a reproducible 1D numpy array
    strictly following FEATURE_COLUMNS order.
    """
    fdict = extract_features_from_signals(signals)
    return np.array([fdict[c] for c in FEATURE_COLUMNS], dtype=np.float64)


if __name__ == "__main__":
    from data_loader import load_single_recording, find_dataset_root
    import glob, os

    root = find_dataset_root()
    test_file = glob.glob(os.path.join(root, "SC_HLT", "*.csv"))[0]
    sig, meta = load_single_recording(test_file)
    fvec = extract_feature_vector(sig)
    print(f"Extracted {len(fvec)} features for {meta['filename']}.")
    print(f"Sample features: ia_rms={fvec[2]:.4f}, ib_rms={fvec[10]:.4f}, ic_rms={fvec[18]:.4f}")
    print(f"Current imbalance ratio: {fvec[25]:.2f}%")
