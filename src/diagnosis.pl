/* =========================================================================
   IndusDiag-X: Explainable Diagnostic Knowledge Base (SWI-Prolog)
   =========================================================================
   This knowledge base defines transparent, physically grounded rules
   for induction motor inter-turn short-circuit (ITSC) fault detection.

   Rules evaluate actual continuous electrical features passed from Python:
     - ImbalanceRatio: Current imbalance percentage = (max|I_phase - I_avg| / I_avg) * 100
     - Ia_rms, Ib_rms, Ic_rms: Per-phase root-mean-square currents (Amperes)
     - I_avg: Mean of phase RMS currents
     - Diff_AB, Diff_BC, Diff_CA: Absolute RMS pairwise differences
     - THD_max: Maximum estimated total harmonic distortion across phases

   Standard / Baseline Justifications:
     - NEMA MG-1 / IEEE Std 141 (Red Book): General 3-phase standards strictly specify
       voltage unbalance limits (< 1% to 2% max), and note that even a 2-3% voltage unbalance
       can induce a 10-15% or higher phase current unbalance in induction motors.
     - For steady-state unloaded operation with balanced supply, normal motor current
       unbalance is typically below 5.0%. Imbalance > 5.5% is treated here as an
       empirical/data-derived threshold indicative of stator winding asymmetry.
     - Severity bands (Moderate <= 12%, Substantial 12-20%, Critical > 20%) are
       provisional empirical thresholds derived from the 10%-40% ITSC dataset distributions.
   ========================================================================= */

:- dynamic diagnostic_fact/2.

/* -------------------------------------------------------------------------
   Top-level diagnostic query
   diagnose(ImbalanceRatio, Ia_rms, Ib_rms, Ic_rms, I_avg, Diff_AB, Diff_BC, Diff_CA, THD_max,
            Condition, FaultPhase, SeverityBand, RulesFired)
   ------------------------------------------------------------------------- */
diagnose(Imbalance, Ia, Ib, Ic, Iavg, DiffAB, DiffBC, DiffCA, THD,
         Condition, Phase, Severity, Rules) :-
    % Validate that critical electrical inputs are non-negative numbers
    validate_inputs(Imbalance, Ia, Ib, Ic, Iavg),
    evaluate_condition(Imbalance, Ia, Ib, Ic, Iavg, Condition, R1),
    evaluate_phase(Condition, Ia, Ib, Ic, DiffAB, DiffBC, DiffCA, Phase, R2),
    evaluate_severity(Condition, Imbalance, Severity, R3),
    evaluate_harmonics(THD, R4),
    flatten([R1, R2, R3, R4], Rules).

/* Input validation */
validate_inputs(Imbalance, Ia, Ib, Ic, Iavg) :-
    number(Imbalance), Imbalance >= 0,
    number(Ia), Ia > 0,
    number(Ib), Ib > 0,
    number(Ic), Ic > 0,
    number(Iavg), Iavg > 0.

/* -------------------------------------------------------------------------
   1. Condition Evaluation (Healthy vs Abnormal Imbalance)
   ------------------------------------------------------------------------- */
% Rule 1: Normal balanced baseline (IEEE/NEMA threshold < 5.5% imbalance)
evaluate_condition(Imbalance, _Ia, _Ib, _Ic, _Iavg, 'HEALTHY', [rule_balanced_healthy]) :-
    Imbalance =< 5.5, !.

% Rule 2: Elevated current imbalance indicative of stator winding asymmetry
evaluate_condition(Imbalance, _Ia, _Ib, _Ic, _Iavg, 'ITSC_FAULT_SUSPECTED', [rule_imbalance_anomaly]) :-
    Imbalance > 5.5, !.

% Fallback
evaluate_condition(_Imbalance, _Ia, _Ib, _Ic, _Iavg, 'INCONCLUSIVE', [rule_condition_inconclusive]).

/* -------------------------------------------------------------------------
   2. Phase Evidence Evaluation
   Identifies which phase exhibits abnormal relative elevation or depression.
   ------------------------------------------------------------------------- */
evaluate_phase('HEALTHY', _Ia, _Ib, _Ic, _DiffAB, _DiffBC, _DiffCA, 'NONE', [rule_phase_balanced]) :- !.

% In ITSC, winding asymmetry causes distinctive pairwise current divergence.
% When Phase A has shorted turns, Ia and Ib are significantly higher than Ic (DiffCA and DiffBC elevated).
evaluate_phase('ITSC_FAULT_SUSPECTED', Ia, Ib, Ic, _DiffAB, DiffBC, DiffCA, 'PHASE_A', [rule_phase_a_divergence]) :-
    Ia >= Ic,
    Ib >= Ic,
    DiffCA > 0.25,
    DiffBC > 0.25, !.

% When Phase B has shorted turns, Ib and Ic are elevated while Ia remains lower (DiffAB and DiffCA elevated).
evaluate_phase('ITSC_FAULT_SUSPECTED', Ia, Ib, Ic, DiffAB, _DiffBC, DiffCA, 'PHASE_B', [rule_phase_b_divergence]) :-
    Ib >= Ia,
    Ic >= Ia,
    DiffAB > 0.25,
    DiffCA > 0.25, !.

% When Phase C has shorted turns, Ia and Ic are elevated while Ib remains lower (DiffAB and DiffBC elevated).
evaluate_phase('ITSC_FAULT_SUSPECTED', Ia, Ib, Ic, DiffAB, DiffBC, _DiffCA, 'PHASE_C', [rule_phase_c_divergence]) :-
    Ia >= Ib,
    Ic >= Ib,
    DiffAB > 0.25,
    DiffBC > 0.25, !.

% If no specific phase pattern reaches the discrimination threshold
evaluate_phase('ITSC_FAULT_SUSPECTED', _Ia, _Ib, _Ic, _DiffAB, _DiffBC, _DiffCA, 'UNRESOLVED_PHASE', [rule_phase_unresolved]) :- !.

evaluate_phase(_Other, _Ia, _Ib, _Ic, _DiffAB, _DiffBC, _DiffCA, 'NONE', [rule_phase_none]).

/* -------------------------------------------------------------------------
   3. Severity Band Evaluation
   Classifies severity based on percentage current imbalance.
   ------------------------------------------------------------------------- */
evaluate_severity('HEALTHY', _Imbalance, 'SEVERITY_0_NORMAL', [rule_severity_zero]) :- !.

evaluate_severity('ITSC_FAULT_SUSPECTED', Imbalance, 'SEVERITY_1_MODERATE', [rule_severity_moderate]) :-
    Imbalance =< 12.0, !.

evaluate_severity('ITSC_FAULT_SUSPECTED', Imbalance, 'SEVERITY_2_SUBSTANTIAL', [rule_severity_substantial]) :-
    Imbalance > 12.0,
    Imbalance =< 20.0, !.

evaluate_severity('ITSC_FAULT_SUSPECTED', Imbalance, 'SEVERITY_3_4_CRITICAL', [rule_severity_critical]) :-
    Imbalance > 20.0, !.

evaluate_severity(_Other, _Imbalance, 'SEVERITY_UNKNOWN', [rule_severity_unknown]).

/* -------------------------------------------------------------------------
   4. Harmonic Distortion Check
   High harmonic distortion (> 0.25 ratio) provides auxiliary confirmation of distortion.
   ------------------------------------------------------------------------- */
evaluate_harmonics(THD, [rule_thd_elevated]) :-
    number(THD),
    THD > 0.25, !.

evaluate_harmonics(_THD, [rule_thd_normal]).
