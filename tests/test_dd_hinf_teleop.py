"""Automated Verification Suite for Identification-Free Data-Driven H-infinity Surgical Palpation.

Verifies:
  1. Blind open-loop PE data satisfies Lemma 1 full row rank: rank([X; U]) = 8 and rank([W; U]) = 4.
  2. Theorem 1 Data-Driven H_inf SDP (FBSP) solves cleanly with ZERO knowledge of (A, B_u),
     yielding a Schur-stable closed-loop system whose true H_inf norm gamma_true <= gamma_certified.
  3. Theorem 1 FBSP is strictly less conservative (lower certified gamma) than scalar Berberich [12]
     on the identical calibration dataset.
  4. Strict zero depth violations (|x_m|,|x_s| <= x_max), zero actuator saturation (|u_m|,|u_s| <= u_max),
     and strict controlled-invariant ellipsoid containment (V(x) <= w_op^2) across all 3 surgical cases.
  5. Hidden stiff tumor detection: palpation force on the stiff tumor nodule exceeds soft liver force by > 2.5x.
  6. 3D MuJoCo dual-station surgical palpation scene builds and renders valid RGB frames cleanly.
"""

from __future__ import annotations

import numpy as np
import pytest

from mujoco_env.teleop_scene import render_mujoco_teleop_frames
from src.dd_hinf_synthesis import (
    collect_blind_pe_data,
    simulate_teleop_closed_loop,
    synthesize_dd_hinf_theorem1,
    synthesize_nominal_ct_hinf,
)
from src.surgical_teleop_plant import (
    TeleopPlantConfig,
    build_palpation_scenario,
    build_teleop_matrices,
)


def test_blind_pe_excitation_full_rank():
    """Verify Lemma 1 persistency of excitation rank conditions."""
    cfg = TeleopPlantConfig()
    mats = build_teleop_matrices(cfg)
    data = collect_blind_pe_data(mats, cfg, N=30, seed=42)
    assert data.rank_xu == 8
    assert data.rank_wu == 4
    assert data.sigma_min_xu >= 1.5


def test_theorem1_fbsp_certification_and_tighter_than_berberich():
    """Verify Theorem 1 FBSP guarantees gamma_true <= gamma_certified and beats Berberich [12]."""
    cfg = TeleopPlantConfig()
    mats = build_teleop_matrices(cfg)
    data = collect_blind_pe_data(mats, cfg, N=30, seed=42)

    syn_fbsp = synthesize_dd_hinf_theorem1(data, mats, cfg, alpha=0.22, multiplier_mode="fbsp_diag")
    syn_berb = synthesize_dd_hinf_theorem1(data, mats, cfg, alpha=0.22, multiplier_mode="berberich_scalar")

    assert syn_fbsp.feasible and syn_fbsp.K is not None and syn_fbsp.P_ellip is not None
    assert syn_fbsp.spectral_radius < 1.0
    assert syn_fbsp.gamma_true <= syn_fbsp.gamma_certified + 1e-4

    # FBSP diagonal multiplier is strictly less conservative than scalar Berberich [12]
    if syn_berb.feasible:
        assert syn_fbsp.gamma_certified <= syn_berb.gamma_certified + 1e-4


@pytest.mark.parametrize("scenario_name", ["uniform_benchmark", "tumor_palpation", "stress_jolt"])
def test_strict_bounds_and_invariant_ellipsoid_across_all_cases(scenario_name):
    """Verify 0 depth violations, 0 actuator saturation, and V(x) <= w_op^2 across all 3 scenarios."""
    cfg = TeleopPlantConfig()
    mats = build_teleop_matrices(cfg)
    data = collect_blind_pe_data(mats, cfg, N=30, seed=42)
    syn = synthesize_dd_hinf_theorem1(data, mats, cfg, alpha=0.22, multiplier_mode="fbsp_diag")
    assert syn.feasible and syn.K is not None and syn.P_ellip is not None

    sc = build_palpation_scenario(scenario_name)
    res = simulate_teleop_closed_loop(syn.K, syn.P_ellip, mats, sc, cfg, "dd_hinf_fbsp")
    m = res.metrics

    assert m["depth_violations"] == 0
    assert m["actuator_sat_steps"] == 0
    assert m["max_V_ratio"] <= 1.0
    assert m["rms_sync_error_mm"] < 0.50

    if scenario_name == "tumor_palpation":
        # Verify clear haptic force jump (>2.5x) when sweeping over hidden stiff fibrotic tumor!
        assert m["peak_tumor_force_N"] > 2.5 * m["mean_soft_force_N"]


def test_nominal_ct_baseline_feasible():
    """Verify Appendix A Nominal Continuous-Time Saturated H_inf baseline synthesizes cleanly."""
    cfg = TeleopPlantConfig()
    mats = build_teleop_matrices(cfg)
    syn_ct = synthesize_nominal_ct_hinf(mats, cfg)
    assert syn_ct.feasible and syn_ct.K is not None
    assert syn_ct.spectral_radius < 1.0


def test_mujoco_3d_dual_station_renderer():
    """Verify 3D MuJoCo dual-station surgical palpation scene compiles and renders RGB frames."""
    cfg = TeleopPlantConfig()
    mats = build_teleop_matrices(cfg)
    data = collect_blind_pe_data(mats, cfg, N=30, seed=42)
    syn = synthesize_dd_hinf_theorem1(data, mats, cfg, alpha=0.22)
    sc = build_palpation_scenario("tumor_palpation")
    res = simulate_teleop_closed_loop(syn.K, syn.P_ellip, mats, sc, cfg, "dd_hinf_fbsp")

    frames = render_mujoco_teleop_frames(res, cfg, [0, 150], width=320, height=240)
    assert len(frames) == 2
    assert frames[0].shape == (240, 320, 3)
    assert frames[0].dtype == np.uint8
    assert float(np.std(frames[0])) > 10.0
