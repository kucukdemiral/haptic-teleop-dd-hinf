"""End-to-End Benchmark Runner for Identification-Free Data-Driven H-infinity Surgical Palpation.

Reproduces:
  - Case 1: Uniform Tissue Benchmark (DD-Hinf FBSP vs Berberich vs Nominal CT vs Unconstrained PD)
  - Case 2: Hero Haptic Surgical Palpation (Soft Parenchyma -> Hidden Stiff Tumor -> Jolt)
  - Case 3: Stiff-Tumor Impact Stress-Test, alpha Line-Search, N Convergence,
            10-Seed FBSP vs Berberich Repeatability, and u_max / w_op Bound Sweeps
  - Exports verified JSON metrics (results/teleop_metrics.json) and Blender 4.5 trajectory
    (results/blender_teleop_recording.json), generates 3 publication figures, and renders
    the reproducible 3D MuJoCo + Live Invariant Ellipsoid HUD GIF.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from src.dd_hinf_synthesis import (
    SynthesisResult,
    TeleopSimResult,
    build_unconstrained_lqr_baseline,
    build_unconstrained_pd_baseline,
    collect_blind_pe_data,
    compute_true_discrete_hinf,
    simulate_teleop_closed_loop,
    synthesize_dd_hinf_theorem1,
    synthesize_nominal_ct_hinf,
)
from src.surgical_teleop_plant import (
    TeleopPlantConfig,
    build_palpation_scenario,
    build_teleop_matrices,
    config_summary,
    showdown_plant_config,
)
from src.visualize import (
    plot_case1_benchmark,
    plot_case2_palpation,
    plot_case3_ablation,
    render_mujoco_teleop_hud_gif,
)


def _syn_dict(s: SynthesisResult) -> Dict[str, object]:
    return {
        "method": s.method,
        "feasible": s.feasible,
        "solver": s.solver,
        "solve_time_ms": round(s.solve_time_ms, 2),
        "alpha": s.alpha,
        "gamma_certified": round(s.gamma_certified, 4) if np.isfinite(s.gamma_certified) else None,
        "gamma_true": round(s.gamma_true, 4) if np.isfinite(s.gamma_true) else None,
        "gamma_gap_pct": round(s.gamma_gap_pct, 2) if np.isfinite(s.gamma_gap_pct) else None,
        "spectral_radius": round(s.spectral_radius, 4) if np.isfinite(s.spectral_radius) else None,
        "K": np.round(s.K, 4).tolist() if s.K is not None else None,
    }


def export_blender_recording(
    res_dd: TeleopSimResult,
    res_lqr: TeleopSimResult,
    syn_dd: SynthesisResult,
    cal_U: np.ndarray,
    cal_X: np.ndarray,
    cal_smin: float,
    lqr_eig: float,
    cfg: TeleopPlantConfig,
    out_path: Path,
) -> None:
    """Export complete 2-Act Side-by-Side Showdown physics trajectory for Blender 4.5 HD video.

    Act 1 (cal_*): N=30 blind open-loop PE excitation samples (A=?, B_u=?, |U| <= u_max).
    Act 2 (dd_* vs lqr_*): Synchronized head-to-head stress showdown on identical liver bed,
      hidden stiff tumor (5.5x stiffness jump), respiratory cough heave, +/-3.5 N motor limit,
      and 15.0 mm hard organ perforation depth floor.
    """
    P_inv = np.linalg.inv(syn_dd.P_ellip)
    cov2d = (P_inv[np.ix_([2, 4], [2, 4])] * (cfg.w_op_max ** 2) * 100.0).tolist()
    lqr_xs_mm = res_lqr.x[:, 4] * 10.0
    lqr_sat_mask = np.any(np.abs(res_lqr.u_cmd) > cfg.u_max_n + 1e-6, axis=1)
    lqr_perf_mask = lqr_xs_mm > cfg.x_max_cm * 10.0 + 1e-6

    payload = {
        "mode": "two_act_side_by_side_showdown",
        "dt": cfg.dt,
        "x_max_mm": cfg.x_max_cm * 10.0,
        "u_max_N": cfg.u_max_n,
        "w_op_max_N": cfg.w_op_max,
        "w_cal_max_N": cfg.w_cal_max,
        "gamma_certified": round(syn_dd.gamma_certified, 4),
        "gamma_true": round(syn_dd.gamma_true, 4),
        "dd_solve_ms": round(syn_dd.solve_time_ms, 1),
        "dd_eig": round(syn_dd.spectral_radius, 4),
        "lqr_eig": round(lqr_eig, 4),
        "cal_N": int(cal_U.shape[1]),
        "cal_smin": round(cal_smin, 2),
        "ellip_cov2d_mm2": cov2d,
        # Act 1: Blind pre-contact PE calibration (N=30 samples = 3.0 s)
        "cal_U": np.round(cal_U, 4).tolist(),
        "cal_X_mm": np.round(cal_X[[2, 4], :] * 10.0, 4).tolist(),
        # Act 2: Head-to-Head Showdown (18.0 s, 181 samples)
        "t": np.round(res_dd.t, 4).tolist(),
        "scan_mm": np.round(res_dd.scan_mm, 4).tolist(),
        "k_e_true": np.round(res_dd.k_e_true, 4).tolist(),
        "tumor_prob": np.round(res_dd.tumor_prob, 4).tolist(),
        "phases": res_dd.phases,
        # RIGHT organ bed: Proposed Theorem 1 DD-H_inf (NO PLANT MODEL)
        "xm_mm": np.round(res_dd.x[:, 2] * 10.0, 4).tolist(),
        "xs_mm": np.round(res_dd.x[:, 4] * 10.0, 4).tolist(),
        "u_m": np.round(res_dd.u[:, 0], 4).tolist(),
        "u_s": np.round(res_dd.u[:, 1], 4).tolist(),
        "u_cmd_s": np.round(res_dd.u_cmd[:, 1], 4).tolist(),
        "f_h": np.round(res_dd.f_h, 4).tolist(),
        "f_e": np.round(res_dd.f_e, 4).tolist(),
        "k_e_est": np.round(res_dd.k_e_est, 4).tolist(),
        "V_ratio": np.round(res_dd.V_ellip / (cfg.w_op_max ** 2), 4).tolist(),
        # LEFT organ bed: Classical Unconstrained LQR (EXACT PLANT MODEL, NO THEOREM 1 LMI)
        "lqr_xm_mm": np.round(res_lqr.x[:, 2] * 10.0, 4).tolist(),
        "lqr_xs_mm": np.round(lqr_xs_mm, 4).tolist(),
        "lqr_u_s": np.round(res_lqr.u[:, 1], 4).tolist(),
        "lqr_u_cmd_s": np.round(res_lqr.u_cmd[:, 1], 4).tolist(),
        "lqr_u_cmd_max": np.round(np.max(np.abs(res_lqr.u_cmd), axis=1), 4).tolist(),
        "lqr_f_e": np.round(res_lqr.f_e, 4).tolist(),
        "lqr_sat_mask": [bool(v) for v in lqr_sat_mask],
        "lqr_perf_mask": [bool(v) for v in lqr_perf_mask],
        "lqr_perf_cum": [int(v) for v in np.cumsum(lqr_perf_mask)],
        "lqr_sat_cum": [int(v) for v in np.cumsum(lqr_sat_mask)],
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")


def run_all(n_repeat: int = 10, skip_gif: bool = False) -> Dict[str, object]:
    root = Path(__file__).resolve().parents[1]
    media_dir = root / "media"
    results_dir = root / "results"
    media_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    cfg = TeleopPlantConfig()
    mats = build_teleop_matrices(cfg)

    print("1/6 Collecting blind pre-contact PE data (N=30 samples = 3.0 s) & synthesizing controllers...")
    cal_data = collect_blind_pe_data(mats, cfg, N=30, w_cal=cfg.w_cal_max, seed=42)
    print(f"   PE verified: rank([X;U])={cal_data.rank_xu}/8, rank([W;U])={cal_data.rank_wu}/4, smin={cal_data.sigma_min_xu:.2f}")

    # Line search over alpha (Algorithm 1 Step 3)
    alpha_grid = [0.06, 0.09, 0.12, 0.16, 0.20, 0.22, 0.26, 0.30]
    alpha_sweep: List[Dict[str, float]] = []
    best_syn: SynthesisResult | None = None
    for a in alpha_grid:
        s_a = synthesize_dd_hinf_theorem1(cal_data, mats, cfg, alpha=a, multiplier_mode="fbsp_diag")
        alpha_sweep.append({
            "alpha": a, "feasible": s_a.feasible,
            "gamma_certified": s_a.gamma_certified, "gamma_true": s_a.gamma_true,
        })
        if s_a.feasible and (best_syn is None or s_a.gamma_certified < best_syn.gamma_certified):
            best_syn = s_a
    assert best_syn is not None, "Theorem 1 SDP must be feasible"
    alpha_opt = best_syn.alpha
    print(f"   Optimal alpha* = {alpha_opt:.2f} -> DD-Hinf FBSP: gamma_cert={best_syn.gamma_certified:.3f}, "
          f"gamma_true={best_syn.gamma_true:.3f} (+{best_syn.gamma_gap_pct:.1f}%), eig={best_syn.spectral_radius:.3f}")

    syn_berb = synthesize_dd_hinf_theorem1(cal_data, mats, cfg, alpha=alpha_opt, multiplier_mode="berberich_scalar")
    syn_ct = synthesize_nominal_ct_hinf(mats, cfg)
    K_pd = build_unconstrained_pd_baseline()
    print(f"   Berberich [12]  : feas={syn_berb.feasible}, gamma_cert={syn_berb.gamma_certified:.3f}, gap=+{syn_berb.gamma_gap_pct:.1f}%")
    print(f"   Nominal CT Hinf : feas={syn_ct.feasible}, gamma_cert={syn_ct.gamma_certified:.3f}, gamma_true={syn_ct.gamma_true:.3f}")

    # Sample-size N convergence curve (Paper Fig. 1 left counterpart)
    print("\n2/6 Evaluating sample-size N convergence curve...")
    n_sweep: List[Dict[str, float]] = []
    for n_s in [12, 16, 20, 24, 30, 36]:
        d_n = collect_blind_pe_data(mats, cfg, N=n_s, w_cal=cfg.w_cal_max, seed=42, min_smin=1.3)
        s_n = synthesize_dd_hinf_theorem1(d_n, mats, cfg, alpha=alpha_opt, multiplier_mode="fbsp_diag")
        n_sweep.append({
            "N": n_s, "feasible": s_n.feasible,
            "gamma_certified": s_n.gamma_certified, "gamma_true": s_n.gamma_true,
            "gamma_gap_pct": s_n.gamma_gap_pct,
        })
        if s_n.feasible:
            print(f"   N={n_s:2d}: gamma_cert={s_n.gamma_certified:.3f}, gap=+{s_n.gamma_gap_pct:.1f}%")

    # Run all 3 surgical scenarios across all 4 controllers
    print("\n3/6 Running 3 surgical palpation case studies across 4 controllers...")
    cases_out: Dict[str, Dict[str, TeleopSimResult]] = {}
    for sc_name in ("uniform_benchmark", "tumor_palpation", "stress_jolt"):
        sc = build_palpation_scenario(sc_name)
        cases_out[sc_name] = {}
        print(f"   === {sc.title} ===")
        for cname, K_use, P_use in [
            ("dd_hinf_fbsp", best_syn.K, best_syn.P_ellip),
            ("berberich_dd_hinf", syn_berb.K, syn_berb.P_ellip),
            ("nominal_ct_hinf", syn_ct.K, syn_ct.P_ellip),
            ("unconstrained_pd", K_pd, None),
        ]:
            if K_use is None:
                continue
            r = simulate_teleop_closed_loop(K_use, P_use, mats, sc, cfg, cname)
            cases_out[sc_name][cname] = r
            m = r.metrics
            print(f"     {cname:18s} | MaxDepth={max(m['max_master_depth_mm'], m['max_slave_depth_mm']):5.2f}mm (viol={m['depth_violations']}) "
                  f"| SyncRMS={m['rms_sync_error_mm']:.2f}mm | F_err={m['rms_force_error_N']:.3f}N "
                  f"| MaxU={m['max_u_cmd_N']:5.1f}N (sat={m['actuator_sat_steps']}) | V/w2={m['max_V_ratio']:.2f}")

    # 10-Seed Repeatability: Proposed FBSP vs Berberich et al. [12] (Paper Case Study 2 / Table 2)
    print(f"\n4/6 Running {n_repeat}-seed blind calibration repeatability (FBSP vs Berberich [12])...")
    sc_uni = build_palpation_scenario("uniform_benchmark")
    fbsp_gaps, berb_gaps, fbsp_certs, berb_certs = [], [], [], []
    fbsp_feas, berb_feas = 0, 0
    repeat_runs: List[TeleopSimResult] = []
    for i in range(n_repeat):
        d_i = collect_blind_pe_data(mats, cfg, N=30, w_cal=cfg.w_cal_max, seed=300 + i, min_smin=1.6)
        sf = synthesize_dd_hinf_theorem1(d_i, mats, cfg, alpha=alpha_opt, multiplier_mode="fbsp_diag")
        sb = synthesize_dd_hinf_theorem1(d_i, mats, cfg, alpha=alpha_opt, multiplier_mode="berberich_scalar")
        if sf.feasible and sf.K is not None:
            fbsp_feas += 1
            fbsp_gaps.append(sf.gamma_gap_pct)
            fbsp_certs.append(sf.gamma_certified)
            repeat_runs.append(simulate_teleop_closed_loop(sf.K, sf.P_ellip, mats, sc_uni, cfg, f"dd_seed_{i}"))
        else:
            fbsp_gaps.append(0.0); fbsp_certs.append(0.0)
        if sb.feasible:
            berb_feas += 1
            berb_gaps.append(sb.gamma_gap_pct)
            berb_certs.append(sb.gamma_certified)
        else:
            berb_gaps.append(0.0); berb_certs.append(0.0)

    mean_fbsp = float(np.mean([g for g in fbsp_gaps if g > 0]))
    mean_berb = float(np.mean([g for g in berb_gaps if g > 0]))
    rel_improv = (mean_berb - mean_fbsp) / max(mean_berb, 1e-9) * 100.0
    print(f"   FBSP feasible: {fbsp_feas}/{n_repeat} (mean gap={mean_fbsp:.2f}%) | "
          f"Berberich feasible: {berb_feas}/{n_repeat} (mean gap={mean_berb:.2f}%) | "
          f"FBSP tighter by -{rel_improv:.1f}%!")

    repeat_stats = {
        "n_trials": n_repeat,
        "fbsp_feasible": fbsp_feas,
        "berberich_feasible": berb_feas,
        "fbsp_mean_gap_pct": round(mean_fbsp, 2),
        "berberich_mean_gap_pct": round(mean_berb, 2),
        "fbsp_gap_reduction_pct": round(rel_improv, 2),
        "fbsp_gaps_pct": [round(float(x), 2) for x in fbsp_gaps],
        "berberich_gaps_pct": [round(float(x), 2) for x in berb_gaps],
        "fbsp_gamma_cert": [round(float(x), 4) for x in fbsp_certs],
        "berberich_gamma_cert": [round(float(x), 4) for x in berb_certs],
        "repeat_depth_violations": int(sum(r.metrics["depth_violations"] for r in repeat_runs)),
        "repeat_sat_steps": int(sum(r.metrics["actuator_sat_steps"] for r in repeat_runs)),
    }

    # Actuator bound u_max sweep (Paper Fig. 6 counterpart)
    print("\n5/6 Running actuator limit sweep (u_max in {10, 15, 22} N) & exporting figures...")
    sc_palp = build_palpation_scenario("tumor_palpation")
    u_sweep_runs: Dict[float, TeleopSimResult] = {}
    u_sweep_metrics: Dict[str, Dict[str, float]] = {}
    for um in (10.0, 15.0, 22.0):
        s_u = synthesize_dd_hinf_theorem1(cal_data, mats, cfg, alpha=alpha_opt, u_max=um, multiplier_mode="fbsp_diag")
        if s_u.feasible and s_u.K is not None:
            r_u = simulate_teleop_closed_loop(s_u.K, s_u.P_ellip, mats, sc_palp, cfg, f"u_max_{um:.0f}", u_max=um)
            u_sweep_runs[um] = r_u
            u_sweep_metrics[f"{um:.0f}N"] = r_u.metrics

    # Head-to-Head High-Stress Showdown (Phantom-class +/-3.5 N motor ceiling, 15.0 mm depth floor)
    print("\n5b/6 Running Head-to-Head Stress Showdown (Classical LQR vs Theorem 1 DD-Hinf)...")
    cfg_sd = showdown_plant_config()
    mats_sd = build_teleop_matrices(cfg_sd)
    cal_sd = collect_blind_pe_data(mats_sd, cfg_sd, N=30, w_cal=cfg_sd.w_cal_max, seed=42, min_smin=99.0)
    syn_sd_dd = synthesize_dd_hinf_theorem1(cal_sd, mats_sd, cfg_sd, alpha=0.08, multiplier_mode="fbsp_diag")
    syn_sd_berb = synthesize_dd_hinf_theorem1(cal_sd, mats_sd, cfg_sd, alpha=0.08, multiplier_mode="berberich_scalar")
    assert syn_sd_dd.feasible and syn_sd_dd.K is not None and syn_sd_dd.P_ellip is not None
    K_lqr_sd = build_unconstrained_lqr_baseline(mats_sd)
    _, eig_lqr_sd = compute_true_discrete_hinf(mats_sd, K_lqr_sd)
    sc_sd = build_palpation_scenario("showdown_stress")
    res_sd_dd = simulate_teleop_closed_loop(syn_sd_dd.K, syn_sd_dd.P_ellip, mats_sd, sc_sd, cfg_sd, "dd_hinf_fbsp")
    res_sd_lqr = simulate_teleop_closed_loop(K_lqr_sd, None, mats_sd, sc_sd, cfg_sd, "unconstrained_lqr")
    print(f"   Showdown DD-Hinf  | MaxDepth={res_sd_dd.metrics['max_slave_depth_mm']:5.2f}mm (viol={res_sd_dd.metrics['depth_violations']}) "
          f"| MaxU={res_sd_dd.metrics['max_u_cmd_N']:4.2f}N (sat={res_sd_dd.metrics['actuator_sat_steps']}) "
          f"| V/w2={res_sd_dd.metrics['max_V_ratio']:.2f} | gamma_cert={syn_sd_dd.gamma_certified:.3f} (Berb={syn_sd_berb.gamma_certified:.3f})")
    print(f"   Showdown LQR      | MaxDepth={res_sd_lqr.metrics['max_slave_depth_mm']:5.2f}mm (viol={res_sd_lqr.metrics['depth_violations']}) "
          f"| MaxU={res_sd_lqr.metrics['max_u_cmd_N']:5.1f}N (sat={res_sd_lqr.metrics['actuator_sat_steps']}) "
          f"| eig(A+BuK)={eig_lqr_sd:.3f}")

    # Generate all 3 publication figures + 2-Act Side-by-Side Blender recording JSON
    plot_case1_benchmark(cases_out["uniform_benchmark"], cfg, media_dir / "teleop_case1_benchmark.png")
    plot_case2_palpation(
        cases_out["tumor_palpation"]["dd_hinf_fbsp"],
        cases_out["tumor_palpation"]["unconstrained_pd"],
        best_syn.P_ellip, cfg, media_dir / "teleop_case2_palpation.png",
    )
    plot_case3_ablation(
        alpha_sweep, n_sweep, repeat_stats, repeat_runs, u_sweep_runs, cfg,
        media_dir / "teleop_case3_ablation.png",
    )
    export_blender_recording(
        res_sd_dd, res_sd_lqr, syn_sd_dd, cal_sd.U, cal_sd.X, cal_sd.sigma_min_xu, eig_lqr_sd, cfg_sd,
        results_dir / "blender_teleop_recording.json",
    )

    if not skip_gif:
        print("6/6 Rendering 3D MuJoCo Dual-Station Surgical Palpation + Live Ellipsoid HUD GIF...")
        gif_path = media_dir / "surgical_teleop_mujoco_hud.gif"
        render_mujoco_teleop_hud_gif(
            cases_out["tumor_palpation"]["dd_hinf_fbsp"],
            best_syn.P_ellip, cfg, gif_path, stride=2, fps=12,
        )
        print(f"   Saved {gif_path.name} ({gif_path.stat().st_size / (1024 * 1024):.2f} MB)")

    payload = {
        "plant_config": config_summary(cfg),
        "calibration": {
            "N_samples": int(cal_data.X.shape[1]),
            "rank_xu": cal_data.rank_xu,
            "rank_wu": cal_data.rank_wu,
            "sigma_min_xu": round(cal_data.sigma_min_xu, 3),
        },
        "synthesis": {
            "dd_hinf_fbsp": _syn_dict(best_syn),
            "berberich_dd_hinf": _syn_dict(syn_berb),
            "nominal_ct_hinf": _syn_dict(syn_ct),
        },
        "alpha_sweep": alpha_sweep,
        "n_sweep": n_sweep,
        "cases": {
            sc_name: {k: v.metrics for k, v in bucket.items()}
            for sc_name, bucket in cases_out.items()
        },
        "repeatability_10seed": repeat_stats,
        "u_max_sweep": u_sweep_metrics,
        "showdown_stress": {
            "plant_config": config_summary(cfg_sd),
            "calibration_smin": round(cal_sd.sigma_min_xu, 3),
            "dd_hinf_fbsp_syn": _syn_dict(syn_sd_dd),
            "berberich_syn": _syn_dict(syn_sd_berb),
            "lqr_open_table_eig": round(eig_lqr_sd, 4),
            "dd_hinf_fbsp": res_sd_dd.metrics,
            "unconstrained_lqr": res_sd_lqr.metrics,
        },
    }
    out_json = results_dir / "teleop_metrics.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nExported verified metrics to {out_json}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Data-Driven H-inf surgical palpation benchmarks.")
    parser.add_argument("--repeat", type=int, default=10, help="Number of repeatability calibration trials.")
    parser.add_argument("--skip-gif", action="store_true", help="Skip 3D MuJoCo HUD GIF render.")
    args = parser.parse_args()
    run_all(n_repeat=args.repeat, skip_gif=args.skip_gif)


if __name__ == "__main__":
    main()
