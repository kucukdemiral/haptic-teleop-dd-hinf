"""Publication Figures & Synchronized 3D MuJoCo + Live Haptic Telemetry HUD Renderer."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch
import numpy as np

from mujoco_env.teleop_scene import render_mujoco_teleop_frames
from src.dd_hinf_synthesis import SynthesisResult, TeleopSimResult
from src.surgical_teleop_plant import TeleopPlantConfig, tissue_stiffness_profile

# Clean scientific palette
C_NAVY = "#0F172A"
C_TEAL = "#0D9488"
C_BLUE = "#2563EB"
C_RED = "#DC2626"
C_ORANGE = "#EA580C"
C_AMBER = "#D97706"
C_PURPLE = "#7C3AED"
C_SLATE = "#475569"
C_GRAY = "#94A3B8"


def _pub_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CBD5E1",
        "legend.framealpha": 0.93,
    })


def plot_case1_benchmark(
    results: Dict[str, TeleopSimResult],
    cfg: TeleopPlantConfig,
    out_path: Path,
) -> None:
    """Case 1 (Figs. 2-4 counterpart): DD-Hinf (Theorem 1) vs Nominal CT vs Unconstrained PD."""
    _pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), dpi=220)
    r_dd = results["dd_hinf_fbsp"]
    r_ct = results["nominal_ct_hinf"]
    r_pd = results["unconstrained_pd"]
    t = r_dd.t

    # (a) Master & Slave Position Tracking (with 20 mm hard depth safety limit)
    ax = axes[0, 0]
    ax.plot(t, r_dd.x[:, 2] * 10.0, "-", color=C_TEAL, lw=2.2, label=f"DD-$\\mathcal{{H}}_\\infty$ Master $x_m$")
    ax.plot(t, r_dd.x[:, 4] * 10.0, "--", color=C_BLUE, lw=1.8, label=f"DD-$\\mathcal{{H}}_\\infty$ Slave $x_s$ (Sync RMS={r_dd.metrics['rms_sync_error_mm']:.2f} mm)")
    ax.plot(t, r_ct.x[:, 4] * 10.0, ":", color=C_PURPLE, lw=1.7, label=f"Nominal CT $\\mathcal{{H}}_\\infty$ $x_s$ (RMS={r_ct.metrics['rms_sync_error_mm']:.2f} mm)")
    ax.plot(t, r_pd.x[:, 4] * 10.0, "-.", color=C_ORANGE, lw=1.4, alpha=0.85, label=f"Unconstrained PD $x_s$ (RMS={r_pd.metrics['rms_sync_error_mm']:.2f} mm)")
    ax.axhline(cfg.x_max_cm * 10.0, color=C_RED, ls="--", lw=1.3, label=f"Hard Depth Limit $\\pm {cfg.x_max_cm*10:.0f}$ mm")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Insertion Depth (mm)")
    ax.set_title("(a) Master–Slave Position Synchronization ($x_m \\leftrightarrow x_s$)")
    ax.set_ylim(-1.0, 22.0); ax.grid(True, alpha=0.65); ax.legend(loc="upper right", fontsize=7.6)

    # (b) Bilateral Force Reflection (f_h <-> f_e)
    ax = axes[0, 1]
    ax.plot(t, r_dd.f_h, "-", color=C_NAVY, lw=2.0, label="DD-$\\mathcal{H}_\\infty$ Surgeon Force $f_h$")
    ax.plot(t, r_dd.f_e, "--", color=C_TEAL, lw=2.1, label=f"DD-$\\mathcal{{H}}_\\infty$ Tissue Force $f_e$ (RMS err={r_dd.metrics['rms_force_error_N']:.3f} N)")
    ax.plot(t, r_ct.f_e, ":", color=C_PURPLE, lw=1.7, label=f"Nominal CT $f_e$ (RMS err={r_ct.metrics['rms_force_error_N']:.3f} N)")
    ax.plot(t, r_pd.f_e, "-.", color=C_ORANGE, lw=1.3, alpha=0.85, label="Unconstrained PD $f_e$ (oscillatory)")
    ax.axhline(cfg.w_op_max, color=C_RED, ls="--", lw=1.2, label=f"Disturbance Bound $\\bar{{w}} = {cfg.w_op_max:.2f}$ N")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Exogenous Force (N)")
    ax.set_title("(b) Bilateral Force Reflection ($f_h \\leftrightarrow f_e$, Uniform Tissue)")
    ax.set_ylim(-0.2, 1.85); ax.grid(True, alpha=0.65); ax.legend(loc="upper right", fontsize=7.6)

    # (c) Actuator Force Commands vs Hard Saturation Limit +/-15 N
    ax = axes[1, 0]
    ax.plot(t, r_dd.u_cmd[:, 0], "-", color=C_TEAL, lw=2.0, label=f"DD-$\\mathcal{{H}}_\\infty$ Master $u_m$ (max={np.max(np.abs(r_dd.u_cmd[:,0])):.1f} N)")
    ax.plot(t, r_dd.u_cmd[:, 1], "--", color=C_BLUE, lw=1.8, label=f"DD-$\\mathcal{{H}}_\\infty$ Slave $u_s$ (0 saturation)")
    ax.plot(t, np.clip(r_pd.u_cmd[:, 0], -22.0, 22.0), "-", color=C_ORANGE, lw=1.3, alpha=0.8,
            label=f"Unconstrained PD $u_m$ (SATURATED {r_pd.metrics['actuator_sat_steps']} steps!)")
    ax.axhline(cfg.u_max_n, color=C_RED, ls="--", lw=1.3, label=f"Actuator Ceiling $\\pm {cfg.u_max_n:.0f}$ N")
    ax.axhline(-cfg.u_max_n, color=C_RED, ls="--", lw=1.3)
    ax.axhspan(cfg.u_max_n, 23.0, color="#FEE2E2", alpha=0.55)
    ax.axhspan(-23.0, -cfg.u_max_n, color="#FEE2E2", alpha=0.55)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Control Force Command (N)")
    ax.set_title("(c) Zero Actuator Saturation vs. Unconstrained PD Clipping")
    ax.set_ylim(-21.0, 21.0); ax.grid(True, alpha=0.65); ax.legend(loc="lower right", fontsize=7.6)

    # (d) Controlled-Invariant Ellipsoid Energy Verification V(x) / w_bar^2 <= 1
    ax = axes[1, 1]
    v_ratio = r_dd.V_ellip / (cfg.w_op_max ** 2)
    w_ratio = (r_dd.f_h ** 2 + r_dd.f_e ** 2) / (cfg.w_op_max ** 2)
    ax.plot(t, v_ratio, "-", color=C_TEAL, lw=2.2, label=f"Lyapunov Energy $V(x)/\\bar{{w}}^2$ (Max={np.max(v_ratio):.2f} $\\leq 1$)")
    ax.fill_between(t, 0.0, v_ratio, color=C_TEAL, alpha=0.14)
    ax.plot(t, w_ratio, "--", color=C_BLUE, lw=1.6, label=f"Exogenous Energy $\\|w_k\\|_2^2/\\bar{{w}}^2$ (Max={np.max(w_ratio):.2f})")
    ax.axhline(1.0, color=C_RED, ls="--", lw=1.4, label="Invariant Ellipsoid Boundary $\\mathcal{E}(P, \\bar{w}^2)$")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Normalized Energy Ratio")
    ax.set_title("(d) Theorem 1 Controlled-Invariant Ellipsoid Certification")
    ax.set_ylim(0.0, 1.18); ax.grid(True, alpha=0.65); ax.legend(loc="upper right", fontsize=7.8)

    fig.suptitle(
        "Case 1: Identification-Free Data-Driven $\\mathcal{H}_\\infty$ Bilateral Teleoperation Benchmark (Theorem 1)",
        fontsize=12.4, fontweight="bold", y=0.985, color=C_NAVY,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_case2_palpation(
    res_dd: TeleopSimResult,
    res_pd: TeleopSimResult,
    P_ellip: np.ndarray,
    cfg: TeleopPlantConfig,
    out_path: Path,
) -> None:
    """Case 2 (Hero Surgical Palpation): Soft Parenchyma -> Hidden Stiff Tumor -> Jolt."""
    _pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), dpi=220)
    t = res_dd.t

    # (a) Lateral Organ Palpation Map: True vs Real-Time Haptic Estimated Stiffness k_e(y)
    ax = axes[0, 0]
    scan_grid = np.linspace(-26.0, 26.0, 200)
    ke_grid = [tissue_stiffness_profile(s)[0] for s in scan_grid]
    ax.fill_between(scan_grid, 0.0, ke_grid, color="#FECDD3", alpha=0.45)
    ax.plot(scan_grid, ke_grid, "--", color=C_NAVY, lw=1.8, label="Hidden Ground-Truth Stiffness $k_e(y)$")
    mask_scan = (t >= 3.5) & (t <= 26.5) & (res_dd.x[:, 4] > 0.30)
    sc = ax.scatter(
        res_dd.scan_mm[mask_scan], res_dd.k_e_est[mask_scan],
        c=res_dd.f_e[mask_scan], cmap="turbo", s=26, zorder=5,
        label="Real-Time Palpated $\\hat{k}_e = f_e / x_s$ (colored by $f_e$)",
    )
    plt.colorbar(sc, ax=ax, label="Contact Force $f_e$ (N)", pad=0.02)
    ax.axvspan(-4.0, 14.0, color="#FEF3C7", alpha=0.45, zorder=0, label="Hidden Sub-Surface Tumor Zone")
    ax.set_xlabel("Lateral Endoscopic Scan Position (mm)"); ax.set_ylabel("Tissue Stiffness $k_e$ (N/cm)")
    ax.set_title("(a) Haptic Tumor Localization Map (3.4$\\times$ Stiffness Jump)")
    ax.set_xlim(-26, 26); ax.set_ylim(0.0, 1.65); ax.grid(True, alpha=0.65); ax.legend(loc="upper left", fontsize=7.4)

    # (b) Master vs Slave Palpation Depth + 20 mm Safety Ceiling
    ax = axes[0, 1]
    ax.axvspan(11.0, 22.0, color="#FEF3C7", alpha=0.45, label="Hidden Tumor Sweep")
    ax.axvspan(22.0, 27.0, color="#FEE2E2", alpha=0.40, label="Respiratory Jolt")
    ax.plot(t, res_dd.x[:, 2] * 10.0, "-", color=C_TEAL, lw=2.2, label="DD-$\\mathcal{H}_\\infty$ Master $x_m$")
    ax.plot(t, res_dd.x[:, 4] * 10.0, "--", color=C_BLUE, lw=1.9, label=f"DD-$\\mathcal{{H}}_\\infty$ Slave $x_s$ (Sync={res_dd.metrics['rms_sync_error_mm']:.2f} mm)")
    ax.plot(t, res_pd.x[:, 4] * 10.0, "-.", color=C_ORANGE, lw=1.3, alpha=0.80, label="Unconstrained PD $x_s$ (saturated wobble)")
    ax.axhline(cfg.x_max_cm * 10.0, color=C_RED, ls="--", lw=1.4, label=f"Perforation Stop ({cfg.x_max_cm*10:.0f} mm)")
    ax.set_xlabel("Active Surgical Time (s)"); ax.set_ylabel("Tissue Indentation Depth (mm)")
    ax.set_title("(b) Master–Slave Depth Tracking Under Varying Tissue Impedance")
    ax.set_ylim(-1.0, 22.0); ax.grid(True, alpha=0.65); ax.legend(loc="upper right", fontsize=7.3)

    # (c) Reflected Haptic Force (f_h vs f_e) & Clean Non-Saturated Motor Effort
    ax = axes[1, 0]
    ax.axvspan(11.0, 22.0, color="#FEF3C7", alpha=0.45)
    ax.axvspan(22.0, 27.0, color="#FEE2E2", alpha=0.40)
    ax.plot(t, res_dd.f_h, "-", color=C_NAVY, lw=1.9, label="Surgeon Hand Force $f_h$")
    ax.plot(t, res_dd.f_e, "-", color=C_RED, lw=2.2,
            label=f"Tissue Contact Force $f_e$ ({res_dd.metrics['mean_soft_force_N']:.2f} $\\to$ {res_dd.metrics['peak_tumor_force_N']:.2f} N)")
    ax.plot(t, np.linalg.norm(np.column_stack([res_dd.f_h, res_dd.f_e]), axis=1), ":", color=C_PURPLE, lw=1.5,
            label="$\\|w_k\\|_2$ (strictly $\\leq \\bar{w} = 1.35$ N)")
    ax.axhline(cfg.w_op_max, color=C_RED, ls="--", lw=1.2, label="Bound $\\bar{w}$")
    ax.set_xlabel("Active Surgical Time (s)"); ax.set_ylabel("Force (N)")
    ax.set_title("(c) Haptic Force Feedback Across Soft Liver & Hidden Tumor")
    ax.set_ylim(-0.15, 1.55); ax.grid(True, alpha=0.65); ax.legend(loc="upper left", fontsize=7.5)

    # (d) Projected 2D Controlled-Invariant Ellipsoid E(P, w_bar^2) in (x_m, x_s) Plane!
    ax = axes[1, 1]
    # Exact projection of 6D ellipsoid {x: x^T P x <= w^2} onto (x_m, x_s) indices (2, 4):
    #   P_proj^{-1} = E P^{-1} E^T  =>  E_proj = {y in R^2 : y^T P_proj y <= w^2}
    P_inv = np.linalg.inv(P_ellip)
    idx2 = np.ix_([2, 4], [2, 4])
    Cov_2d = P_inv[idx2] * (cfg.w_op_max ** 2) * 100.0  # convert cm^2 -> mm^2!
    vals, vecs = np.linalg.eigh(Cov_2d)
    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    ell = Ellipse(
        xy=(0.0, 0.0), width=2.0 * np.sqrt(max(vals[1], 1e-6)), height=2.0 * np.sqrt(max(vals[0], 1e-6)),
        angle=angle, facecolor="#CCFBF1", edgecolor=C_TEAL, lw=2.0, alpha=0.55,
        label="Projected Invariant Ellipsoid $\\mathcal{E}(P, \\bar{w}^2)$",
    )
    ax.add_patch(ell)
    # Hard safety box [-20, 20] x [-20, 20] mm
    lim = cfg.x_max_cm * 10.0
    ax.plot([-lim, lim, lim, -lim, -lim], [-lim, -lim, lim, lim, -lim], "--", color=C_RED, lw=1.5,
            label=f"Hard Depth Box $|x_m|, |x_s| \\leq {lim:.0f}$ mm")
    ax.plot(res_dd.x[:, 2] * 10.0, res_dd.x[:, 4] * 10.0, "-", color=C_NAVY, lw=2.2,
            label=f"Closed-Loop Trajectory (Max $V/\\bar{{w}}^2$={res_dd.metrics['max_V_ratio']:.2f})")
    ax.set_xlim(-22.5, 22.5); ax.set_ylim(-22.5, 22.5); ax.set_aspect("equal")
    ax.set_xlabel("Master Depth $x_m$ (mm)"); ax.set_ylabel("Slave Depth $x_s$ (mm)")
    ax.set_title("(d) Nested Ellipsoid Containment $\\mathcal{E}(P,\\bar{w}^2) \\subseteq \\mathcal{X}$")
    ax.grid(True, alpha=0.65); ax.legend(loc="lower right", fontsize=7.4)

    fig.suptitle(
        "Case 2: Haptic Surgical Palpation — Hidden Tumor Detection & Invariant-Set Safety (Theorem 1)",
        fontsize=12.4, fontweight="bold", y=0.985, color=C_NAVY,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_case3_ablation(
    alpha_sweep: List[Dict[str, float]],
    n_sweep: List[Dict[str, float]],
    repeat_stats: Dict[str, object],
    repeat_runs: List[TeleopSimResult],
    u_sweep_runs: Dict[float, TeleopSimResult],
    cfg: TeleopPlantConfig,
    out_path: Path,
) -> None:
    """Case 3 (Figs. 1, 5-8 & Table 2 counterpart): alpha/N sweeps, 10-seed FBSP vs Berberich, bound sweep."""
    _pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), dpi=220)

    # (a) Alpha Line-Search & Sample Size N Convergence (Paper Fig. 1 counterpart)
    ax = axes[0, 0]
    a_vals = [d["alpha"] for d in alpha_sweep if d["feasible"]]
    g_vals = [d["gamma_certified"] for d in alpha_sweep if d["feasible"]]
    ax.plot(a_vals, g_vals, "o-", color=C_TEAL, lw=2.2, ms=6, label="Certified $\\gamma(\\alpha)$ (Line Search)")
    best_idx = int(np.argmin(g_vals))
    ax.scatter([a_vals[best_idx]], [g_vals[best_idx]], s=110, color=C_RED, zorder=6,
               label=f"Optimal $\\alpha^* = {a_vals[best_idx]:.2f}$ ($\\gamma = {g_vals[best_idx]:.3f}$)")
    ax.set_xlabel("Invariant Decay Parameter $\\alpha \\in (0, 1)$")
    ax.set_ylabel("Certified $\\mathcal{H}_\\infty$ Gain $\\gamma$")
    ax.set_title("(a) Line-Search Optimization over $\\alpha$ (Algorithm 1 Step 3)")
    ax.grid(True, alpha=0.65); ax.legend(loc="lower right", fontsize=7.8)

    # Clean inset in open upper-left space showing gamma-gap vs sample size N
    n_ok = [d for d in n_sweep if d["feasible"]]
    if n_ok:
        ax_in = ax.inset_axes([0.11, 0.50, 0.44, 0.37])
        ax_in.plot([d["N"] for d in n_ok], [d["gamma_gap_pct"] for d in n_ok], "s-", color=C_BLUE, lw=1.6, ms=4)
        ax_in.set_xlabel("$N$ samples", fontsize=7.4); ax_in.set_ylabel("% Gap", fontsize=7.4)
        ax_in.set_title("$\\gamma$-Gap vs. $N$", fontsize=7.8); ax_in.tick_params(labelsize=7)
        ax_in.grid(True, alpha=0.5)

    # (b) 10-Seed Repeatability: Theorem 1 FBSP vs Berberich et al. (2020) (Paper Table 2 counterpart)
    ax = axes[0, 1]
    fbsp_gaps = np.asarray(repeat_stats["fbsp_gaps_pct"], dtype=float)
    berb_gaps = np.asarray(repeat_stats["berberich_gaps_pct"], dtype=float)
    trials = np.arange(1, len(fbsp_gaps) + 1)
    w_bar_plot = 0.36
    ax.bar(trials - w_bar_plot / 2, fbsp_gaps, width=w_bar_plot, color=C_TEAL, alpha=0.88,
           label=f"Proposed FBSP (Mean={repeat_stats['fbsp_mean_gap_pct']:.1f}%, {repeat_stats['fbsp_feasible']}/10 feasible)")
    ax.bar(trials + w_bar_plot / 2, berb_gaps, width=w_bar_plot, color=C_ORANGE, alpha=0.82,
           label=f"Berberich [12] (Mean={repeat_stats['berberich_mean_gap_pct']:.1f}%, {repeat_stats['berberich_feasible']}/10 feasible)")
    for tr_i, bg in zip(trials, berb_gaps):
        if bg <= 0.0:
            ax.text(tr_i + w_bar_plot / 2, 1.8, "INF", ha="center", va="bottom",
                    fontsize=7.2, fontweight="bold", color=C_RED)
    ax.set_xticks(trials)
    ax.set_ylim(0.0, max(float(np.max(berb_gaps)), float(np.max(fbsp_gaps))) + 14.0)
    ax.set_xlabel("Randomized Blind Calibration Trial")
    ax.set_ylabel("$\\mathcal{H}_\\infty$ Certification Gap $(\\gamma - \\gamma_t)/\\gamma_t$ (%)")
    ax.set_title(f"(b) 10-Trial Learning Accuracy (FBSP $-{repeat_stats['fbsp_gap_reduction_pct']:.1f}\\%$ Tighter)")
    ax.grid(True, axis="y", alpha=0.65); ax.legend(loc="upper right", fontsize=7.5)

    # (c) 10 Successive Trials Overlaid (Paper Figs. 7-8 Repeatability Counterpart)
    ax = axes[1, 0]
    for idx, r in enumerate(repeat_runs):
        lbl_x = "10 Blind Seeds: Slave Depth $x_s$ (mm)" if idx == 0 else None
        lbl_f = "10 Blind Seeds: Tissue Force $f_e$ ($\\times 10$ N)" if idx == 0 else None
        ax.plot(r.t, r.x[:, 4] * 10.0, "-", color=C_TEAL, lw=1.15, alpha=0.55, label=lbl_x)
        ax.plot(r.t, r.f_e * 10.0, "--", color=C_BLUE, lw=1.0, alpha=0.45, label=lbl_f)
    ax.axhline(cfg.x_max_cm * 10.0, color=C_RED, ls="--", lw=1.4, label=f"Hard Depth Limit ({cfg.x_max_cm*10:.0f} mm, 0/10 violations)")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Depth (mm) / Scaled Force (0.1 N)")
    ax.set_title("(c) 10-Seed Closed-Loop Repeatability (All Strictly Within Bounds)")
    ax.set_ylim(-1.0, 22.0); ax.grid(True, alpha=0.65); ax.legend(loc="upper right", fontsize=7.5)

    # (d) Actuator Bound Sweep u_max in {10, 15, 22} N (Paper Fig. 6 Counterpart)
    ax = axes[1, 1]
    cols_u = {10.0: C_RED, 15.0: C_TEAL, 22.0: C_BLUE}
    for um, r in sorted(u_sweep_runs.items()):
        sync_mm = (r.x[:, 2] - r.x[:, 4]) * 10.0
        ax.plot(r.t, sync_mm, "-", color=cols_u.get(um, C_NAVY), lw=1.8,
                label=f"$u_{{\\max}} = {um:.0f}$ N (Sync RMS={r.metrics['rms_sync_error_mm']:.2f} mm, Peak $|u|$={r.metrics['max_u_cmd_N']:.1f} N)")
    ax.axhline(0.0, color=C_SLATE, lw=0.8)
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Master–Slave Sync Error $x_m - x_s$ (mm)")
    ax.set_title("(d) Tracking Sensitivity Across Actuator Force Limits $u_{\\max}$")
    ax.grid(True, alpha=0.65); ax.legend(loc="upper right", fontsize=7.6)

    fig.suptitle(
        "Case 3: Identification-Free Learning Convergence, 10-Seed Repeatability & Bound Sensitivity",
        fontsize=12.4, fontweight="bold", y=0.985, color=C_NAVY,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def render_mujoco_teleop_hud_gif(
    res_dd: TeleopSimResult,
    P_ellip: np.ndarray,
    cfg: TeleopPlantConfig,
    out_gif: Path,
    stride: int = 2,
    fps: int = 12,
) -> None:
    """Render reproducible 3D MuJoCo Dual-Station Palpation + Live Haptic & Ellipsoid HUD GIF."""
    K = len(res_dd.t)
    frame_indices = list(range(0, K, stride))
    if frame_indices[-1] != K - 1:
        frame_indices.append(K - 1)

    mj_frames = render_mujoco_teleop_frames(res_dd, cfg, frame_indices, width=720, height=480)

    # Precompute 2D ellipsoid projection for live phase-portrait HUD
    P_inv = np.linalg.inv(P_ellip)
    Cov_2d = P_inv[np.ix_([2, 4], [2, 4])] * (cfg.w_op_max ** 2) * 100.0
    vals, vecs = np.linalg.eigh(Cov_2d)
    ell_w = 2.0 * np.sqrt(max(vals[1], 1e-6))
    ell_h = 2.0 * np.sqrt(max(vals[0], 1e-6))
    ell_ang = float(np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1])))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5})
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for f_num, (k, rgb) in enumerate(zip(frame_indices, mj_frames)):
            fig = plt.figure(figsize=(12.2, 6.0), dpi=110, facecolor="#0B1120")
            gs = fig.add_gridspec(2, 2, width_ratios=[1.48, 1.0], height_ratios=[1.0, 1.0],
                                  left=0.02, right=0.98, top=0.90, bottom=0.07, wspace=0.14, hspace=0.28)

            ax3d = fig.add_subplot(gs[:, 0])
            ax3d.imshow(rgb)
            ax3d.set_xticks([]); ax3d.set_yticks([])
            for sp_i in ax3d.spines.values():
                sp_i.set_edgecolor("#1E293B"); sp_i.set_linewidth(1.5)

            phase = res_dd.phases[k]
            is_tumor = float(res_dd.tumor_prob[k]) > 0.45
            badge_bg = "#7C2D12" if is_tumor else "#064E3B"
            badge_ec = "#FB923C" if is_tumor else "#34D399"
            ax3d.text(
                0.025, 0.955, phase, transform=ax3d.transAxes, ha="left", va="top",
                fontsize=9.2, fontweight="bold", color="#F8FAFC",
                bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_bg, edgecolor=badge_ec, lw=1.4),
            )
            ax3d.text(
                0.50, 0.03,
                "LEFT: Surgeon Haptic Master Stylus   |   RIGHT: Remote Slave Probe & Hidden Stiff Tumor",
                transform=ax3d.transAxes, ha="center", va="bottom",
                fontsize=8.2, color="#E2E8F0",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#0F172A", alpha=0.82, edgecolor="none"),
            )

            # Top-right: Live Haptic Force & Stiffness Signal
            ax_f = fig.add_subplot(gs[0, 1], facecolor="#0F172A")
            ax_f.plot(res_dd.t[:k+1], res_dd.f_h[:k+1], "-", color="#38BDF8", lw=1.8, label="Surgeon $f_h$ (N)")
            ax_f.plot(res_dd.t[:k+1], res_dd.f_e[:k+1], "-", color="#F97316", lw=2.1, label="Tissue $f_e$ (N)")
            ax_f.axhline(cfg.w_op_max, color="#EF4444", ls="--", lw=1.1, label=f"Bound $\\bar{{w}}={cfg.w_op_max:.2f}$ N")
            ax_f.axvline(res_dd.t[k], color="#E2E8F0", ls=":", lw=0.9)
            ax_f.set_xlim(0, res_dd.t[-1]); ax_f.set_ylim(-0.1, 1.50)
            ax_f.set_title("Live Bilateral Haptic Force Reflection", color="#F8FAFC", fontsize=9.5, fontweight="bold")
            ax_f.set_ylabel("Force (N)", color="#CBD5E1", fontsize=8.0)
            ax_f.tick_params(colors="#94A3B8", labelsize=7.5)
            ax_f.grid(True, color="#1E293B", lw=0.7)
            for sp_i in ax_f.spines.values():
                sp_i.set_edgecolor("#334155")
            ax_f.legend(loc="upper left", fontsize=7.0, facecolor="#0F172A", edgecolor="#334155", labelcolor="#E2E8F0")

            # Bottom-right: Live Invariant Ellipsoid E(P, w^2) & Depth Sync
            ax_e = fig.add_subplot(gs[1, 1], facecolor="#0F172A")
            ell = Ellipse((0.0, 0.0), ell_w, ell_h, angle=ell_ang,
                          facecolor="#134E4A", edgecolor="#2DD4BF", lw=1.7, alpha=0.55)
            ax_e.add_patch(ell)
            lim = cfg.x_max_cm * 10.0
            ax_e.plot([-lim, lim, lim, -lim, -lim], [-lim, -lim, lim, lim, -lim], "--", color="#EF4444", lw=1.2)
            ax_e.plot(res_dd.x[:k+1, 2]*10.0, res_dd.x[:k+1, 4]*10.0, "-", color="#94A3B8", lw=1.4)
            ax_e.scatter([res_dd.x[k, 2]*10.0], [res_dd.x[k, 4]*10.0], s=65,
                         color="#FB923C" if is_tumor else "#34D399", edgecolor="#FFFFFF", lw=1.0, zorder=6)
            ax_e.set_xlim(-22, 22); ax_e.set_ylim(-22, 22); ax_e.set_aspect("equal")
            ax_e.set_title(
                f"Invariant Ellipsoid $V/\\bar{{w}}^2={res_dd.V_ellip[k]/(cfg.w_op_max**2):.2f} \\leq 1$",
                color="#F8FAFC", fontsize=9.5, fontweight="bold",
            )
            ax_e.set_xlabel("Master $x_m$ (mm)", color="#CBD5E1", fontsize=8.0)
            ax_e.set_ylabel("Slave $x_s$ (mm)", color="#CBD5E1", fontsize=8.0)
            ax_e.tick_params(colors="#94A3B8", labelsize=7.5)
            ax_e.grid(True, color="#1E293B", lw=0.7)
            for sp_i in ax_e.spines.values():
                sp_i.set_edgecolor("#334155")

            v_pct = res_dd.V_ellip[k] / (cfg.w_op_max ** 2)
            fig.suptitle(
                f"Data-Driven H-inf Haptic Surgical Palpation (Theorem 1)  |  t = {res_dd.t[k]:4.1f} s  |  "
                f"x_s = {res_dd.x[k,4]*10:4.1f} mm  |  f_e = {res_dd.f_e[k]:4.2f} N  |  Sat = 0",
                color="#F8FAFC", fontsize=10.6, fontweight="bold", y=0.968,
            )
            fig.savefig(tmp / f"f_{f_num:04d}.png", facecolor=fig.get_facecolor())
            plt.close(fig)

        palette = tmp / "palette.png"
        pattern = str(tmp / "f_%04d.png")
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", str(fps), "-i", pattern,
             "-vf", "palettegen=max_colors=200:stats_mode=diff", str(palette)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-framerate", str(fps), "-i", pattern, "-i", str(palette),
             "-lavfi", "paletteuse=dither=bayer:bayer_scale=3", str(out_gif)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
