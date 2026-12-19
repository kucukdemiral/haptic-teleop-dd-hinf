"""Identification-Free Data-Driven H-infinity Constrained Control Synthesis (Theorem 1).

Implements:
  1. Pre-contact blind open-loop persistently exciting (PE) data collection (Algorithm 1, Steps 1-2).
  2. Proposed Data-Driven Constrained H_inf Controller via Full-Block S-Procedure (Theorem 1,
     Eqs. 12, 28, 29, 30, 31) with diagonal multiplier Psi_i = diag(psi_i) >> 0 — ZERO knowledge
     of plant matrices (A, B_u), guaranteeing hard physical state bounds |x_m|,|x_s| <= x_max and
     zero actuator saturation |u_m|,|u_s| <= u_max via controlled-invariant ellipsoid E(P, w_bar^2).
  3. Baseline A: Berberich et al. (ACC 2020, Ref. [12]) scalar multiplier Psi_i = tau_i * I_N.
  4. Baseline B: Nominal Continuous-Time Saturated H_inf Controller (Appendix A, Lemmas 7-8).
  5. Baseline C: Unconstrained High-Gain PD Teleoperation Controller (demonstrating actuator
     saturation clipping and perforation depth overshoot without Theorem 1's LMI guarantees).

Automatically uses MOSEK when installed with a valid license and falls back seamlessly to
open-source CLARABEL so the entire repository runs out of the box everywhere.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cvxpy as cp
import numpy as np
from scipy.linalg import solve_discrete_are

from src.surgical_teleop_plant import (
    DiscreteTeleopMatrices,
    SurgicalPalpationScenario,
    TeleopPlantConfig,
)


def pick_sdp_solver() -> str:
    """Return 'MOSEK' if installed and licensed, otherwise open-source 'CLARABEL'."""
    installed = set(cp.installed_solvers())
    if "MOSEK" in installed:
        try:
            x = cp.Variable()
            cp.Problem(cp.Minimize(x), [x >= 1.0]).solve(solver=cp.MOSEK)
            return "MOSEK"
        except Exception:
            pass
    if "CLARABEL" in installed:
        return "CLARABEL"
    return "SCS"


@dataclass
class CalibrationData:
    """Blind open-loop excitation trajectories (X, X_+, U) collected before contact."""

    X: np.ndarray        # (6, N) state snapshots
    Xp: np.ndarray       # (6, N) one-step-ahead state snapshots
    U: np.ndarray        # (2, N) open-loop excitation forces [N]
    W_true: np.ndarray   # (2, N) unknown bounded disturbance during calibration (never given to solver!)
    sigma_min_xu: float  # Smallest singular value of [X; U] verifying PE (Definition 1)
    rank_xu: int
    rank_wu: int


@dataclass
class SynthesisResult:
    """Synthesized static state-feedback controller u = K x and certification artifacts."""

    method: str
    feasible: bool
    solver: str
    solve_time_ms: float
    alpha: float
    gamma_certified: float    # SDP upper bound gamma (Theorem 1 / Appendix A)
    gamma_true: float         # Exact closed-loop H_inf norm evaluated on true plant
    gamma_gap_pct: float      # (gamma_certified - gamma_true) / gamma_true * 100
    spectral_radius: float    # max |eig(A + B_u K)|
    K: Optional[np.ndarray]   # (2, 6) static state-feedback gain u = K x
    P_ellip: Optional[np.ndarray]  # (6, 6) controlled-invariant ellipsoid matrix P = Y^{-T} Q2 Y^{-1}
    u_max: float
    x_max: float
    w_op: float
    w_cal: float


@dataclass
class TeleopSimResult:
    """Complete closed-loop bilateral surgical palpation trajectory & verification metrics."""

    controller_name: str
    scenario_name: str
    t: np.ndarray             # (K,) time [s]
    x: np.ndarray             # (K, 6) [e_m, e_s, x_m, v_m, x_s, v_s]
    u: np.ndarray             # (K, 2) applied actuator forces [N] (physically saturated at +-u_max)
    u_cmd: np.ndarray         # (K, 2) raw controller commands before actuator limit [N]
    r_h: np.ndarray           # (K,) surgeon reference effort [N]
    f_h: np.ndarray           # (K,) master human hand force w_r [N]
    f_e: np.ndarray           # (K,) slave tissue contact force w_d [N]
    scan_mm: np.ndarray       # (K,) lateral palpation scan position [mm]
    k_e_true: np.ndarray      # (K,) true tissue stiffness [N/cm]
    k_e_est: np.ndarray       # (K,) real-time palpated stiffness estimate f_e / x_s [N/cm]
    tumor_prob: np.ndarray    # (K,) hidden tumor presence in [0, 1]
    V_ellip: np.ndarray       # (K,) Lyapunov energy x^T P x (certified <= w_op^2)
    phases: List[str]
    metrics: Dict[str, float]


def compute_true_discrete_hinf(
    mats: DiscreteTeleopMatrices, K: np.ndarray, n_freq: int = 500
) -> Tuple[float, float]:
    """Compute exact discrete-time closed-loop H_inf norm and spectral radius."""
    Acl = mats.A + mats.Bu @ K
    spec_rad = float(np.max(np.abs(np.linalg.eigvals(Acl))))
    if spec_rad >= 0.99999:
        return float("inf"), spec_rad
    w_grid = np.linspace(0.0, np.pi, n_freq)
    Ccl = mats.C + mats.D @ K
    I6 = np.eye(6, dtype=complex)
    max_sv = 0.0
    for w in w_grid:
        z = np.exp(1j * w)
        G = Ccl @ np.linalg.solve(z * I6 - Acl, mats.Bw) + mats.Dw
        sv = float(np.linalg.svd(G, compute_uv=False)[0])
        if sv > max_sv:
            max_sv = sv
    return max_sv, spec_rad


def collect_blind_pe_data(
    mats: DiscreteTeleopMatrices,
    cfg: TeleopPlantConfig,
    N: int = 30,
    w_cal: Optional[float] = None,
    seed: int = 42,
    min_smin: float = 1.6,
) -> CalibrationData:
    """Algorithm 1 (Steps 1-2): Collect N persistently exciting blind open-loop samples.

    Uses short safe calibration bursts inside the sterile trocar workspace with random
    excitation U in [-u_max, +u_max] and unknown bounded ambient disturbances ||w_k||_2 <= w_cal.
    """
    w_bound = cfg.w_cal_max if w_cal is None else float(w_cal)
    rng = np.random.default_rng(seed)
    burst = max(5, N // 5)

    best: Optional[CalibrationData] = None
    for _ in range(60):
        U = np.zeros((2, N), dtype=float)
        W = np.zeros((2, N), dtype=float)
        X = np.zeros((6, N), dtype=float)
        Xp = np.zeros((6, N), dtype=float)
        x = np.zeros(6, dtype=float)
        for k in range(N):
            if k % burst == 0:
                x = rng.uniform(-1.45, 1.45, size=6)
            U[:, k] = rng.uniform(-cfg.u_max_n, cfg.u_max_n, size=2)
            v = rng.normal(size=2)
            v /= float(np.linalg.norm(v)) + 1e-12
            W[:, k] = v * (w_bound * np.sqrt(rng.uniform(0.0, 1.0)))
            X[:, k] = x
            x = mats.A @ x + mats.Bw @ W[:, k] + mats.Bu @ U[:, k]
            Xp[:, k] = x

        xu = np.vstack([X, U])
        wu = np.vstack([W, U])
        smin = float(np.linalg.svd(xu, compute_uv=False)[-1])
        rxu = int(np.linalg.matrix_rank(xu, tol=1e-7))
        rwu = int(np.linalg.matrix_rank(wu, tol=1e-7))
        cand = CalibrationData(X=X, Xp=Xp, U=U, W_true=W, sigma_min_xu=smin, rank_xu=rxu, rank_wu=rwu)
        if best is None or smin > best.sigma_min_xu:
            best = cand
        if rxu == 8 and (w_bound == 0.0 or rwu == 4) and smin >= min_smin:
            return cand
    assert best is not None
    return best


def synthesize_dd_hinf_theorem1(
    data: CalibrationData,
    mats: DiscreteTeleopMatrices,
    cfg: TeleopPlantConfig,
    alpha: float = 0.22,
    w_cal: Optional[float] = None,
    w_op: Optional[float] = None,
    u_max: Optional[float] = None,
    x_max: Optional[float] = None,
    multiplier_mode: str = "fbsp_diag",
    solver_name: Optional[str] = None,
) -> SynthesisResult:
    """Solve Theorem 1 Identification-Free Data-Driven Constrained H_inf SDP (Eqs. 12, 28-31).

    Uses ONLY (X, X_+, U) and user-known (B_w, C, D_w, D) — NEVER accesses A or B_u!
      - multiplier_mode == 'fbsp_diag': Full-Block S-Procedure with column-wise diagonal
        multiplier Psi_i = diag(psi_i) >> 0, Pi_i = -w_cal^2 * sum(psi_i) * I (less conservative).
      - multiplier_mode == 'berberich_scalar': Berberich et al. (ACC 2020, Ref. [12]) scalar
        multiplier Psi_i = tau_i * I_N, Pi_i = -w_cal^2 * N * tau_i * I.
    """
    t0 = time.perf_counter()
    sname = pick_sdp_solver() if solver_name is None else solver_name
    w_c = cfg.w_cal_max if w_cal is None else float(w_cal)
    w_o = cfg.w_op_max if w_op is None else float(w_op)
    um = cfg.u_max_n if u_max is None else float(u_max)
    xm = cfg.x_max_cm if x_max is None else float(x_max)

    X, Xp, U = data.X, data.Xp, data.U
    Bw, C, Dw, D = mats.Bw, mats.C, mats.Dw, mats.D
    n, N = X.shape
    mu, mw, nz = U.shape[0], Bw.shape[1], C.shape[0]

    Q1 = cp.Variable((n, n), symmetric=True)
    Q2 = cp.Variable((n, n), symmetric=True)
    Y = cp.Variable((n, n))
    M = cp.Variable((N, n))
    gamma = cp.Variable(nonneg=True)
    eps = 1e-6

    if multiplier_mode == "fbsp_diag":
        psi1 = cp.Variable(N, nonneg=True)
        psi2 = cp.Variable(N, nonneg=True)
        Psi1 = cp.diag(psi1)
        Psi2 = cp.diag(psi2)
        Pi1 = -(w_c ** 2) * cp.sum(psi1) * np.eye(mw)
        Pi2 = -(w_c ** 2) * cp.sum(psi2) * np.eye(mw)
        c_mult = [psi1 >= eps, psi2 >= eps]
        label = "dd_hinf_fbsp"
    elif multiplier_mode == "berberich_scalar":
        tau1 = cp.Variable(nonneg=True)
        tau2 = cp.Variable(nonneg=True)
        Psi1 = tau1 * np.eye(N)
        Psi2 = tau2 * np.eye(N)
        Pi1 = -(w_c ** 2) * N * tau1 * np.eye(mw)
        Pi2 = -(w_c ** 2) * N * tau2 * np.eye(mw)
        c_mult = [tau1 >= eps, tau2 >= eps]
        label = "berberich_dd_hinf"
    else:
        raise ValueError(f"Unknown multiplier_mode: {multiplier_mode}")

    # Eq. (29): Dilated Data-Driven Bounded Real Lemma via LFT + FBSP
    LMI29 = cp.bmat([
        [Y + Y.T - Q1, (Xp @ M).T, (C @ Y + D @ U @ M).T, np.zeros((n, mw)), M.T],
        [Xp @ M, Q1 + Bw @ Pi1 @ Bw.T, np.zeros((n, nz)), Bw, np.zeros((n, N))],
        [C @ Y + D @ U @ M, np.zeros((nz, n)), gamma * np.eye(nz), Dw, np.zeros((nz, N))],
        [np.zeros((mw, n)), Bw.T, Dw.T, gamma * np.eye(mw), np.zeros((mw, N))],
        [M, np.zeros((N, n)), np.zeros((N, nz)), np.zeros((N, mw)), Psi1],
    ])

    # Eq. (30): Dilated Controlled-Invariant Ellipsoid E(P, w_op^2) via LFT + FBSP
    LMI30 = cp.bmat([
        [(1.0 - alpha) * Q2, (alpha * Xp @ M).T, np.zeros((n, mw)), (alpha * M).T],
        [alpha * Xp @ M, alpha * (Y + Y.T) - Q2 + Bw @ Pi2 @ Bw.T, alpha * Bw, np.zeros((n, N))],
        [np.zeros((mw, n)), alpha * Bw.T, alpha * np.eye(mw), np.zeros((mw, N))],
        [alpha * M, np.zeros((N, n)), np.zeros((N, mw)), Psi2],
    ])

    cons = [
        X @ M == Y,
        Q1 >> eps * np.eye(n),
        Q2 >> eps * np.eye(n),
        LMI29 >> eps * np.eye(LMI29.shape[0]),
        LMI30 >> eps * np.eye(LMI30.shape[0]),
    ] + c_mult

    # Eq. (31): Hard actuator saturation bounds |u_m|, |u_s| <= u_max inside E(P, w_op^2)
    inv_w2 = np.array([[(1.0 / w_o) ** 2]])
    for i in range(mu):
        row = (U[i : i + 1, :] @ M) / um
        cons.append(cp.bmat([[Q2, row.T], [row, inv_w2]]) >> 0)

    # Eq. (12): Hard physical depth safety limits |x_m|, |x_s| <= x_max inside E(P, w_op^2)
    for idx in (2, 4):
        row = Y[idx : idx + 1, :] / xm
        cons.append(cp.bmat([[Q2, row.T], [row, inv_w2]]) >> 0)

    prob = cp.Problem(cp.Minimize(gamma), cons)
    try:
        prob.solve(solver=getattr(cp, sname))
    except Exception:
        if sname != "CLARABEL" and "CLARABEL" in cp.installed_solvers():
            sname = "CLARABEL"
            try:
                prob.solve(solver=cp.CLARABEL)
            except Exception:
                pass

    solve_ms = (time.perf_counter() - t0) * 1e3
    if prob.status not in ("optimal", "optimal_inaccurate") or prob.value is None or Y.value is None:
        return SynthesisResult(
            method=label, feasible=False, solver=sname, solve_time_ms=solve_ms,
            alpha=alpha, gamma_certified=float("inf"), gamma_true=float("inf"),
            gamma_gap_pct=float("inf"), spectral_radius=float("inf"),
            K=None, P_ellip=None, u_max=um, x_max=xm, w_op=w_o, w_cal=w_c,
        )

    Yi = np.linalg.inv(Y.value)
    K = U @ M.value @ Yi
    P_ellip = 0.5 * (Yi.T @ Q2.value @ Yi + (Yi.T @ Q2.value @ Yi).T)
    g_cert = float(prob.value)
    g_true, spec_rad = compute_true_discrete_hinf(mats, K)
    gap_pct = (g_cert - g_true) / max(g_true, 1e-9) * 100.0
    return SynthesisResult(
        method=label, feasible=True, solver=sname, solve_time_ms=solve_ms,
        alpha=alpha, gamma_certified=g_cert, gamma_true=g_true,
        gamma_gap_pct=gap_pct, spectral_radius=spec_rad,
        K=K, P_ellip=P_ellip, u_max=um, x_max=xm, w_op=w_o, w_cal=w_c,
    )


def synthesize_nominal_ct_hinf(
    mats: DiscreteTeleopMatrices,
    cfg: TeleopPlantConfig,
    u_max: Optional[float] = None,
    solver_name: Optional[str] = None,
) -> SynthesisResult:
    """Baseline B: Model-Based Nominal Continuous-Time Saturated H_inf (Appendix A, Lemmas 7-8)."""
    t0 = time.perf_counter()
    sname = pick_sdp_solver() if solver_name is None else solver_name
    um = cfg.u_max_n if u_max is None else float(u_max)

    Act, Bwct, Buct, Cct, Dwct = mats.A_ct, mats.Bw_ct, mats.Bu_ct, mats.C_ct, mats.Dw_ct
    n, mu, mw, nz = Act.shape[0], Buct.shape[1], Bwct.shape[1], Cct.shape[0]

    F = cp.Variable((n, n), symmetric=True)
    S = cp.Variable((mu, n))
    gamma = cp.Variable(nonneg=True)
    eps = 1e-5

    # Eq. (A.3): Continuous-time Bounded Real Lemma
    M_ct = cp.bmat([
        [Act @ F + F @ Act.T + Buct @ S + S.T @ Buct.T, Bwct, F @ Cct.T],
        [Bwct.T, -gamma * np.eye(mw), Dwct.T],
        [Cct @ F, Dwct, -gamma * np.eye(nz)],
    ])
    # Eq. (A.4): Actuator norm bound u^T u <= u_max^2 (scaled for unit ellipsoid)
    M_sat = cp.bmat([
        [F, S.T],
        [S, (um ** 2) * np.eye(mu)],
    ])
    cons = [
        F >> eps * np.eye(n),
        M_ct << -eps * np.eye(M_ct.shape[0]),
        M_sat >> 0,
    ]
    prob = cp.Problem(cp.Minimize(gamma), cons)
    prob.solve(solver=getattr(cp, sname))
    solve_ms = (time.perf_counter() - t0) * 1e3

    if prob.status not in ("optimal", "optimal_inaccurate") or F.value is None:
        return SynthesisResult(
            method="nominal_ct_hinf", feasible=False, solver=sname, solve_time_ms=solve_ms,
            alpha=0.0, gamma_certified=float("inf"), gamma_true=float("inf"),
            gamma_gap_pct=0.0, spectral_radius=float("inf"),
            K=None, P_ellip=None, u_max=um, x_max=cfg.x_max_cm, w_op=cfg.w_op_max, w_cal=0.0,
        )

    K = S.value @ np.linalg.inv(F.value)
    P_ellip = np.linalg.inv(F.value)
    g_true, spec_rad = compute_true_discrete_hinf(mats, K)
    return SynthesisResult(
        method="nominal_ct_hinf", feasible=True, solver=sname, solve_time_ms=solve_ms,
        alpha=0.0, gamma_certified=float(prob.value), gamma_true=g_true,
        gamma_gap_pct=0.0, spectral_radius=spec_rad,
        K=K, P_ellip=P_ellip, u_max=um, x_max=cfg.x_max_cm, w_op=cfg.w_op_max, w_cal=0.0,
    )


def build_unconstrained_pd_baseline() -> np.ndarray:
    """Baseline C: Aggressive unconstrained PD/PI teleoperation gain (ignores saturation & depth bounds).

    Demonstrates why LMI actuator/state guarantees matter: without Theorem 1's invariant
    ellipsoid containment, aggressive tracking saturates the +/-15 N surgical motors during
    stiff-tumor impact and induces unsafe depth overshoot & haptic chatter.
    """
    return np.array([
        [24.0,  0.0, -28.0, -14.0,  0.0,  0.0],
        [ 0.0, 24.0,   0.0,   0.0, -28.0, -14.0],
    ], dtype=float)


def build_unconstrained_lqr_baseline(
    mats: DiscreteTeleopMatrices, q_e: float = 286.0, r_u: float = 0.003
) -> np.ndarray:
    """Baseline D: Model-Based Unconstrained LQR (knows exact A, B_u; rho(A + B_u K) = 0.548).

    Linearly rock-solid on the nominal open-table plant (A, B_u), but ignores both Theorem 1's
    H_inf disturbance robustness against unknown human/tumor impedance and hard +/-u_max motor
    saturation / x_max depth bounds — triggering genuine saturation-induced integrator windup
    and deep tissue perforation under realistic +/-3.5 N Phantom-class motor limits.
    """
    Q = np.diag([q_e, q_e, 1.0, 0.05, 1.0, 0.05])
    R = r_u * np.eye(2)
    P = solve_discrete_are(mats.A, mats.Bu, Q, R)
    return -np.linalg.solve(R + mats.Bu.T @ P @ mats.Bu, mats.Bu.T @ P @ mats.A)


def simulate_teleop_closed_loop(
    K: np.ndarray,
    P_ellip: Optional[np.ndarray],
    mats: DiscreteTeleopMatrices,
    scenario: SurgicalPalpationScenario,
    cfg: TeleopPlantConfig,
    controller_name: str,
    u_max: Optional[float] = None,
    x_max: Optional[float] = None,
    w_op: Optional[float] = None,
) -> TeleopSimResult:
    """Roll out closed-loop bilateral haptic surgical palpation with physical actuator limits."""
    um = cfg.u_max_n if u_max is None else float(u_max)
    xm_lim = cfg.x_max_cm if x_max is None else float(x_max)
    wo = cfg.w_op_max if w_op is None else float(w_op)

    n_steps = int(round(scenario.duration_s / cfg.dt)) + 1
    t_arr = np.arange(n_steps, dtype=float) * cfg.dt
    x_arr = np.zeros((n_steps, 6), dtype=float)
    u_arr = np.zeros((n_steps, 2), dtype=float)
    u_cmd_arr = np.zeros((n_steps, 2), dtype=float)
    rh_arr = np.zeros(n_steps, dtype=float)
    fh_arr = np.zeros(n_steps, dtype=float)
    fe_arr = np.zeros(n_steps, dtype=float)
    scan_arr = np.zeros(n_steps, dtype=float)
    ke_true_arr = np.zeros(n_steps, dtype=float)
    ke_est_arr = np.zeros(n_steps, dtype=float)
    tprob_arr = np.zeros(n_steps, dtype=float)
    V_arr = np.zeros(n_steps, dtype=float)
    phases: List[str] = []

    x_cur = np.zeros(6, dtype=float)
    for k in range(n_steps):
        tk = float(t_arr[k])
        rh, fh, fe, scan_mm, ke, tprob, phase = scenario.forces_and_scan(tk, x_cur, cfg)
        u_cmd = K @ x_cur
        # Physical hardware actuator ceiling (+/- u_max N)
        u_app = np.clip(u_cmd, -um, um)

        x_arr[k] = x_cur
        u_cmd_arr[k] = u_cmd
        u_arr[k] = u_app
        rh_arr[k] = rh
        fh_arr[k] = fh
        fe_arr[k] = fe
        scan_arr[k] = scan_mm
        ke_true_arr[k] = ke
        ke_est_arr[k] = float(np.clip(fe / x_cur[4], 0.0, 2.5)) if x_cur[4] > 0.25 else 0.0
        tprob_arr[k] = tprob
        V_arr[k] = float(x_cur.T @ P_ellip @ x_cur) if P_ellip is not None else 0.0
        phases.append(phase)

        w_k = np.array([fh, fe], dtype=float)
        x_cur = mats.A @ x_cur + mats.Bw @ w_k + mats.Bu @ u_app

    # Compute comprehensive quantitative metrics
    xm_mm = x_arr[:, 2] * 10.0
    xs_mm = x_arr[:, 4] * 10.0
    sync_err_mm = np.abs(xm_mm - xs_mm)
    force_err_n = np.abs(fh_arr - fe_arr)
    sat_steps = int(np.sum(np.any(np.abs(u_cmd_arr) > um + 1e-6, axis=1)))
    depth_viol_steps = int(np.sum(np.maximum(np.abs(x_arr[:, 2]), np.abs(x_arr[:, 4])) > xm_lim + 1e-6))

    metrics = {
        "controller": controller_name,
        "scenario": scenario.name,
        "max_master_depth_mm": float(np.max(np.abs(xm_mm))),
        "max_slave_depth_mm": float(np.max(np.abs(xs_mm))),
        "depth_limit_mm": xm_lim * 10.0,
        "depth_violations": depth_viol_steps,
        "rms_sync_error_mm": float(np.sqrt(np.mean(sync_err_mm ** 2))),
        "max_sync_error_mm": float(np.max(sync_err_mm)),
        "rms_force_error_N": float(np.sqrt(np.mean(force_err_n ** 2))),
        "steady_force_error_N": float(np.mean(force_err_n[-30:])),
        "max_u_cmd_N": float(np.max(np.abs(u_cmd_arr))),
        "max_u_applied_N": float(np.max(np.abs(u_arr))),
        "u_limit_N": um,
        "actuator_sat_steps": sat_steps,
        "max_V_ratio": float(np.max(V_arr) / (wo ** 2)) if P_ellip is not None else 0.0,
        "peak_tumor_force_N": float(np.max(fe_arr[tprob_arr > 0.5])) if np.any(tprob_arr > 0.5) else float(np.max(fe_arr)),
        "mean_soft_force_N": float(np.mean(fe_arr[(tprob_arr < 0.15) & (rh_arr > 0.6)])) if np.any((tprob_arr < 0.15) & (rh_arr > 0.6)) else 0.0,
    }

    return TeleopSimResult(
        controller_name=controller_name, scenario_name=scenario.name,
        t=t_arr, x=x_arr, u=u_arr, u_cmd=u_cmd_arr,
        r_h=rh_arr, f_h=fh_arr, f_e=fe_arr,
        scan_mm=scan_arr, k_e_true=ke_true_arr, k_e_est=ke_est_arr,
        tumor_prob=tprob_arr, V_ellip=V_arr, phases=phases, metrics=metrics,
    )
