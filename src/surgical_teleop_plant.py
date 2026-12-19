"""Bilateral Haptic Surgical Palpation Teleoperation Plant & Clinical Scenarios.

Implements the exact discrete-time augmented bilateral teleoperation structure
from Kucukdemiral, Yazici, Gormus & Bevan (ISA Transactions 137, 2023, Eqs. 39-44),
mapped to a realistic surgical haptic palpation console:
  - Master subsystem (x_m, v_m, u_m): Surgeon haptic stylus (cm, cm/s, N)
  - Slave subsystem  (x_s, v_s, u_s): Remote endoscopic palpation probe (cm, cm/s, N)
  - Exogenous forces w = [f_h, f_e]^T:
      f_h = w_r(t) = r_h(t) - (k_h x_m + b_h v_m)   (surgeon hand effort & impedance)
      f_e = w_d(t) = k_e(y_scan) * max(x_s, 0) + b_e(y_scan) * v_s + d_breath(t)
                   (compliant liver parenchyma -> hidden stiff fibrotic tumor nodule)

Note: The plant matrices (A, B_u) are used ONLY inside the simulator to roll out
physics and evaluate true closed-loop H_infinity norms; they are NEVER exposed to
the Data-Driven H_infinity synthesis (Theorem 1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class TeleopPlantConfig:
    """Physical parameters for the gear-reduced haptic surgical palpation stage."""

    dt: float = 0.10               # Sampling period T_s [s] (10 Hz, matching Section 5)
    accel_gain: float = 4.0        # Reflected stage acceleration gain [cm / (s^2 * N)]
    viscous_damp: float = 2.0      # Internal carriage viscous damping ratio [1/s]
    # Performance weights in z (Eq. 44, sum = 1.0)
    eta1: float = 0.175
    eta2: float = 0.175
    delta1: float = 0.175
    delta2: float = 0.175
    beta: float = 0.30
    # Default hard physical constraints (Eq. 5)
    x_max_cm: float = 2.00         # Hard tissue perforation depth ceiling [cm] (= 20.0 mm)
    u_max_n: float = 15.0          # Hard motor actuator saturation ceiling [N]
    w_op_max: float = 1.35         # Operational disturbance norm bound w_bar [N]
    w_cal_max: float = 0.06        # Pre-contact blind calibration disturbance bound [N]
    # Surgeon hand impedance parameters (Eq. 40)
    k_hand: float = 0.10           # Surgeon hand stiffness [N/cm]
    b_hand: float = 0.40           # Surgeon hand damping [N*s/cm]


@dataclass(frozen=True)
class DiscreteTeleopMatrices:
    """Exact discrete-time & continuous-time augmented state-space matrices (Eqs. 39-46)."""

    A: np.ndarray        # (6, 6) unknown to DD controller
    Bw: np.ndarray       # (6, 2) disturbance input matrix (known)
    Bu: np.ndarray       # (6, 2) unknown to DD controller
    C: np.ndarray        # (3, 6) user-defined performance output matrix
    Dw: np.ndarray       # (3, 2) user-defined performance feedthrough matrix
    D: np.ndarray        # (3, 2) control feedthrough (zeros)
    # Continuous-time augmented matrices (Eq. 46) for Appendix A Nominal CT baseline
    A_ct: np.ndarray     # (6, 6)
    Bw_ct: np.ndarray    # (6, 2)
    Bu_ct: np.ndarray    # (6, 2)
    C_ct: np.ndarray     # (3, 6)
    Dw_ct: np.ndarray    # (3, 2)


def build_teleop_matrices(cfg: TeleopPlantConfig) -> DiscreteTeleopMatrices:
    """Construct exact ZOH-discretized and continuous-time augmented teleoperation matrices."""
    g = cfg.accel_gain
    dv = cfg.viscous_damp
    Ts = cfg.dt

    # 4-state physical Master-Slave continuous-time model (Eq. 39)
    A0_ct = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, -dv, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, -dv],
    ], dtype=float)
    Br_ct = np.array([[0.0], [g], [0.0], [0.0]], dtype=float)
    Bd_ct = np.array([[0.0], [0.0], [0.0], [-g]], dtype=float)
    Bu0_ct = np.array([[0.0, 0.0], [g, 0.0], [0.0, 0.0], [0.0, g]], dtype=float)

    # Exact ZOH discretization via matrix exponential (Eq. 42)
    M_exp = np.zeros((8, 8), dtype=float)
    M_exp[:4, :4] = A0_ct * Ts
    M_exp[:4, 4:8] = np.hstack([Br_ct, Bd_ct, Bu0_ct]) * Ts
    E = expm(M_exp)
    A_bar = E[:4, :4]
    B_r = E[:4, 4:5]
    B_d = E[:4, 5:6]
    Bu_bar = E[:4, 6:8]

    # Exact tracking-error augmentation (Eqs. 43-44):
    #   e_m+ = e_m + Ts * (w_r - x_m),   e_s+ = e_s + Ts * (w_r - x_s)
    C_m = np.array([[-1.0, 0.0, 0.0, 0.0]], dtype=float)
    C_s = np.array([[0.0, 0.0, -1.0, 0.0]], dtype=float)
    C_1 = np.vstack([C_m, C_s])
    D_we = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=float)

    A = np.block([
        [np.eye(2), Ts * C_1],
        [np.zeros((4, 2)), A_bar],
    ])
    Bw = np.block([
        [Ts * D_we],
        [np.hstack([B_r, B_d])],
    ])
    Bu = np.vstack([np.zeros((2, 2)), Bu_bar])

    C = np.vstack([
        np.hstack([[cfg.eta1, 0.0], cfg.eta2 * C_m[0]]),
        np.hstack([[0.0, cfg.delta1], cfg.delta2 * C_s[0]]),
        np.zeros(6),
    ])
    Dw = np.array([
        [cfg.eta2, 0.0],
        [cfg.delta2, 0.0],
        [cfg.beta, -cfg.beta],
    ], dtype=float)
    D = np.zeros((3, 2), dtype=float)

    # Continuous-time augmented system (Eq. 46) for Appendix A Nominal CT H_inf comparison
    A_ct = np.block([
        [np.zeros((2, 2)), C_1],
        [np.zeros((4, 2)), A0_ct],
    ])
    Bw_ct = np.block([
        [D_we],
        [np.hstack([Br_ct, Bd_ct])],
    ])
    Bu_ct = np.vstack([np.zeros((2, 2)), Bu0_ct])
    eta_ct = cfg.eta1 + cfg.eta2
    del_ct = cfg.delta1 + cfg.delta2
    C_ct = np.vstack([
        np.hstack([[eta_ct, 0.0], 0.35 * C_m[0]]),
        np.hstack([[0.0, del_ct], 0.35 * C_s[0]]),
        np.zeros(6),
    ])
    Dw_ct = np.array([
        [0.0, 0.0],
        [0.0, 0.0],
        [cfg.beta, -cfg.beta],
    ], dtype=float)

    return DiscreteTeleopMatrices(
        A=A, Bw=Bw, Bu=Bu, C=C, Dw=Dw, D=D,
        A_ct=A_ct, Bw_ct=Bw_ct, Bu_ct=Bu_ct, C_ct=C_ct, Dw_ct=Dw_ct,
    )


def tissue_stiffness_profile(scan_mm: float) -> Tuple[float, float, float]:
    """Return spatially varying (k_e [N/cm], b_e [N*s/cm], tumor_prob in [0, 1]).

    Models a 60 mm lateral laparoscopic palpation sweep across living liver:
      - scan_mm in [-30, -10]: soft healthy liver parenchyma (k_e = 0.38 N/cm)
      - scan_mm in [ -4, +14]: hidden sub-surface stiff fibrotic tumor nodule
                               centered at +5.0 mm (peak k_e = 1.28 N/cm, 3.4x stiffer!)
      - scan_mm in [+20, +30]: return to soft parenchyma margin (k_e = 0.42 N/cm)
    """
    tumor_gauss = float(np.exp(-0.5 * ((scan_mm - 5.0) / 7.2) ** 2))
    k_e = 0.38 + 0.90 * tumor_gauss
    b_e = 0.06 + 0.12 * tumor_gauss
    return k_e, b_e, tumor_gauss


@dataclass(frozen=True)
class SurgicalPalpationScenario:
    """Scenario definition for closed-loop bilateral palpation experiments."""

    name: str
    title: str
    duration_s: float
    mode: str   # 'uniform_benchmark', 'tumor_palpation', 'stress_jolt'

    def forces_and_scan(
        self, t: float, x: np.ndarray, cfg: TeleopPlantConfig
    ) -> Tuple[float, float, float, float, float, float, str]:
        """Compute (r_h, f_h, f_e, scan_mm, k_e, tumor_prob, phase_label) at time t."""
        xm, vm, xs, vs = float(x[2]), float(x[3]), float(x[4]), float(x[5])

        if self.mode == "uniform_benchmark":
            # Exact Case Study 1 counterpart (Eqs. 40-41): uniform tissue k_e=1.0, b_e=0.1
            rh = 0.95 if (1.0 <= t <= 30.0) else 0.0
            k_e, b_e, t_prob = 1.00, 0.10, 0.0
            scan_mm = 0.0
            f_h = rh - (cfg.k_hand * xm + cfg.b_hand * vm)
            f_e = k_e * xs + b_e * vs
            phase = "UNIFORM TISSUE FORCE REFLECTION" if rh > 0 else "IDLE"
            return rh, f_h, f_e, scan_mm, k_e, t_prob, phase

        if self.mode == "tumor_palpation":
            # Hero 3D video scenario (30 s active palpation sweep after blind calibration):
            #   0-3.0s:  Pre-contact free-air approach & initial touch
            #   3.0-11s: Soft liver parenchyma palpation (scan -24 -> -8 mm)
            #   11-22s:  Sweep over hidden stiff fibrotic tumor nodule (scan -8 -> +16 mm)
            #   22-27s:  Deep palpation + respiratory heave jolt at tumor margin (+16 -> +24 mm)
            #   27-30s:  Gentle retraction back to safe zero depth
            if t < 3.0:
                scan_mm = -24.0
                rh = 0.42 * (1.0 - np.exp(-max(t - 0.5, 0.0) / 0.55)) if t >= 0.5 else 0.0
                k_e, b_e, t_prob = 0.0, 0.02, 0.0
                d_jolt = 0.0
                phase = "PRE-CONTACT FREE-SPACE SYNC"
            elif t < 11.0:
                frac = (t - 3.0) / 8.0
                scan_mm = -24.0 + 16.0 * frac
                rh = 0.78 + 0.09 * np.sin(2.0 * np.pi * 0.25 * (t - 3.0))
                k_e, b_e, t_prob = tissue_stiffness_profile(scan_mm)
                d_jolt = 0.0
                phase = "SOFT LIVER PARENCHYMA PALPATION"
            elif t < 22.0:
                frac = (t - 11.0) / 11.0
                scan_mm = -8.0 + 24.0 * frac
                rh = 0.82 + 0.06 * np.sin(2.0 * np.pi * 0.22 * (t - 11.0))
                k_e, b_e, t_prob = tissue_stiffness_profile(scan_mm)
                d_jolt = 0.0
                phase = "HIDDEN STIFF TUMOR DETECTED!" if t_prob > 0.45 else "TUMOR MARGIN TRANSITION"
            elif t < 27.0:
                frac = (t - 22.0) / 5.0
                scan_mm = 16.0 + 8.0 * frac
                rh = 0.94
                k_e, b_e, t_prob = tissue_stiffness_profile(scan_mm)
                # Respiratory heave disturbance pulse keeping ||w||_2 <= w_op_max = 1.35 N
                d_jolt = 0.22 * np.sin(2.0 * np.pi * 0.55 * (t - 22.0))
                phase = "DEEP PALPATION + RESPIRATORY JOLT"
            else:
                scan_mm = 24.0
                rh = 0.94 * float(np.exp(-(t - 27.0) / 0.65))
                k_e, b_e, t_prob = tissue_stiffness_profile(scan_mm)
                d_jolt = 0.0
                phase = "SAFE RETRACTION"

            f_h = rh - (cfg.k_hand * xm + cfg.b_hand * vm)
            f_e = k_e * max(xs, 0.0) + b_e * vs + d_jolt
            return rh, f_h, f_e, scan_mm, k_e, t_prob, phase

        if self.mode == "stress_jolt":
            # Aggressive step + multi-frequency respiratory disturbance stress-test (||w||_2 <= 1.35 N)
            rh = 0.82 if (1.0 <= t <= 22.0) else 0.0
            scan_mm = 5.0   # Directly atop stiff fibrotic tumor core!
            k_e, b_e, t_prob = tissue_stiffness_profile(scan_mm)
            d_jolt = 0.16 * np.sin(2.0 * np.pi * 0.65 * t) if (6.0 <= t <= 16.0) else 0.0
            f_h = rh - (cfg.k_hand * xm + cfg.b_hand * vm)
            f_e = k_e * max(xs, 0.0) + b_e * vs + d_jolt
            phase = "HARD STIFF-TUMOR + JOLT STRESS TEST"
            return rh, f_h, f_e, scan_mm, k_e, t_prob, phase

        if self.mode == "showdown_stress":
            # Head-to-head high-stress clinical palpation showdown (18.0 s) on Phantom-class
            # micro-haptic limits (u_max = 3.5 N, x_max = 15.0 mm, w_op = 1.15 N):
            #   0.0-1.2s:  Initial approach & soft touch
            #   1.2-5.5s:  Firm surgeon push across soft liver parenchyma (-22 -> -8 mm)
            #   5.5-11.5s: Sweep across hidden stiff fibrotic tumor nodule (-8 -> +14 mm, 5.5x stiffer)
            #   11.5-15.8s: Deep margin palpation + sudden patient respiratory cough heave (+14 -> +22 mm)
            #   15.8-18.0s: Smooth retraction
            if t < 1.2:
                rh = 0.55 * (1.0 - float(np.exp(-max(t - 0.1, 0.0) / 0.35))) if t >= 0.1 else 0.0
                scan_mm = -22.0
                d_jolt = 0.0
                phase = "INITIAL CONTACT & APPROACH"
            elif t < 5.5:
                rh = 1.04 + 0.05 * float(np.sin(2.0 * np.pi * 0.35 * (t - 1.2)))
                scan_mm = -22.0 + 14.0 * ((t - 1.2) / 4.3)
                d_jolt = 0.0
                phase = "SOFT LIVER PALPATION"
            elif t < 11.5:
                rh = 0.94 + 0.04 * float(np.sin(2.0 * np.pi * 0.30 * (t - 5.5)))
                scan_mm = -8.0 + 22.0 * ((t - 5.5) / 6.0)
                d_jolt = 0.0
                phase = "HIDDEN STIFF TUMOR DETECTED!"
            elif t < 15.8:
                rh = 1.06
                scan_mm = 14.0 + 8.0 * ((t - 11.5) / 4.3)
                d_jolt = -0.32 * float(np.sin(2.0 * np.pi * 0.65 * (t - 11.5)))
                phase = "RESPIRATORY HEAVE STRESS JOLT"
            else:
                rh = 1.06 * float(np.exp(-(t - 15.8) / 0.5))
                scan_mm = 22.0
                d_jolt = 0.0
                phase = "SAFE RETRACTION"

            t_prob = float(np.exp(-0.5 * ((scan_mm - 5.0) / 7.2) ** 2))
            k_e = 0.16 + 0.72 * t_prob    # 0.16 -> 0.88 N/cm (5.5x stiffness jump!)
            b_e = 0.03 + 0.10 * t_prob
            if 5.5 <= t < 11.5 and t_prob <= 0.45:
                phase = "TUMOR MARGIN TRANSITION"
            f_h = rh - (cfg.k_hand * xm + cfg.b_hand * vm)
            f_e = k_e * max(xs, 0.0) + b_e * vs + d_jolt
            return rh, f_h, f_e, scan_mm, k_e, t_prob, phase

        raise ValueError(f"Unknown palpation scenario mode: {self.mode}")


def showdown_plant_config() -> TeleopPlantConfig:
    """Tight Phantom-Omni-class micro-haptic limits for the Head-to-Head Stress Showdown."""
    return TeleopPlantConfig(
        x_max_cm=1.50,      # Hard 15.0 mm tissue perforation depth floor
        u_max_n=3.50,       # Hard +/-3.5 N micro-haptic motor ceiling (3D Systems Touch class)
        w_op_max=1.15,      # Certified operational disturbance norm bound [N]
        w_cal_max=0.03,     # Pre-contact blind calibration disturbance bound [N]
    )


def build_palpation_scenario(name: str) -> SurgicalPalpationScenario:
    """Construct one of the surgical palpation teleoperation scenarios."""
    if name == "uniform_benchmark":
        return SurgicalPalpationScenario(
            name=name,
            title="Case 1: Uniform Tissue Reference & Bilateral Force Tracking (Paper Benchmark)",
            duration_s=30.0,
            mode="uniform_benchmark",
        )
    if name == "tumor_palpation":
        return SurgicalPalpationScenario(
            name=name,
            title="Case 2: Haptic Surgical Palpation Across Soft Parenchyma & Hidden Stiff Tumor",
            duration_s=30.0,
            mode="tumor_palpation",
        )
    if name == "stress_jolt":
        return SurgicalPalpationScenario(
            name=name,
            title="Case 3: Stiff-Tumor Impact & Respiratory Disturbance Bound Stress-Test",
            duration_s=26.0,
            mode="stress_jolt",
        )
    if name == "showdown_stress":
        return SurgicalPalpationScenario(
            name=name,
            title="Head-to-Head Stress Showdown: Classical Unconstrained LQR vs. Theorem 1 DD-Hinf",
            duration_s=18.0,
            mode="showdown_stress",
        )
    raise ValueError(f"Unknown scenario '{name}'")


def config_summary(cfg: TeleopPlantConfig) -> Dict[str, object]:
    return {
        "dt_s": cfg.dt,
        "accel_gain_cm_s2_per_N": cfg.accel_gain,
        "viscous_damp_1_per_s": cfg.viscous_damp,
        "weights": {
            "eta1": cfg.eta1, "eta2": cfg.eta2,
            "delta1": cfg.delta1, "delta2": cfg.delta2, "beta": cfg.beta,
        },
        "x_max_mm": cfg.x_max_cm * 10.0,
        "u_max_N": cfg.u_max_n,
        "w_op_max_N": cfg.w_op_max,
        "w_cal_max_N": cfg.w_cal_max,
    }
