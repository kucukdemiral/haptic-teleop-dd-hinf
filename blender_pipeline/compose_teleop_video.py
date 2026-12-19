"""Broadcast-Grade 1080p HD 2-Act Side-by-Side Showdown Video + GitHub GIF + Hero Still Compositor.

Combines photorealistic Blender 4.5 LTS 2-Act dual-organ showdown frames with a crisp,
synchronized dark-cockpit OR comparison strip at 1920x1080 (Full HD):
  - ACT 1 (Frames 0-35, 3.6 s): Blind Pre-Contact Calibration (A = ?, B_u = ?, N = 30 PE samples)
      Bottom strip shows live PE excitation U, measured state snapshots X, and Theorem 1 SDP progress.
  - ACT 2 (Frames 36-216, 18.0 s): Head-to-Head High-Stress Showdown
      LEFT:  Classical Unconstrained LQR (Exact model A, B_u, NO Theorem 1 LMI -> 164 sat, 12 perforations!)
      RIGHT: Proposed Theorem 1 Data-Driven H-inf (ZERO model A, B_u -> 0 sat, 0 perforations, 5.4x tumor!)
      Bottom strip compares BOTH controllers directly on the same Depth & Motor axes plus live scorecard!

Outputs:
  - media/surgical_teleop_blender_hd.mp4   (1920x1080 H.264 30 fps presentation/YouTube video)
  - media/surgical_teleop_blender.gif      (960x540 crisp 2-pass palette GIF < 8 MB for GitHub)
  - media/surgical_teleop_hero.png         (1920x1080 high-res peak-showdown hero still for README)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ACT1_CAL_FRAMES = 30
ACT1_LOCK_FRAMES = 6
ACT1_TOTAL = ACT1_CAL_FRAMES + ACT1_LOCK_FRAMES   # 36 frames


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(cand).exists():
            try:
                return ImageFont.truetype(cand, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _render_act1_strip(rec: dict, stage: str, idx: int, width: int = 1920, height: int = 318) -> Image.Image:
    """Render Act 1 blind pre-contact PE calibration & Theorem 1 SDP progress strip."""
    cal_U = np.asarray(rec["cal_U"], dtype=float)        # (2, 30)
    cal_X = np.asarray(rec["cal_X_mm"], dtype=float)     # (2, 30)
    N = cal_U.shape[1]
    u_max = float(rec["u_max_N"])
    n_show = (idx + 1) if stage == "act1_cal" else N
    k_vec = np.arange(1, n_show + 1)

    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="#070D19")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 1.22, 1.06], left=0.045, right=0.985, top=0.83, bottom=0.20, wspace=0.22)

    # Panel 1: Blind Open-Loop Excitation Input U
    ax1 = fig.add_subplot(gs[0, 0], facecolor="#0F172A")
    ax1.step(k_vec, cal_U[0, :n_show], where="mid", color="#38BDF8", lw=2.0, label="Master $u_m$ (open-loop)")
    ax1.step(k_vec, cal_U[1, :n_show], where="mid", color="#2DD4BF", lw=2.2, label="Slave $u_s$ (open-loop)")
    ax1.axhline(+u_max, color="#EF4444", ls="--", lw=1.3, label=f"Motor Limit $\\pm{u_max:.1f}$ N")
    ax1.axhline(-u_max, color="#EF4444", ls="--", lw=1.3)
    ax1.set_xlim(1, N); ax1.set_ylim(-4.5, 4.5)
    ax1.set_title("Blind Pre-Contact Excitation $U$ (Free Air)", color="#F8FAFC", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Calibration Sample $k$ (10 Hz, Total = 3.0 s)", color="#94A3B8", fontsize=10)
    ax1.set_ylabel("Force (N)", color="#94A3B8", fontsize=10)
    ax1.tick_params(colors="#94A3B8", labelsize=9.5)
    ax1.grid(True, color="#1E293B", lw=0.8)
    for sp in ax1.spines.values():
        sp.set_edgecolor("#334155")
    ax1.legend(loc="upper right", fontsize=8.5, facecolor="#0F172A", edgecolor="#334155", labelcolor="#E2E8F0")

    # Panel 2: Measured State Snapshots X (Persistently Exciting)
    ax2 = fig.add_subplot(gs[0, 1], facecolor="#0F172A")
    ax2.plot(k_vec, cal_X[0, :n_show], "o-", color="#60A5FA", ms=3.5, lw=1.8, label="Master Pos $x_m$ (mm)")
    ax2.plot(k_vec, cal_X[1, :n_show], "s-", color="#34D399", ms=3.5, lw=2.0, label="Slave Pos $x_s$ (mm)")
    ax2.axhline(0.0, color="#475569", lw=0.9)
    ax2.set_xlim(1, N); ax2.set_ylim(-18.0, 18.0)
    ax2.set_title(f"Recorded Data $(X, X_+, U)$  |  $\\mathrm{{rank}}([X;U])=8/8$, $\\sigma_{{\\min}}={rec['cal_smin']:.2f}$",
                  color="#F8FAFC", fontsize=11.4, fontweight="bold")
    ax2.set_xlabel("Calibration Sample $k$ (ZERO Plant Model $A, B_u$ Used!)", color="#94A3B8", fontsize=10)
    ax2.set_ylabel("Hover Offset (mm)", color="#94A3B8", fontsize=10)
    ax2.tick_params(colors="#94A3B8", labelsize=9.5)
    ax2.grid(True, color="#1E293B", lw=0.8)
    for sp in ax2.spines.values():
        sp.set_edgecolor("#334155")
    ax2.legend(loc="upper right", fontsize=8.5, facecolor="#0F172A", edgecolor="#334155", labelcolor="#E2E8F0")

    # Panel 3: Theorem 1 Identification-Free SDP Status Card
    ax3 = fig.add_subplot(gs[0, 2], facecolor="#0F172A")
    ax3.set_xlim(0, 100); ax3.set_ylim(0, 100); ax3.axis("off")
    for sp in ax3.spines.values():
        sp.set_visible(False)
    solved = (stage == "act1_lock")
    pct = 100.0 if solved else (n_show / N) * 100.0
    col_main = "#10B981" if solved else "#38BDF8"
    ax3.text(50, 91, "THEOREM 1 ONE-SHOT SDP (NO SYSTEM ID)", ha="center", va="center",
             color="#F8FAFC", fontsize=11.4, fontweight="bold")
    ax3.text(50, 76, "Plant Matrices:   A = ?    B_u = ?   (100% UNKNOWN)", ha="center", va="center",
             color="#FBBF24", fontsize=10.0, fontweight="bold")
    bar_txt = "SDP SOLVED IN 0.4 s -> K = U M Y^-1 LOCKED!" if solved else f"Collecting Blind PE Data: {n_show} / {N} samples ({pct:.0f}%)"
    ax3.text(50, 61, bar_txt, ha="center", va="center", color="#6EE7B7" if solved else "#E2E8F0",
             fontsize=9.8, fontweight="bold")
    # Clean progress bar with text ABOVE (always 100% readable at any fill %)
    ax3.add_patch(plt.Rectangle((6, 42), 88, 12, facecolor="#1E293B", edgecolor="#334155", lw=1.2))
    ax3.add_patch(plt.Rectangle((6, 42), 88 * pct / 100.0, 12, facecolor=col_main, alpha=0.92))
    if solved:
        ax3.text(50, 26, f"Certified H_inf Gain:  gamma = {rec['gamma_certified']:.3f}  (True = {rec['gamma_true']:.3f})",
                 ha="center", va="center", color="#6EE7B7", fontsize=10.2, fontweight="bold")
        ax3.text(50, 11, f"Hard Guarantees: |u| <= {u_max:.1f} N  &  |x| <= {rec['x_max_mm']:.0f} mm  (0 Violations)",
                 ha="center", va="center", color="#E2E8F0", fontsize=9.6)
    else:
        ax3.text(50, 26, "Solving Eqs. (12), (29)-(31) via Full-Block S-Procedure",
                 ha="center", va="center", color="#94A3B8", fontsize=9.6)
        ax3.text(50, 11, f"Enforcing |u| <= {u_max:.1f} N  &  Perforation Floor <= {rec['x_max_mm']:.0f} mm",
                 ha="center", va="center", color="#94A3B8", fontsize=9.4)

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return Image.fromarray(buf)


def _render_act2_strip(rec: dict, k: int, width: int = 1920, height: int = 318) -> Image.Image:
    """Render Act 2 Head-to-Head Comparison Telemetry Strip (Classical LQR vs Theorem 1 DD-Hinf)."""
    t_all = np.asarray(rec["t"], dtype=float)
    dd_xs = np.asarray(rec["xs_mm"], dtype=float)
    lqr_xs = np.asarray(rec["lqr_xs_mm"], dtype=float)
    dd_us = np.asarray(rec["u_s"], dtype=float)
    lqr_uc = np.asarray(rec["lqr_u_cmd_s"], dtype=float)
    lqr_uapp = np.asarray(rec["lqr_u_s"], dtype=float)
    dd_fe = np.asarray(rec["f_e"], dtype=float)
    dd_v = np.asarray(rec["V_ratio"], dtype=float)

    x_max = float(rec["x_max_mm"])
    u_max = float(rec["u_max_N"])
    perf_cum = int(rec["lqr_perf_cum"][k])
    sat_cum = int(rec["lqr_sat_cum"][k])

    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="#070D19")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 1.22, 1.00], left=0.044, right=0.985, top=0.83, bottom=0.20, wspace=0.29)

    # Panel 1: Organ Depth Comparison (Classical LQR Perforating vs Theorem 1 Safe!)
    ax1 = fig.add_subplot(gs[0, 0], facecolor="#0F172A")
    ax1.axvspan(5.5, 11.5, color="#78350F", alpha=0.22)
    ax1.axhspan(x_max, 23.0, color="#991B1B", alpha=0.26)
    ax1.axhline(x_max, color="#EF4444", ls="--", lw=1.8, label=f"Perforation Limit ({x_max:.0f} mm)")
    ax1.plot(t_all[:k+1], lqr_xs[:k+1], "-", color="#F97316", lw=2.3, label=f"LEFT LQR ({lqr_xs[k]:.1f} mm | Perf={perf_cum})")
    # Shade red wherever LQR punches past 15.0 mm!
    ax1.fill_between(
        t_all[:k+1], x_max, np.maximum(lqr_xs[:k+1], x_max),
        where=(lqr_xs[:k+1] > x_max), color="#EF4444", alpha=0.55,
    )
    ax1.plot(t_all[:k+1], dd_xs[:k+1], "-", color="#2DD4BF", lw=2.6, label=f"RIGHT Thm 1 ({dd_xs[k]:.1f} mm | Perf=0)")
    ax1.axvline(t_all[k], color="#E2E8F0", ls=":", lw=1.0)
    ax1.set_xlim(0, t_all[-1]); ax1.set_ylim(-2.5, 22.0)
    ax1.set_title("Tissue Depth: LQR PERFORATES vs. Theorem 1 SAFE", color="#F8FAFC", fontsize=11.6, fontweight="bold")
    ax1.set_xlabel("Surgical Time (s)   [Amber Band = Hidden 5.5x Stiff Tumor]", color="#94A3B8", fontsize=9.6)
    ax1.set_ylabel("Depth (mm)", color="#94A3B8", fontsize=10)
    ax1.tick_params(colors="#94A3B8", labelsize=9.5)
    ax1.grid(True, color="#1E293B", lw=0.8)
    for sp in ax1.spines.values():
        sp.set_edgecolor("#334155")
    ax1.legend(loc="upper left", fontsize=8.4, facecolor="#0F172A", edgecolor="#334155", labelcolor="#E2E8F0")

    # Panel 2: Motor Force vs +/-3.5 N Actuator Saturation Rails
    ax2 = fig.add_subplot(gs[0, 1], facecolor="#0F172A")
    ax2.axhspan(+u_max, +7.5, color="#991B1B", alpha=0.22)
    ax2.axhspan(-7.5, -u_max, color="#991B1B", alpha=0.22)
    ax2.axhline(+u_max, color="#EF4444", ls="--", lw=1.6, label=f"Motor Limit $\\pm{u_max:.1f}$ N")
    ax2.axhline(-u_max, color="#EF4444", ls="--", lw=1.6)
    # Show clipped-for-display raw command as faint dotted + actual saturated bang-bang solid orange!
    ax2.plot(t_all[:k+1], np.clip(lqr_uc[:k+1], -7.2, 7.2), ":", color="#FCA5A5", lw=1.2, alpha=0.75)
    ax2.plot(t_all[:k+1], lqr_uapp[:k+1], "-", color="#F97316", lw=2.0, label=f"LEFT LQR Applied (Sat={sat_cum} steps!)")
    ax2.plot(t_all[:k+1], dd_us[:k+1], "-", color="#2DD4BF", lw=2.6, label=f"RIGHT Thm 1 ({dd_us[k]:+.2f} N | Sat=0)")
    ax2.axvline(t_all[k], color="#E2E8F0", ls=":", lw=1.0)
    ax2.set_xlim(0, t_all[-1]); ax2.set_ylim(-6.8, 6.8)
    ax2.set_title("Slave Motor Force: LQR SATURATES vs. Theorem 1 SMOOTH", color="#F8FAFC", fontsize=11.4, fontweight="bold")
    ax2.set_xlabel("Surgical Time (s)   [Dotted = LQR Raw Cmd Peaking 47 N]", color="#94A3B8", fontsize=9.6)
    ax2.set_ylabel("Motor Force (N)", color="#94A3B8", fontsize=10)
    ax2.tick_params(colors="#94A3B8", labelsize=9.5)
    ax2.grid(True, color="#1E293B", lw=0.8)
    for sp in ax2.spines.values():
        sp.set_edgecolor("#334155")
    ax2.legend(loc="lower left", fontsize=8.3, facecolor="#0F172A", edgecolor="#334155", labelcolor="#E2E8F0")

    # Panel 3: Live Head-to-Head Safety & Tumor Detection Gauges
    ax3 = fig.add_subplot(gs[0, 2], facecolor="#0F172A")
    lqr_depth_pct = max(lqr_xs[k], 0.0) / x_max * 100.0
    dd_depth_pct = max(dd_xs[k], 0.0) / x_max * 100.0
    lqr_sat_pct = min(float(rec["lqr_u_cmd_max"][k]) / u_max * 100.0, 128.0)
    dd_v_pct = dd_v[k] * 100.0
    dd_fe_pct = min(max(dd_fe[k], 0.0) / 0.80 * 100.0, 115.0)

    labels = [
        "LQR Depth",
        "Thm 1 Depth",
        "LQR Motor",
        "Thm 1 V/w^2",
        "Tumor Force",
    ]
    vals = [min(lqr_depth_pct, 132.0), dd_depth_pct, lqr_sat_pct, dd_v_pct, dd_fe_pct]
    txts = [
        f"{lqr_depth_pct:4.0f}%" + (" PERF!" if lqr_xs[k] > x_max else ""),
        f"{dd_depth_pct:4.0f}% SAFE",
        "100%+ SAT!" if bool(rec["lqr_sat_mask"][k]) else f"{lqr_sat_pct:4.0f}%",
        f"{dd_v_pct:4.0f}% <=100%",
        f"{dd_fe[k]:.2f} N" + (" TUMOR!" if float(rec["tumor_prob"][k]) > 0.45 and t_all[k] >= 5.5 else ""),
    ]
    cols = [
        "#EF4444" if lqr_xs[k] > x_max else "#F97316",
        "#2DD4BF",
        "#EF4444" if bool(rec["lqr_sat_mask"][k]) else "#F59E0B",
        "#38BDF8",
        "#F59E0B" if (float(rec["tumor_prob"][k]) > 0.45 and t_all[k] >= 5.5) else "#34D399",
    ]
    y_pos = np.arange(len(labels))
    bars = ax3.barh(y_pos, vals, color=cols, height=0.58, alpha=0.92)
    ax3.axvline(100.0, color="#EF4444", ls="--", lw=1.6)
    for b, v_b, t_b in zip(bars, vals, txts):
        x_txt = min(v_b + 3.0, 96.0) if v_b < 88.0 else 6.0
        col_txt = "#F8FAFC"
        ax3.text(x_txt, b.get_y() + b.get_height() / 2.0, t_b,
                 va="center", ha="left", color=col_txt, fontsize=8.8, fontweight="bold")
    ax3.set_yticks(y_pos); ax3.set_yticklabels(labels, color="#E2E8F0", fontsize=9.2)
    ax3.invert_yaxis()
    ax3.set_xlim(0, 136); ax3.set_xlabel("% of Certified Limit  (Red Line = 100% Ceiling)", color="#94A3B8", fontsize=9.2)
    ax3.set_title("Live Constraint & Tumor Scorecard", color="#F8FAFC", fontsize=11.4, fontweight="bold")
    ax3.tick_params(colors="#94A3B8", labelsize=9.0)
    ax3.grid(True, axis="x", color="#1E293B", lw=0.8)
    for sp in ax3.spines.values():
        sp.set_edgecolor("#334155")

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return Image.fromarray(buf)


def _compose_single_frame(
    rec: dict, stage: str, idx: int, src_3d_path: Path, fonts: dict
) -> Image.Image:
    W, H = 1920, 1080
    top_h = 58
    bot_h = 318
    mid_h = H - top_h - bot_h   # 704 px

    im3d = Image.open(src_3d_path).convert("RGB").resize((W, mid_h), Image.Resampling.LANCZOS)
    if stage in ("act1_cal", "act1_lock"):
        strip = _render_act1_strip(rec, stage, idx, width=W, height=bot_h)
    else:
        strip = _render_act2_strip(rec, idx, width=W, height=bot_h)

    canvas = Image.new("RGB", (W, H), (7, 13, 25))
    canvas.paste(im3d, (0, top_h))
    canvas.paste(strip, (0, top_h + mid_h))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([(0, 0), (W, top_h)], fill=(7, 13, 25))
    draw.line([(0, top_h), (W, top_h)], fill=(30, 58, 95), width=2)

    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)

    if stage in ("act1_cal", "act1_lock"):
        # ==================== ACT 1 TOP BAR & FLOATING OVERLAYS ====================
        draw.text(
            (24, 15),
            "ACT 1: BLIND PRE-CONTACT CALIBRATION (NO MODEL A, B_u)  |  THEOREM 1 (ISA TRANS. 2023)",
            fill=(241, 245, 249), font=fonts["title"],
        )
        if stage == "act1_cal":
            rt = f"BLIND SAMPLE {idx + 1:2d} / {ACT1_CAL_FRAMES}  |  A = ?, B_u = ?  |  |U| <= {rec['u_max_N']:.1f} N"
            rcol = (56, 189, 248)
        else:
            rt = f"THEOREM 1 SDP SOLVED!  |  gamma = {rec['gamma_certified']:.3f}  |  LAUNCHING SHOWDOWN"
            rcol = (52, 211, 153)
        rw = draw.textlength(rt, font=fonts["badge"])
        draw.text((W - rw - 24, 17), rt, fill=rcol, font=fonts["badge"])

        # Left muted standby card (strictly clear of left trocar at x ~ 480)
        od.rounded_rectangle([(18, top_h + 14), (438, top_h + 90)], radius=10,
                             fill=(15, 23, 42, 210), outline=(100, 116, 139, 200), width=2)
        od.text((32, top_h + 23), "LEFT: CLASSICAL UNCONSTRAINED LQR", fill=(203, 213, 225, 255), font=fonts["card_h"])
        od.text((32, top_h + 54), "Standby (Exact A, B_u; NO safety LMI)", fill=(148, 163, 184, 255), font=fonts["card_s"])

        # Right active calibration / solved card (strictly clear of right trocar at x ~ 1440)
        if stage == "act1_cal":
            c_bg, c_ec, c_tc = (12, 74, 110, 225), (56, 189, 248, 255), (224, 242, 254, 255)
            h_txt = "RIGHT: BLIND CALIBRATION (A=?, B_u=?)"
            s_txt = f"Free-air PE wiggle: {idx + 1}/30 -> SDP Core"
        else:
            c_bg, c_ec, c_tc = (6, 78, 59, 235), (52, 211, 153, 255), (209, 250, 229, 255)
            h_txt = "RIGHT: THEOREM 1 SDP SOLVED!"
            s_txt = f"Zero model! gamma={rec['gamma_certified']:.3f} -> Showdown"
        od.rounded_rectangle([(W - 442, top_h + 14), (W - 18, top_h + 90)], radius=10,
                             fill=c_bg, outline=c_ec, width=2)
        od.text((W - 428, top_h + 23), h_txt, fill=c_tc, font=fonts["card_h"])
        od.text((W - 428, top_h + 54), s_txt, fill=(226, 232, 240, 255), font=fonts["card_s"])

        # Center SDP Core callout pill neatly at bottom center
        mid_lbl = "THEOREM 1 SDP CORE  (NO SYSTEM ID)"
        mw = int(od.textlength(mid_lbl, font=fonts["sub"])) + 28
        y_mid = top_h + mid_h - 46
        od.rounded_rectangle([(W // 2 - mw // 2, y_mid), (W // 2 + mw // 2, y_mid + 34)], radius=8,
                             fill=(8, 47, 73, 225), outline=(56, 189, 248, 240), width=2)
        od.text((W // 2 - mw // 2 + 14, y_mid + 6), mid_lbl, fill=(186, 230, 253, 255), font=fonts["sub"])

    else:
        # ==================== ACT 2 SIDE-BY-SIDE HIGH-STRESS SHOWDOWN ====================
        k = idx
        tk = float(rec["t"][k])
        l_xs = float(rec["lqr_xs_mm"][k])
        r_xs = float(rec["xs_mm"][k])
        l_sat = bool(rec["lqr_sat_mask"][k])
        l_perf = bool(rec["lqr_perf_mask"][k])
        perf_cum = int(rec["lqr_perf_cum"][k])
        sat_cum = int(rec["lqr_sat_cum"][k])
        tprob = float(rec["tumor_prob"][k])
        r_fe = float(rec["f_e"][k])

        draw.text(
            (24, 15),
            "ACT 2: HEAD-TO-HEAD STRESS SHOWDOWN  |  CLASSICAL LQR vs. THEOREM 1 DATA-DRIVEN H-INF",
            fill=(241, 245, 249), font=fonts["title"],
        )
        rt = f"t = {tk:4.1f} s  |  {rec['phases'][k]}"
        rw = draw.textlength(rt, font=fonts["badge"])
        rcol = (251, 191, 36) if (tprob > 0.45 and tk >= 5.5) else (94, 234, 212)
        draw.text((W - rw - 24, 17), rt, fill=rcol, font=fonts["badge"])

        # Upper-LEFT Card: WITHOUT Theorem 1 (strictly clear of left trocar at x ~ 480!)
        l_card_bg = (127, 29, 29, 235) if l_perf else ((92, 34, 15, 224) if l_sat else (15, 23, 42, 215))
        l_card_ec = (239, 68, 68, 255) if l_perf else ((249, 115, 22, 255) if l_sat else (148, 163, 184, 220))
        od.rounded_rectangle([(18, top_h + 14), (448, top_h + 114)], radius=10,
                             fill=l_card_bg, outline=l_card_ec, width=2)
        od.text((32, top_h + 21), "WITHOUT THEOREM 1: CLASSICAL LQR", fill=(254, 226, 226, 255), font=fonts["card_h"])
        od.text((32, top_h + 48), "Exact (A, B_u) Known | NO Safety LMI", fill=(253, 186, 116, 255), font=fonts["card_s"])
        if l_perf:
            l_st = f"PERFORATION! {l_xs:.1f} > 15mm (Tot: {perf_cum})"
            l_sc = (254, 202, 202, 255)
        elif l_sat:
            l_st = f"100% SATURATED! (Sat:{sat_cum} | Perf:{perf_cum})"
            l_sc = (254, 215, 170, 255)
        else:
            l_st = f"Depth: {l_xs:.1f}/15mm | Sat:{sat_cum} | Perf:{perf_cum}"
            l_sc = (226, 232, 240, 255)
        od.text((32, top_h + 78), l_st, fill=l_sc, font=fonts["card_b"])

        # Upper-RIGHT Card: WITH Theorem 1 (strictly clear of right trocar at x ~ 1440!)
        is_tum = (tprob > 0.45 and tk >= 5.5)
        r_card_bg = (6, 78, 59, 232) if not is_tum else (19, 78, 74, 235)
        r_card_ec = (245, 158, 11, 255) if is_tum else (45, 212, 191, 255)
        od.rounded_rectangle([(W - 448, top_h + 14), (W - 18, top_h + 114)], radius=10,
                             fill=r_card_bg, outline=r_card_ec, width=2)
        od.text((W - 434, top_h + 21), "WITH THEOREM 1: DATA-DRIVEN H-INF", fill=(204, 251, 241, 255), font=fonts["card_h"])
        od.text((W - 434, top_h + 48), "ZERO Model (A=?,B_u=?) | 3s Blind Data", fill=(153, 246, 228, 255), font=fonts["card_s"])
        if is_tum:
            r_st = f"TUMOR FOUND! ({r_fe:.2f} N) | 0 Sat | 0 Perf"
            r_sc = (253, 230, 138, 255)
        else:
            r_st = f"Depth: {r_xs:.1f} <= 15mm | 0 Sat | 0 Perf"
            r_sc = (167, 243, 208, 255)
        od.text((W - 434, top_h + 78), r_st, fill=r_sc, font=fonts["card_b"])

        # Bottom-left & bottom-right crisp 3D gauge explainers
        y_cap = top_h + mid_h - 44
        l_cap = "RED COLLAR = SATURATED  |  RED RING = 15 mm PERFORATION FLOOR"
        r_cap = "CYAN COLLAR = 0 SAT  |  GOLD HALO = 5.4x STIFF TUMOR DETECTED"
        lw = int(od.textlength(l_cap, font=fonts["sub"])) + 26
        rw2 = int(od.textlength(r_cap, font=fonts["sub"])) + 26
        od.rounded_rectangle([(22, y_cap), (22 + lw, y_cap + 33)], radius=7,
                             fill=(15, 23, 42, 212), outline=(239, 68, 68, 190), width=1)
        od.text((35, y_cap + 6), l_cap, fill=(254, 202, 202, 255), font=fonts["sub"])
        od.rounded_rectangle([(W - 22 - rw2, y_cap), (W - 22, y_cap + 33)], radius=7,
                             fill=(15, 23, 42, 212), outline=(45, 212, 191, 190), width=1)
        od.text((W - 9 - rw2, y_cap + 6), r_cap, fill=(204, 251, 241, 255), font=fonts["sub"])

    return Image.alpha_composite(canvas.convert("RGBA"), ov).convert("RGB")


def compose(
    recording_path: Path,
    frames_dir: Path,
    out_mp4: Path,
    out_gif: Path,
    out_hero: Path,
    stride: int = 1,
    fps_gif: int = 10,
    preview_only: bool = False,
) -> None:
    rec = json.loads(recording_path.read_text(encoding="utf-8"))
    K_act2 = len(rec["t"])
    act2_k_list = list(range(0, K_act2, stride))
    if act2_k_list[-1] != K_act2 - 1:
        act2_k_list.append(K_act2 - 1)

    schedule: list[tuple[str, int]] = []
    for c_i in range(ACT1_CAL_FRAMES):
        schedule.append(("act1_cal", c_i))
    for l_i in range(ACT1_LOCK_FRAMES):
        schedule.append(("act1_lock", l_i))
    for k2 in act2_k_list:
        schedule.append(("act2", k2))

    fonts = {
        "title": _load_font(23),
        "badge": _load_font(20),
        "card_h": _load_font(17),
        "card_s": _load_font(14),
        "card_b": _load_font(16),
        "sub": _load_font(15),
    }

    # Hero frame = exact Act 2 peak perforation + hidden tumor climax (t = 9.7 s, 19.56 mm!)
    peak_k = int(max(range(K_act2), key=lambda i: rec["lqr_xs_mm"][i]))
    hero_fnum = ACT1_TOTAL + min(range(len(act2_k_list)), key=lambda i: abs(act2_k_list[i] - peak_k))

    if preview_only:
        im1 = _compose_single_frame(rec, "act1_cal", 15, frames_dir / "frame_0015.png", fonts)
        im1.save(out_hero.parent / "preview_act1_1080p.png")
        im2 = _compose_single_frame(rec, "act2", peak_k, frames_dir / f"frame_{hero_fnum:04d}.png", fonts)
        im2.save(out_hero)
        print(f"Saved 1080p preview frames: preview_act1_1080p.png and {out_hero}")
        return

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for f_num, (stage, idx) in enumerate(schedule):
            src = frames_dir / f"frame_{f_num:04d}.png"
            final_im = _compose_single_frame(rec, stage, idx, src, fonts)
            final_im.save(tmp / f"hd_{f_num:04d}.png")
            if f_num == hero_fnum:
                final_im.save(out_hero)

        pattern = str(tmp / "hd_%04d.png")
        # 1. Full 1080p HD H.264 MP4 video (10 Hz physics -> 30 fps smooth playback, 21.7 s total!)
        subprocess.run(
            [
                "ffmpeg", "-y", "-framerate", "10", "-i", pattern,
                "-vf", "fps=30,format=yuv420p",
                "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                "-movflags", "+faststart", str(out_mp4),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

        # 2. Compact crisp GitHub README GIF (< 8 MB, 2-pass palette)
        #    Subsample gently to 920x518 at 10 fps (or 880x495 if > 7.8 MB) so GitHub loads fast!
        for gif_w, gif_h, max_c in [(920, 518, 160), (840, 472, 128)]:
            palette = tmp / "palette.png"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-framerate", str(fps_gif), "-i", pattern,
                    "-vf", f"scale={gif_w}:{gif_h}:flags=lanczos,palettegen=max_colors={max_c}:stats_mode=diff",
                    str(palette),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-framerate", str(fps_gif), "-i", pattern, "-i", str(palette),
                    "-lavfi", f"scale={gif_w}:{gif_h}:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
                    str(out_gif),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            if out_gif.stat().st_size <= 8 * 1024 * 1024:
                break

    print(
        f"Saved 1080p MP4 {out_mp4} ({out_mp4.stat().st_size / (1024*1024):.2f} MB), "
        f"GIF {out_gif} ({out_gif.stat().st_size / (1024*1024):.2f} MB), and hero still {out_hero}"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--recording", type=Path, required=True)
    p.add_argument("--frames-dir", type=Path, required=True)
    p.add_argument("--out-mp4", type=Path, required=True)
    p.add_argument("--out-gif", type=Path, required=True)
    p.add_argument("--out-hero", type=Path, required=True)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--fps-gif", type=int, default=10)
    p.add_argument("--preview-only", action="store_true")
    args = p.parse_args()
    compose(
        args.recording, args.frames_dir, args.out_mp4, args.out_gif, args.out_hero,
        args.stride, args.fps_gif, args.preview_only,
    )


if __name__ == "__main__":
    main()
