# Identification-Free Data-Driven $\mathcal{H}_\infty$ Control for Haptic Surgical Palpation Teleoperation

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Solvers: CVXPY | MOSEK | Clarabel](https://img.shields.io/badge/SDP-CVXPY%20%7C%20MOSEK%20%7C%20Clarabel-0D9488.svg)](https://www.cvxpy.org/)
[![3D Visuals: MuJoCo 3.5 + Blender 4.5](https://img.shields.io/badge/3D-MuJoCo%203.5%20%7C%20Blender%204.5-EA580C.svg)](https://www.blender.org/)
[![Theory: ISA Transactions 2023](https://img.shields.io/badge/ISA%20Transactions%202023-10.1016%2Fj.isatra.2023.01.030-1B365D.svg)](https://doi.org/10.1016/j.isatra.2023.01.030)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **100% identification-free, open-source Python (`CVXPY` + `Clarabel`/`MOSEK` + `MuJoCo 3.5` + `Blender 4.5 LTS`)** demonstration of **Data-Driven Constrained $\mathcal{H}_\infty$ Static State-Feedback Control** via the **Full-Block S-Procedure (FBSP)** and **Nested Controlled-Invariant Ellipsoids**, applied to **Master–Slave Haptic Surgical Palpation across soft liver parenchyma and a hidden sub-surface stiff fibrotic tumor nodule**.
>
> Based on the theoretical framework of:
> **İ. Küçükdemiral, H. Yazıcı, B. Görmüş, and G. P. Bevan**, *"Data-driven $\mathcal{H}_\infty$ control of constrained systems: An application to bilateral teleoperation system,"* **ISA Transactions**, vol. 137, pp. 23–34, 2023 ([DOI: 10.1016/j.isatra.2023.01.030](https://doi.org/10.1016/j.isatra.2023.01.030)).

---

## Photorealistic Blender 4.5 LTS 2-Act Side-by-Side Surgical Palpation Showdown

<p align="center">
  <img src="media/surgical_teleop_blender.gif" alt="Photorealistic Blender 4.5 2-Act Side-by-Side Showdown: Classical Unconstrained LQR vs. Theorem 1 Data-Driven H-infinity" width="100%">
</p>

> **Full 1080p HD Presentation Video (30 fps H.264):** Download or view [`media/surgical_teleop_blender_hd.mp4`](media/surgical_teleop_blender_hd.mp4) · **1080p Hero Still:** [`media/surgical_teleop_hero.png`](media/surgical_teleop_hero.png).

*100% genuine closed-loop physics rendered in Blender 4.5 LTS EEVEE Next on Phantom-Omni-class micro-haptic limits ($\lvert u \rvert \le 3.5\,\text{N}$, hard organ perforation floor $\lvert x \rvert \le 15.0\,\text{mm}$, $\bar{w} = 1.15\,\text{N}$):*
- **Act 1 (`0–3.6 s`) — Blind Pre-Contact Calibration ($A = ?, B_u = ?$):** The **right** probe hovers safely in air executing $N = 30$ persistently exciting open-loop pulses ($\lvert U \rvert \le 3.5\,\text{N}$, $\mathrm{rank}([X;U]) = 8/8$), streaming data packets into the center **Theorem 1 SDP Core** (`0.4 s` solve, $\gamma = 0.7135$, **zero plant identification**).
- **Act 2 (`3.6–21.7 s`) — Head-to-Head High-Stress Showdown (Identical Liver Beds, Push, $5.5\times$ Stiff Tumor & Respiratory Cough Heave):**
  - **LEFT Bed (*Without Theorem 1 — Classical Unconstrained LQR*):** Knows the **exact** open-table plant $(A, B_u)$ ($\rho(A+B_u K) = 0.548$), yet without Theorem 1's $\mathcal{H}_\infty$ disturbance robustness and hard LMI constraints it slams into **100% red motor saturation (`164` steps, peak raw command `47.0 N`)** and visibly **punches straight through the red `15.0 mm` perforation floor (`12` perforation steps, peak `19.56 mm` at `t = 9.7 s`!)**.
  - **RIGHT Bed (*With Theorem 1 — Identification-Free Data-Driven $\mathcal{H}_\infty$*):** Zero model $(A, B_u)$ — glides smoothly strictly above the red `15.0 mm` floor (**max `10.19 mm`**, **`0` perforations**, **`0` motor saturation**, $V(x)/\bar{w}^2 \le 0.78 \le 1.0$) while cleanly illuminating the golden AR halo on the **`5.4×` hidden tumor stiffness jump** (`0.13 N → 0.72 N`)!

---

## Reproducible 3D MuJoCo Dual-Station + Live Invariant Ellipsoid HUD

<p align="center">
  <img src="media/surgical_teleop_mujoco_hud.gif" alt="3D MuJoCo Dual-Station Surgical Palpation and Live Controlled-Invariant Ellipsoid HUD" width="100%">
</p>

*Out-of-the-box reproducible Python render (`MuJoCo 3.5` + `Matplotlib`):* Left shows the synchronized 3D Master Stylus and Remote Slave Organ Bed; top-right tracks live bilateral haptic force reflection ($f_h, f_e \le \bar{w}$); bottom-right plots the projected **controlled-invariant ellipsoid $\mathcal{E}(P, \bar{w}^2) \subseteq \mathcal{X}$** proving $V(x_k)/\bar{w}^2 \le 0.36 \le 1$ throughout the entire palpation sweep.

---

## Key Highlights

- **Zero Plant Model $(A, B_u)$ Required (One-Shot Theorem 1 SDP):** Collects $N = 30$ persistently exciting blind pre-contact samples (`3.0 s` total, $\mathrm{rank}([X;\, U]) = 8$, $\mathrm{rank}([W;\, U]) = 4$) under unknown bounded disturbances $\lVert w_k \rVert_2 \le w_{\mathrm{cal}}$, then solves **Eqs. (12), (28)–(31)** once (`~450 ms`) to obtain a pure static gain $u_k = UMY^{-1} x_k$ that runs in microseconds online.
- **31.0% Tighter $\mathcal{H}_\infty$ Certification than Berberich et al. (2020) [12]:** Across **10 randomized blind calibration trials**, our Full-Block S-Procedure (`FBSP`, column-wise diagonal multiplier $\Psi_i = \mathrm{diag}(\psi_i) \succ 0$) achieves **`10 / 10` feasibility** with **`24.2%` mean certification gap** vs. Berberich et al.'s scalar multiplier (`8 / 10` feasible, `35.1%` mean gap) — a **`-31.0%` reduction in conservatism** matching Section 5.2 (Table 2) of the paper.
- **2× Tighter Bilateral Synchronization than Model-Based Nominal CT $\mathcal{H}_\infty$:** Achieves **`0.20 mm`** Master–Slave RMS sync error on uniform & variable-stiffness tissue (vs. **`0.40–0.42 mm`** for the model-based Appendix A Nominal CT controller and **`2.60–2.67 mm`** for an unconstrained PD controller that saturates on **`272–273`** steps!).
- **Certified Hard State & Actuator Safety ($\mathcal{E}(P, \bar{w}^2) \subseteq \mathcal{X} \cap \mathcal{U}$):** Zero organ-perforation depth violations ($\lvert x_m \rvert, \lvert x_s \rvert \le 20\,\text{mm}$), zero actuator saturation ($\lvert u_m \rvert, \lvert u_s \rvert \le 15\,\text{N}$), and $V(x_k)/\bar{w}^2 \le 0.39 \le 1.0$ verified across all 3 clinical scenarios and all 10 repeatability seeds.

---

## 1. Control Architecture & Mathematical Formulation

<p align="center">
  <img src="media/diagrams/dd_hinf_teleop_architecture.png" alt="Identification-Free Data-Driven H-infinity Surgical Palpation Architecture" width="100%">
  <br>
  <em>Two-phase identification-free synthesis and closed-loop surgical palpation loop (<a href="diagrams/dd_hinf_teleop_architecture.tex">diagrams/dd_hinf_teleop_architecture.tex</a>).</em>
</p>

### 1.1 Bilateral Surgical Palpation Plant & Tracking-Error Augmentation (Eqs. 39–44)

<p align="center">
  <img src="media/diagrams/surgical_palpation_mechanics.png" alt="Bilateral Surgical Palpation Mechanics" width="96%">
  <br>
  <em>Master haptic stylus and remote compliant liver / hidden stiff tumor impedance (<a href="diagrams/surgical_palpation_mechanics.tex">diagrams/surgical_palpation_mechanics.tex</a>).</em>
</p>

Discretizing the coupled Master–Slave linear stage dynamics ($T_s = 0.1\,\text{s}$) and augmenting with the tracking-error filter $e_m^+ = e_m + T_s(f_h - x_m),\; e_s^+ = e_s + T_s(f_h - x_s)$ yields the 6-state augmented LTI system (**Eq. 44**):

$$
x_+ = A x + B_w w + B_u u, \qquad z = C x + D_w w + D u
$$

where $x = [e_m,\; e_s,\; x_m,\; v_m,\; x_s,\; v_s]^\top \in \mathbb{R}^6$, $u = [u_m,\; u_s]^\top \in \mathbb{R}^2$, and $w = [f_h,\; f_e]^\top \in \mathbb{R}^2$ collects the surgeon hand force $f_h = r_h - (k_h x_m + b_h v_m)$ and remote organ contact force $f_e = k_e(y_{\mathrm{scan}})\max(x_s, 0) + b_e(y_{\mathrm{scan}}) v_s + d_{\mathrm{breath}}(t)$. Crucially, **$(A, B_u)$ are completely unknown to the controller**; only $(B_w, C, D_w, D)$ and the physical bounds $\mathcal{X} = \{x : \lvert x_m \rvert, \lvert x_s \rvert \le x_{\max}\}$, $\mathcal{U} = \{u : \lvert u_m \rvert, \lvert u_s \rvert \le u_{\max}\}$, and $\mathcal{W} = \{w : \lVert w \rVert_2 \le \bar{w}\}$ are known.

### 1.2 Data-Driven LFT Parametrization, Full-Block S-Procedure & Nested Ellipsoid (Theorem 1)

<p align="center">
  <img src="media/diagrams/fbsp_lft_ellipsoid.png" alt="Full-Block S-Procedure LFT Certification and Nested Invariant Ellipsoid" width="96%">
  <br>
  <em>LFT disturbance uncertainty handling via FBSP and nested controlled-invariant ellipsoid containment (<a href="diagrams/fbsp_lft_ellipsoid.tex">diagrams/fbsp_lft_ellipsoid.tex</a>).</em>
</p>

From $N$ persistently exciting blind open-loop samples $(X, X_+, U)$ corrupted by unknown bounded disturbances $W \in \mathcal{W}_{\mathrm{cal}}$ ($\lVert w_k \rVert_2 \le w_{\mathrm{cal}}$), Lemma 3 parametrizes the closed-loop dynamics as $A_{\mathrm{cl}} = (X_+ - B_w W)G$ with $X M = Y$ ($M = G Y$, $K = U M Y^{-1}$). Treating $W$ as an LFT uncertainty block and applying the **Full-Block S-Procedure** (Lemma 6) with column-wise multipliers $\Psi_i = \mathrm{diag}(\psi_{i,0},\dots,\psi_{i,N-1}) \succ 0$ and $\Pi_i = -w_{\mathrm{cal}}^2 (\sum_k \psi_{i,k}) I_{m_w} \prec 0$ ($i = 1, 2$), **Theorem 1** solves the single convex SDP (**Eqs. 12, 29–31**):

$$
\min_{Q_1, Q_2, Y, M, \Psi_i, \gamma} \; \gamma \qquad \text{s.t.} \quad X M = Y, \quad Q_1 \succ 0,\; Q_2 \succ 0,\; \Psi_1 \succ 0,\; \Psi_2 \succ 0
$$

$$
\begin{bmatrix}
Y + Y^\top - Q_1 & \star & \star & \star & \star \\
X_+ M & Q_1 + B_w \Pi_1 B_w^\top & \star & \star & \star \\
C Y + D U M & 0 & \gamma I & \star & \star \\
0 & B_w^\top & D_w^\top & \gamma I & 0 \\
M & 0 & 0 & 0 & \Psi_1
\end{bmatrix} \succ 0, \qquad
\begin{bmatrix}
(1 - \alpha) Q_2 & \star & \star & \star \\
\alpha X_+ M & \alpha(Y + Y^\top) - Q_2 + B_w \Pi_2 B_w^\top & \star & \star \\
0 & \alpha B_w^\top & \alpha I & \star \\
\alpha M & 0 & 0 & \Psi_2
\end{bmatrix} \succ 0
$$

coupled with the Schur-complement nested ellipsoid containment LMIs (**Eqs. 12 & 31**):

$$
\begin{bmatrix} Q_2 & M^\top U^\top H^\top e_i \\ e_i^\top H U M & (1/\bar{w})^2 \end{bmatrix} \succeq 0, \qquad
\begin{bmatrix} Q_2 & Y^\top T^\top e_j \\ e_j^\top T Y & (1/\bar{w})^2 \end{bmatrix} \succeq 0
$$

which formally certifies $\mathcal{E}(P, \bar{w}^2) \triangleq \{x : x^\top P x \le \bar{w}^2\} \subseteq \mathcal{X} \cap \mathcal{U}$ with $P = Y^{-\top} Q_2 Y^{-1}$ and closed-loop gain $\lVert \mathcal{H}_{\mathrm{cl}} \rVert_\infty < \gamma$.

---

## 2. Plant & Controller Synthesis Parameters

| Parameter | Symbol | Value | Description |
| :--- | :---: | :---: | :--- |
| Sampling period | $T_s$ | $0.10\,\text{s}$ | $10\,\text{Hz}$ discrete surgical loop |
| Stage acceleration gain / damping | $g_u,\; d_v$ | $4.0\,\text{cm/(s}^2\!\cdot\!\text{N)},\; 2.0\,\text{s}^{-1}$ | Gear-reduced haptic surgical stage (unknown to DD solver) |
| Hard tissue perforation depth limit | $x_{\max}$ | $\pm 20.0\,\text{mm}$ ($\pm 2.0\,\text{cm}$) | Enforced via Eq. (12) |
| Hard motor actuator force limit | $u_{\max}$ | $\pm 15.0\,\text{N}$ | Enforced via Eq. (31) |
| Operational / calibration disturbance bounds | $\bar{w},\; w_{\mathrm{cal}}$ | $1.35\,\text{N},\; 0.06\,\text{N}$ | Invariant ellipsoid & pre-contact ambient tremor |
| Blind PE calibration length & rank | $N,\; \mathrm{rank}([X;U])$ | $30$ ($3.0\,\text{s}$), $8 / 8$ | Full row rank ($\sigma_{\min} = 2.09$) |
| Optimal decay rate (line search) | $\alpha^*$ | $0.12$ | Minimizes certified $\gamma = 0.575$ ($\gamma_t = 0.475$) |
| Performance output weights | $(\eta_1,\eta_2,\delta_1,\delta_2,\beta)$ | $(0.175, 0.175, 0.175, 0.175, 0.30)$ | Sum $= 1.0$ (Section 5.1) |
| Tissue stiffness (soft liver $\to$ hidden tumor) | $k_e(y)$ | $0.38 \to 1.28\,\text{N/cm}$ | $3.4\times$ sub-surface fibrotic stiffness jump |

---

## 3. Verified Benchmark & Repeatability Results

All values below are exported directly from [`results/teleop_metrics.json`](results/teleop_metrics.json).

### 3.1 Three Clinical Palpation Case Studies

| Scenario | Controller | Max Depth (mm) | Depth Violations | Sync RMS $x_m{-}x_s$ (mm) | Force RMS $f_h{-}f_e$ (N) | Peak $\lvert u_{\mathrm{cmd}} \rvert$ (N) | Saturation Steps | Max $V/\bar{w}^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Case 1:** Uniform Tissue Benchmark (`30 s`) | **DD-$\mathcal{H}_\infty$ FBSP (Theorem 1)** | $8.64$ | **0** | **$0.20$** | **$0.112$** | $1.82$ | **0** | **$0.39$** |
| | Berberich et al. [12] | $8.64$ | **0** | $0.21$ | $0.106$ | $1.97$ | **0** | $0.37$ |
| | Nominal CT $\mathcal{H}_\infty$ (Model-Based) | $8.64$ | **0** | $0.40$ | $0.132$ | $0.86$ | **0** | $0.04$ |
| | Unconstrained PD | $12.32$ | 0 | $2.60$ | $0.987$ | $78.25$ | **272** | — |
| **Case 2:** Hidden Stiff Tumor Palpation (`30 s`) | **DD-$\mathcal{H}_\infty$ FBSP (Theorem 1)** | $8.66$ | **0** | **$0.20$** | **$0.322$** | $0.98$ | **0** | **$0.36$** |
| | Berberich et al. [12] | $8.67$ | **0** | $0.21$ | $0.320$ | $1.02$ | **0** | $0.35$ |
| | Nominal CT $\mathcal{H}_\infty$ (Model-Based) | $9.14$ | **0** | $0.42$ | $0.323$ | $0.97$ | **0** | $0.04$ |
| | Unconstrained PD | $9.91$ | 0 | $2.67$ | $1.041$ | $79.60$ | **273** | — |
| **Case 3:** Stiff-Tumor + Respiratory Jolt (`26 s`) | **DD-$\mathcal{H}_\infty$ FBSP (Theorem 1)** | $7.54$ | **0** | **$0.28$** | **$0.245$** | $1.70$ | **0** | **$0.37$** |
| | Berberich et al. [12] | $7.54$ | **0** | $0.30$ | $0.240$ | $1.92$ | **0** | $0.36$ |
| | Nominal CT $\mathcal{H}_\infty$ (Model-Based) | $7.77$ | **0** | $0.60$ | $0.265$ | $1.12$ | **0** | $0.04$ |
| | Unconstrained PD | $11.16$ | 0 | $2.84$ | $0.837$ | $79.40$ | **231** | — |

### 3.2 Head-to-Head High-Stress Showdown ($\lvert u \rvert \le 3.5\,\text{N}$, $\lvert x \rvert \le 15.0\,\text{mm}$, $\bar{w} = 1.15\,\text{N}$)

| Controller (18.0 s Stress Showdown — Featured in 3D Video Above) | Plant Model $(A, B_u)$ Used? | Max Depth (mm) | Tissue Perforations ($> 15\,\text{mm}$) | Peak $\lvert u_{\mathrm{cmd}} \rvert$ (N) | Motor Saturation Steps | Max $V/\bar{w}^2$ | Certified $\gamma$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Proposed Theorem 1 (DD-$\mathcal{H}_\infty$ FBSP, $N=30$)** | **No (`A=?, B_u=?`)** | **$10.19$** | **0** | **$1.15$** | **0** | **$0.78 \le 1$** | **$0.7135$** (`Berb: 0.8292`) |
| Classical Unconstrained LQR ($\rho(A+B_u K)=0.548$) | Yes (Exact) | **$19.56$** | **12** | $47.0$ | **164** | — | — |

### 3.3 10-Seed Blind Calibration Repeatability: Proposed FBSP vs. Berberich et al. [12]

| Method (10 Randomized Blind Calibration Seeds, $N = 30$) | Feasible Trials | Mean $\gamma$ Certification Gap $(\gamma - \gamma_t)/\gamma_t$ | Depth / Actuator Violations | Improvement |
| :--- | :---: | :---: | :---: | :--- |
| **Proposed Theorem 1 (FBSP Diagonal $\Psi_i$)** | **`10 / 10`** | **`24.21%`** | **`0 / 10`** | **`-31.0%` tighter & 100% feasible** |
| Berberich et al. (ACC 2020) [12] (Scalar $\tau_i I_N$) | `8 / 10` (`2` infeasible) | `35.07%` | `0 / 8` | Baseline |

### 3.4 Closed-Loop Figures & Ablations

<p align="center">
  <img src="media/teleop_case1_benchmark.png" alt="Case 1 Uniform Tissue Benchmark Results" width="100%">
</p>

<p align="center">
  <img src="media/teleop_case2_palpation.png" alt="Case 2 Hidden Tumor Palpation and Invariant Ellipsoid Containment" width="100%">
</p>

<p align="center">
  <img src="media/teleop_case3_ablation.png" alt="Case 3 Line Search, 10-Seed Repeatability, and Bound Sensitivity" width="100%">
</p>

---

## 4. Repository Structure

```text
haptic-teleop-dd-hinf/
├── src/
│   ├── surgical_teleop_plant.py         # Discrete & CT augmented teleoperation plant (Eqs. 39-46) & 3 palpation cases
│   ├── dd_hinf_synthesis.py             # Theorem 1 FBSP SDP, Berberich [12], Nominal CT (Appendix A) & PD baseline
│   ├── visualize.py                     # 3 publication figures & synchronized MuJoCo 3D + Invariant Ellipsoid GIF
│   └── run_benchmark.py                 # Full benchmark, alpha/N sweeps, 10-seed repeatability & Blender JSON export
├── mujoco_env/
│   └── teleop_scene.py                  # Procedural 3D MuJoCo dual-station Master Console + Slave Organ Bed
├── blender_pipeline/
│   ├── render_teleop_blender.py         # Blender 4.5 LTS EEVEE Next raytraced vertex-deforming liver & Master console
│   └── compose_teleop_video.py          # 1080p HD MP4 (30 fps H.264) + GitHub GIF + hero still OR cockpit compositor
├── diagrams/
│   ├── dd_hinf_teleop_architecture.tex
│   ├── fbsp_lft_ellipsoid.tex
│   ├── surgical_palpation_mechanics.tex
│   └── compile_diagrams.sh
├── media/
│   ├── surgical_teleop_blender_hd.mp4   # 1080p Full HD presentation video (30 fps)
│   ├── surgical_teleop_blender.gif      # Photorealistic Blender 4.5 README GIF
│   ├── surgical_teleop_hero.png         # 1080p high-res hero still
│   ├── surgical_teleop_mujoco_hud.gif   # Reproducible 3D MuJoCo + Live Ellipsoid HUD GIF
│   ├── teleop_case1_benchmark.png
│   ├── teleop_case2_palpation.png
│   ├── teleop_case3_ablation.png
│   └── diagrams/                        # Compiled 260 DPI TikZ diagrams
├── results/
│   ├── teleop_metrics.json
│   └── blender_teleop_recording.json
├── tests/
│   └── test_dd_hinf_teleop.py           # 8 automated pytest verification checks
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## 5. Quick Start & Reproducibility

```bash
git clone https://github.com/kucukdemiral/haptic-teleop-dd-hinf.git
cd haptic-teleop-dd-hinf
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Run automated verification suite (PE rank, Theorem 1 vs Berberich, zero violations, MuJoCo render)
pytest -v

# 2. Reproduce all 3 cases, alpha/N sweeps, 10-seed repeatability, plots, MuJoCo GIF & Blender JSON
#    (Automatically uses MOSEK if licensed, otherwise free open-source Clarabel!)
python -m src.run_benchmark --repeat 10

# 3. (Optional) Re-render the 1080p HD Blender 4.5 2-Act Side-by-Side Showdown video & GIF
blender --background --python blender_pipeline/render_teleop_blender.py -- \
  --recording results/blender_teleop_recording.json \
  --out-dir media/blender_frames --stride 1 --width 1280 --height 680
python blender_pipeline/compose_teleop_video.py \
  --recording results/blender_teleop_recording.json \
  --frames-dir media/blender_frames \
  --out-mp4 media/surgical_teleop_blender_hd.mp4 \
  --out-gif media/surgical_teleop_blender.gif \
  --out-hero media/surgical_teleop_hero.png

# 4. (Optional) Recompile standalone TikZ diagrams (requires TeX Live / MacTeX + poppler)
./diagrams/compile_diagrams.sh
```

---

## 6. Citation

If you use this software or methodology in your research, please cite the foundational paper:

```bibtex
@article{kucukdemiral2023datadriven,
  author  = {K{\"u}{\c{c}}{\"u}kdemiral, {\.I}brahim and Yaz{\i}c{\i}, Hakan and G{\"o}rm{\"u}{\c{s}}, Bilal and Bevan, Geraint Paul},
  title   = {Data-driven {$\mathcal{H}_\infty$} control of constrained systems: An application to bilateral teleoperation system},
  journal = {ISA Transactions},
  year    = {2023},
  volume  = {137},
  pages   = {23--34},
  doi     = {10.1016/j.isatra.2023.01.030},
  url     = {https://doi.org/10.1016/j.isatra.2023.01.030}
}
```

---

## License

Released under the [MIT License](LICENSE).
