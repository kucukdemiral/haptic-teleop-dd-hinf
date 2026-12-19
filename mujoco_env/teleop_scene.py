"""Procedural 3D MuJoCo Dual-Station Haptic Surgical Palpation Scene.

Left station:  Surgeon Haptic Master Console (vertical rail + articulated stylus + glowing force ring).
Right station: Remote Endoscopic Liver Bed (soft parenchyma + hidden sub-surface stiff tumor nodule +
               descending titanium Slave Palpation Probe + dynamic tissue dimple + 20 mm red perforation floor).
"""

from __future__ import annotations

from typing import List

import mujoco
import numpy as np

from src.dd_hinf_synthesis import TeleopSimResult
from src.surgical_teleop_plant import TeleopPlantConfig


def build_teleop_mjcf() -> str:
    """Return a clean MuJoCo 3.5 MJCF XML for the dual-station surgical palpation scene."""
    return """<mujoco model="haptic_surgical_teleop">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="0.01" gravity="0 0 0"/>

  <visual>
    <global offwidth="960" offheight="640"/>
    <headlight ambient="0.32 0.34 0.38" diffuse="0.72 0.72 0.74" specular="0.35 0.35 0.38"/>
    <quality shadowsize="2048"/>
  </visual>

  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" rgb1="0.07 0.13 0.18" rgb2="0.05 0.10 0.15"
             width="256" height="256"/>
    <material name="mat_drape" texture="grid_tex" texrepeat="6 6" specular="0.10" shininess="0.12"/>
    <material name="mat_console" rgba="0.12 0.16 0.22 1.0" specular="0.45" shininess="0.55"/>
    <material name="mat_rail" rgba="0.72 0.76 0.82 1.0" specular="0.80" shininess="0.85"/>
    <material name="mat_master_grip" rgba="0.08 0.85 0.72 1.0" specular="0.60" shininess="0.75"/>
    <material name="mat_slave_shaft" rgba="0.82 0.86 0.90 1.0" specular="0.85" shininess="0.90"/>
    <material name="mat_slave_tip" rgba="0.10 0.92 0.70 1.0" specular="0.70" shininess="0.85"/>
    <material name="mat_ring" rgba="0.85 0.88 0.92 1.0" specular="0.75" shininess="0.80"/>
    <material name="mat_liver" rgba="0.74 0.27 0.30 1.0" specular="0.65" shininess="0.75"/>
    <material name="mat_tumor_hidden" rgba="0.86 0.56 0.42 0.55" specular="0.35" shininess="0.45"/>
    <material name="mat_dimple" rgba="0.52 0.14 0.18 0.92" specular="0.45" shininess="0.55"/>
    <material name="mat_pressure_ring" rgba="0.12 0.92 0.78 0.85" specular="0.55" shininess="0.70"/>
    <material name="mat_safety_floor" rgba="0.95 0.20 0.20 0.30" specular="0.20" shininess="0.30"/>
    <material name="mat_cable" rgba="0.14 0.78 0.92 0.90" specular="0.50" shininess="0.60"/>
  </asset>

  <worldbody>
    <light name="key" pos="0.05 -0.35 0.45" dir="-0.05 0.55 -0.82" diffuse="0.95 0.94 0.92" specular="0.45 0.45 0.45"/>
    <light name="rim" pos="-0.25 0.25 0.32" dir="0.45 -0.45 -0.75" diffuse="0.35 0.55 0.75" specular="0.25 0.35 0.45"/>

    <camera name="dual_cam" pos="0.00 -0.38 0.23" xyaxes="1 0 0 0 0.50 0.866" fovy="38"/>

    <!-- Sterile Surgical Table -->
    <geom name="table" type="plane" pos="0 0 0" size="0.6 0.6 0.01" material="mat_drape"/>

    <!-- ==================== LEFT: SURGEON HAPTIC MASTER CONSOLE ==================== -->
    <body name="master_station" pos="-0.115 0.0 0.0">
      <geom name="m_base" type="box" pos="0 0 0.012" size="0.068 0.068 0.012" material="mat_console"/>
      <geom name="m_post_l" type="cylinder" pos="-0.042 0.036 0.075" size="0.0055 0.063" material="mat_rail"/>
      <geom name="m_post_r" type="cylinder" pos="0.042 0.036 0.075" size="0.0055 0.063" material="mat_rail"/>
      <geom name="m_arch" type="box" pos="0 0.036 0.138" size="0.048 0.009 0.007" material="mat_console"/>
      <!-- 20 mm depth ceiling visual bar on Master -->
      <geom name="m_limit_bar" type="box" pos="0 0.0 0.038" size="0.055 0.045 0.0012" material="mat_safety_floor"/>
    </body>

    <!-- Movable Master Stylus Carriage (mocap) -->
    <body name="master_stylus" mocap="true" pos="-0.115 0.0 0.088">
      <geom name="m_carriage" type="box" pos="0 0.022 0.022" size="0.046 0.012 0.009" material="mat_console"/>
      <geom name="m_rod" type="cylinder" pos="0 0 0.008" size="0.0045 0.038" material="mat_rail"/>
      <geom name="m_grip" type="capsule" pos="0 0 0.028" size="0.012 0.018" material="mat_master_grip"/>
      <geom name="m_tip_ball" type="sphere" pos="0 0 -0.028" size="0.0085" material="mat_master_grip"/>
    </body>

    <!-- Optical/Data Link Bridge Between Master & Slave -->
    <geom name="comm_bridge" type="capsule" fromto="-0.047 0.036 0.018 0.042 0.036 0.018"
          size="0.0032" material="mat_cable"/>

    <!-- ==================== RIGHT: REMOTE ENDOSCOPIC ORGAN BED ==================== -->
    <body name="slave_station" pos="0.115 0.0 0.0">
      <!-- Metallic Retractor Ring -->
      <geom name="s_ring_base" type="cylinder" pos="0 0 0.018" size="0.082 0.018" material="mat_ring"/>
      <!-- Wet Compliant Liver Parenchyma Bed -->
      <geom name="s_liver_bed" type="cylinder" pos="0 0 0.022" size="0.072 0.020" material="mat_liver"/>
      <!-- Hidden Sub-Surface Stiff Fibrotic Tumor Nodule (centered at scan = +5 mm -> x_local = +0.009 m) -->
      <geom name="s_tumor_core" type="ellipsoid" pos="0.010 0.0 0.031" size="0.018 0.022 0.0105"
            material="mat_tumor_hidden"/>
      <!-- Hard 20 mm Organ Perforation Safety Floor Plane -->
      <geom name="s_safety_floor" type="cylinder" pos="0 0 0.018" size="0.073 0.0008"
            material="mat_safety_floor"/>
      <!-- Overhead Laparoscopic Trocar Port -->
      <geom name="s_trocar" type="cylinder" pos="0.0 0.055 0.125" size="0.012 0.024" material="mat_console"/>
    </body>

    <!-- Dynamic Surface Dimple & Stiffness Halo directly beneath Slave Probe (mocap) -->
    <body name="tissue_dimple" mocap="true" pos="0.115 0.0 0.042">
      <geom name="dimple_disc" type="cylinder" pos="0 0 0" size="0.012 0.0015" material="mat_dimple"/>
      <geom name="pressure_halo" type="cylinder" pos="0 0 0.001" size="0.016 0.0009" material="mat_pressure_ring"/>
    </body>

    <!-- Articulated Remote Slave Endoscopic Palpation Probe (mocap) -->
    <body name="slave_probe" mocap="true" pos="0.115 0.0 0.088">
      <geom name="s_shaft" type="cylinder" pos="0 0 0.048" size="0.0038 0.048" material="mat_slave_shaft"/>
      <geom name="s_collar" type="cylinder" pos="0 0 0.008" size="0.0062 0.008" material="mat_console"/>
      <geom name="s_tip" type="sphere" pos="0 0 0.0" size="0.0065" material="mat_slave_tip"/>
    </body>
  </worldbody>
</mujoco>
"""


def render_mujoco_teleop_frames(
    result: TeleopSimResult,
    cfg: TeleopPlantConfig,
    frame_indices: List[int],
    width: int = 720,
    height: int = 480,
) -> List[np.ndarray]:
    """Render synchronized 3D MuJoCo frames of Master Stylus & Remote Slave Palpation Probe."""
    xml = build_teleop_mjcf()
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    m_mocap = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "master_stylus")]
    s_mocap = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "slave_probe")]
    d_mocap = model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tissue_dimple")]

    mat_m_grip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "mat_master_grip")
    mat_s_tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "mat_slave_tip")
    mat_halo = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "mat_pressure_ring")
    mat_tumor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "mat_tumor_hidden")
    geom_dimple = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "dimple_disc")
    geom_halo = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pressure_halo")

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "dual_cam")
    renderer = mujoco.Renderer(model, height=height, width=width)

    frames: List[np.ndarray] = []
    # Vertical mapping: x_depth = 0 cm -> surface z = 0.044 m; x_depth = 2.0 cm (20 mm) -> safety floor z = 0.018 m
    z_surface = 0.044
    depth_scale = 0.026 / cfg.x_max_cm   # 2.0 cm maps cleanly to 26 mm visual stroke!
    scan_scale = 0.0018                  # scan_mm in [-24, +24] -> [-43 mm, +43 mm] on organ bed

    for k in frame_indices:
        xm_cm = float(result.x[k, 2])
        xs_cm = float(result.x[k, 4])
        fe = float(result.f_e[k])
        scan_x = float(result.scan_mm[k]) * scan_scale
        tprob = float(result.tumor_prob[k])

        # Master stylus moves vertically with xm_cm (plus gentle lateral sync cue)
        z_m = z_surface + 0.024 - xm_cm * depth_scale
        data.mocap_pos[m_mocap] = np.array([-0.115 + 0.45 * scan_x, 0.0, z_m])

        # Slave probe scans across liver and indents downward with xs_cm
        z_s = z_surface - xs_cm * depth_scale
        data.mocap_pos[s_mocap] = np.array([0.115 + scan_x, 0.0, max(z_s, 0.019)])

        # Surface dimple sits on liver top (z=0.042) and sinks slightly with indentation
        indent_m = max(xs_cm, 0.0) * depth_scale
        data.mocap_pos[d_mocap] = np.array([0.115 + scan_x, 0.0, 0.0422 - 0.35 * indent_m])
        model.geom_size[geom_dimple, 0] = 0.007 + 0.008 * min(max(xs_cm, 0.0), 1.4)
        model.geom_size[geom_halo, 0] = 0.010 + 0.010 * min(max(fe, 0.0) / 1.1, 1.3)

        # Color feedback: cyan (free air) -> emerald (soft liver) -> bright amber-red (stiff hidden tumor!)
        heat = float(np.clip((fe - 0.35) / 0.65, 0.0, 1.0))
        col_tip = np.array([
            0.08 + 0.90 * heat,
            0.90 - 0.56 * heat,
            0.72 - 0.62 * heat,
            1.0,
        ])
        model.mat_rgba[mat_m_grip] = col_tip
        model.mat_rgba[mat_s_tip] = col_tip
        model.mat_rgba[mat_halo] = np.array([col_tip[0], col_tip[1], col_tip[2], 0.88])
        # Sub-surface tumor glows subtly brighter as haptic palpation discovers it!
        model.mat_rgba[mat_tumor] = np.array([0.92, 0.50 - 0.20 * tprob, 0.25, 0.42 + 0.45 * tprob])

        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam_id)
        frames.append(renderer.render().copy())

    renderer.close()
    return frames
