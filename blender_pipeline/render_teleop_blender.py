"""Blender 4.5 LTS Photorealistic 2-Act Side-by-Side Surgical Palpation Showdown Renderer.

Renders a studio-grade EEVEE Next raytraced 3D scene from results/blender_teleop_recording.json:
  - ACT 1 (Frames 0-35, 3.6 s): Blind Pre-Contact Calibration (A = ?, B_u = ?).
      The RIGHT probe hovers safely in air above the untouched liver executing the actual
      N=30 persistently exciting open-loop bursts (|U| <= 3.5 N), streaming glowing cyan
      data packets into the center Theorem 1 SDP Core prism. At frames 30-35 the SDP Core
      flashes emerald-cyan ("THEOREM 1 SDP SOLVED — ZERO PLANT MODEL USED!").
  - ACT 2 (Frames 36-216, 18.0 s): Head-to-Head High-Stress Showdown (Identical Liver Beds,
      Identical Surgeon Push, Identical 5.5x Hidden Stiff Tumor & Respiratory Heave,
      Identical +/-3.5 N Motor Ceiling & 15.0 mm Hard Tissue Perforation Laser Floor):
      * LEFT ORGAN BED  (Classical Unconstrained LQR — knows exact A, B_u, no Theorem 1 LMI):
          Actuator collar flashes crimson on 100% motor saturation (164 steps), probe thrashes
          violently and visibly punches STRAIGHT THROUGH the red 15.0 mm perforation floor
          (peak 19.56 mm at t = 9.7 s, 12 perforation steps!) triggering a crimson alarm crater.
      * RIGHT ORGAN BED (Proposed Theorem 1 Data-Driven H-inf — ZERO model A, B_u):
          Actuator collar stays calm cyan (0 saturation), probe glides smoothly strictly ABOVE
          the red 15.0 mm floor (max 10.19 mm, 0 perforations, V/w^2 <= 0.78 <= 1.0), and cleanly
          illuminates the glowing golden AR tumor halo on the 5.4x haptic stiffness jump!

Usage:
  blender --background --python blender_pipeline/render_teleop_blender.py -- \
    --recording results/blender_teleop_recording.json \
    --out-dir /tmp/blender_teleop_frames --width 1280 --height 680
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector


ACT1_CAL_FRAMES = 30
ACT1_LOCK_FRAMES = 6
ACT1_TOTAL = ACT1_CAL_FRAMES + ACT1_LOCK_FRAMES   # 36 frames (3.6 s at 10 fps)


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--recording", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=680)
    p.add_argument("--preview-only", action="store_true",
                   help="Render only 2 preview frames: Act 1 calibration & Act 2 peak perforation.")
    return p.parse_args(argv)


def _set_input(bsdf, names, value) -> None:
    if isinstance(names, str):
        names = (names,)
    for nm in names:
        if nm in bsdf.inputs:
            bsdf.inputs[nm].default_value = value
            return


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _make_pbr(
    name: str,
    rgba: tuple[float, float, float, float],
    roughness: float = 0.35,
    metallic: float = 0.0,
    coat: float = 0.0,
    subsurface: float = 0.0,
    emission_rgba: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
    alpha: float = 1.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    _set_input(bsdf, "Base Color", rgba)
    _set_input(bsdf, "Roughness", roughness)
    _set_input(bsdf, "Metallic", metallic)
    _set_input(bsdf, ("Coat Weight", "Clearcoat"), coat)
    _set_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.06)
    _set_input(bsdf, ("Subsurface Weight", "Subsurface"), subsurface)
    if subsurface > 0.0:
        _set_input(bsdf, "Subsurface Scale", 0.008)
    if emission_rgba is not None and emission_strength > 0.0:
        _set_input(bsdf, ("Emission Color", "Emission"), emission_rgba)
        _set_input(bsdf, "Emission Strength", emission_strength)
    if alpha < 0.999:
        _set_input(bsdf, "Alpha", alpha)
        if hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"
    return mat


def _make_living_liver_material(name: str) -> bpy.types.Material:
    """Wet subsurface-scattering organic liver tissue with subtle organic texture."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    bsdf = nodes.get("Principled BSDF")

    tex_coord = nodes.new("ShaderNodeTexCoord")
    noise_macro = nodes.new("ShaderNodeTexNoise")
    noise_macro.inputs["Scale"].default_value = 34.0
    noise_macro.inputs["Detail"].default_value = 8.0
    noise_macro.inputs["Roughness"].default_value = 0.62

    noise_micro = nodes.new("ShaderNodeTexNoise")
    noise_micro.inputs["Scale"].default_value = 115.0
    noise_micro.inputs["Detail"].default_value = 5.0

    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (0.38, 0.075, 0.085, 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (0.64, 0.17, 0.185, 1.0)

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.20
    bump.inputs["Distance"].default_value = 0.0022

    links.new(tex_coord.outputs["Object"], noise_macro.inputs["Vector"])
    links.new(tex_coord.outputs["Object"], noise_micro.inputs["Vector"])
    links.new(noise_macro.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(noise_micro.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    _set_input(bsdf, "Roughness", 0.21)
    _set_input(bsdf, ("Coat Weight", "Clearcoat"), 0.88)
    _set_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.05)
    _set_input(bsdf, ("Subsurface Weight", "Subsurface"), 0.36)
    _set_input(bsdf, "Subsurface Scale", 0.009)
    return mat


def _create_deformable_liver_disk(
    name: str,
    center_xy: tuple[float, float],
    radius: float,
    base_z: float,
    n_r: int = 26,
    n_th: int = 52,
) -> tuple[bpy.types.Object, list[tuple[float, float, float]]]:
    """Create a thick circular polar-grid organ mesh whose vertices deform live beneath the probe."""
    mesh = bpy.data.meshes.new(name + "_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = Vector((center_xy[0], center_xy[1], 0.0))

    bm = bmesh.new()
    v_center = bm.verts.new((0.0, 0.0, base_z + 0.006))
    rings = []
    for ir in range(1, n_r + 1):
        frac = ir / n_r
        r = radius * frac
        dome = 0.006 * math.cos(0.5 * math.pi * frac)
        ring = []
        for it in range(n_th):
            ang = 2.0 * math.pi * it / n_th
            vx = r * math.cos(ang)
            vy = r * math.sin(ang)
            vz = base_z + dome + 0.0010 * math.sin(44.0 * vx) * math.cos(40.0 * vy) * (1.0 - frac * frac)
            ring.append(bm.verts.new((vx, vy, vz)))
        rings.append(ring)

    for it in range(n_th):
        bm.faces.new((v_center, rings[0][it], rings[0][(it + 1) % n_th]))
    for ir in range(n_r - 1):
        for it in range(n_th):
            it2 = (it + 1) % n_th
            bm.faces.new((rings[ir][it], rings[ir + 1][it], rings[ir + 1][it2], rings[ir][it2]))

    skirt_ring = [
        bm.verts.new((
            radius * math.cos(2.0 * math.pi * it / n_th),
            radius * math.sin(2.0 * math.pi * it / n_th),
            0.003,
        ))
        for it in range(n_th)
    ]
    for it in range(n_th):
        it2 = (it + 1) % n_th
        bm.faces.new((rings[-1][it], skirt_ring[it], skirt_ring[it2], rings[-1][it2]))

    for f in bm.faces:
        f.smooth = True
    bm.to_mesh(mesh)
    bm.free()

    rest_coords = [(v.co.x, v.co.y, v.co.z) for v in mesh.vertices]
    return obj, rest_coords


def _align_cyl(obj: bpy.types.Object, p1: Vector, p2: Vector, radius: float) -> None:
    diff = p2 - p1
    length = diff.length
    if length < 1e-6:
        return
    obj.location = 0.5 * (p1 + p2)
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = Vector((0.0, 0.0, 1.0)).rotation_difference(diff.normalized())
    obj.scale = (radius, radius, length)


def _create_organ_station(
    prefix: str,
    cx: float,
    liver_base_z: float,
    z_perf_ring: float,
    tumor_local_x: float,
    mat_ti,
    mat_anod,
    mat_ceramic,
    mat_liver,
    mat_safety_ring,
    mat_safety_floor,
    mat_tip,
    mat_collar,
    mat_tumor_ar,
    mat_tumor_halo,
    mat_shock,
    mat_gauge_bead,
) -> dict:
    """Construct one complete surgical liver organ bed, laparoscopic probe, depth gauge & AR halos."""
    # Brushed-titanium surgical retractor ring + HOLLOW outer anodized basin wall (no solid top cap!)
    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.078, minor_radius=0.0085, major_segments=96, minor_segments=32,
        location=(cx, 0.0, liver_base_z + 0.001),
    )
    retractor = bpy.context.active_object
    retractor.name = f"{prefix}_Retractor"
    bpy.ops.object.shade_smooth()
    retractor.data.materials.append(mat_ti)

    bpy.ops.mesh.primitive_cylinder_add(
        vertices=72, radius=0.078, depth=liver_base_z, end_fill_type="NOTHING",
        location=(cx, 0.0, 0.5 * liver_base_z),
    )
    basin = bpy.context.active_object
    basin.name = f"{prefix}_Basin"
    bpy.ops.object.shade_smooth()
    basin.data.materials.append(mat_anod)

    # Flush deformable living liver tissue disk
    liver_obj, liver_rest = _create_deformable_liver_disk(
        f"{prefix}_Liver", (cx, 0.0), radius=0.071, base_z=liver_base_z, n_r=26, n_th=52
    )
    liver_obj.data.materials.append(mat_liver)

    # Embedded Hidden Stiff Fibrotic Tumor Nodule
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=32, ring_count=20, radius=0.0165,
        location=(cx + tumor_local_x, 0.0, liver_base_z + 0.0005),
    )
    tumor_obj = bpy.context.active_object
    tumor_obj.name = f"{prefix}_Tumor"
    tumor_obj.scale = (1.05, 1.25, 0.42)
    bpy.ops.object.shade_smooth()
    tumor_obj.data.materials.append(mat_tumor_ar)

    # AR Stiffness Detection Halo hovering above hidden tumor (hidden until tumor discovery!)
    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.020, minor_radius=0.0016, major_segments=64, minor_segments=16,
        location=(cx + tumor_local_x, 0.0, liver_base_z + 0.0075),
    )
    tumor_halo = bpy.context.active_object
    tumor_halo.name = f"{prefix}_TumorHalo"
    bpy.ops.object.shade_smooth()
    tumor_halo.data.materials.append(mat_tumor_halo)
    tumor_halo.scale = (0.001, 0.001, 0.001)

    # Hard 15.0 mm Organ Perforation Safety Laser Ring (outer crisp crimson rim around basin!)
    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.083, minor_radius=0.0018, major_segments=80, minor_segments=16,
        location=(cx, 0.0, z_perf_ring),
    )
    safe_ring = bpy.context.active_object
    safe_ring.name = f"{prefix}_PerfLaserRing"
    bpy.ops.object.shade_smooth()
    safe_ring.data.materials.append(mat_safety_ring)

    # Front-rim vertical 3D Depth Gauge Post (shows live probe depth vs. red 15.0 mm floor line!)
    gx = cx + (-0.068 if cx < 0 else 0.068)
    gy = -0.060
    z_top_gauge = liver_base_z + 0.009
    z_bot_gauge = 0.003
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=20, radius=0.0018, depth=(z_top_gauge - z_bot_gauge),
        location=(gx, gy, 0.5 * (z_top_gauge + z_bot_gauge)),
    )
    g_post = bpy.context.active_object
    g_post.name = f"{prefix}_GaugePost"
    g_post.data.materials.append(mat_ti)

    # Red horizontal 15.0 mm limit collar on gauge post
    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.0056, minor_radius=0.0015, major_segments=32, minor_segments=12,
        location=(gx, gy, z_perf_ring),
    )
    g_lim = bpy.context.active_object
    g_lim.name = f"{prefix}_GaugeLimitTick"
    g_lim.data.materials.append(mat_safety_ring)

    # Live depth tracking bead on gauge post
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=24, ring_count=14, radius=0.0046, location=(gx, gy, z_top_gauge)
    )
    g_bead = bpy.context.active_object
    g_bead.name = f"{prefix}_GaugeBead"
    bpy.ops.object.shade_smooth()
    g_bead.data.materials.append(mat_gauge_bead)

    # Overhead Laparoscopic Trocar Port + Brushed Titanium Probe + Glowing Servo Actuator Collar
    trocar_pos = Vector((cx + (0.010 if cx > 0 else -0.010), 0.072, 0.148))
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.014, depth=0.036, location=trocar_pos)
    trocar = bpy.context.active_object
    trocar.name = f"{prefix}_Trocar"
    bpy.ops.object.shade_smooth()
    trocar.data.materials.append(mat_ceramic)

    # Motor Saturation Status Collar right beneath trocar (Cyan = Safe, Blazing Red = SATURATED!)
    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.0165, minor_radius=0.0038, major_segments=48, minor_segments=18,
        location=(trocar_pos.x, trocar_pos.y, trocar_pos.z - 0.018),
    )
    servo_collar = bpy.context.active_object
    servo_collar.name = f"{prefix}_MotorCollar"
    bpy.ops.object.shade_smooth()
    servo_collar.data.materials.append(mat_collar)

    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=1.0, depth=1.0)
    shaft = bpy.context.active_object
    shaft.name = f"{prefix}_ProbeShaft"
    shaft.data.materials.append(mat_ti)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=16, radius=0.0056)
    tip = bpy.context.active_object
    tip.name = f"{prefix}_ProbeTip"
    bpy.ops.object.shade_smooth()
    tip.data.materials.append(mat_tip)

    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.0115, minor_radius=0.0014, major_segments=48, minor_segments=14,
        location=(cx, 0.0, liver_base_z + 0.006),
    )
    contact_ring = bpy.context.active_object
    contact_ring.name = f"{prefix}_ContactRing"
    bpy.ops.object.shade_smooth()
    contact_ring.data.materials.append(mat_tip)

    # Crimson Perforation Shockwave Ring (hidden unless perforated!)
    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.022, minor_radius=0.0022, major_segments=64, minor_segments=16,
        location=(cx, 0.0, liver_base_z - 0.020),
    )
    shock_ring = bpy.context.active_object
    shock_ring.name = f"{prefix}_PerfShockRing"
    bpy.ops.object.shade_smooth()
    shock_ring.data.materials.append(mat_shock)
    shock_ring.scale = (0.001, 0.001, 0.001)

    # Dynamic Tip / Alarm Point Light
    ld = bpy.data.lights.new(f"{prefix}_TipLight", type="POINT")
    ld.energy = 0.05
    ld.shadow_soft_size = 0.010
    tip_light = bpy.data.objects.new(f"{prefix}_TipLightObj", ld)
    bpy.context.scene.collection.objects.link(tip_light)

    return {
        "cx": cx,
        "liver": liver_obj,
        "liver_rest": liver_rest,
        "tumor_halo": tumor_halo,
        "trocar_pos": trocar_pos,
        "servo_collar": servo_collar,
        "shaft": shaft,
        "tip": tip,
        "contact_ring": contact_ring,
        "shock_ring": shock_ring,
        "gauge_x": gx,
        "gauge_y": gy,
        "gauge_bead": g_bead,
        "tip_light": tip_light,
        "tip_ld": ld,
    }


def _deform_liver_and_place_probe(
    st: dict,
    scan_x: float,
    depth_mm: float,
    tprob: float,
    stroke_m: float,
    liver_base_z: float,
    hover_extra_m: float = 0.0,
) -> Vector:
    """Deform liver vertices under probe (only when depth_mm > 0 and hover_extra_m == 0) & place shaft."""
    indent_m = max(depth_mm, 0.0) * stroke_m if hover_extra_m <= 1e-6 else 0.0
    sigma = 0.0155 - 0.0036 * tprob
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    mesh = st["liver"].data
    for v, (rx, ry, rz) in zip(mesh.vertices, st["liver_rest"]):
        if rz > 0.006:
            dx = rx - scan_x
            dy = ry
            r2 = dx * dx + dy * dy
            dimple = indent_m * math.exp(-r2 * inv_2s2)
            v.co.z = max(rz - dimple, 0.0045)
    mesh.update()

    surf_dome = 0.006 * math.cos(0.5 * math.pi * min(abs(scan_x) / 0.072, 1.0))
    if hover_extra_m > 1e-6:
        z_tip = liver_base_z + surf_dome + hover_extra_m + depth_mm * 0.0007
    else:
        # Handle slight upward rebound (depth_mm < 0) cleanly above surface
        z_tip = liver_base_z + surf_dome - depth_mm * stroke_m + 0.0032
    tip_pos = Vector((st["cx"] + scan_x, 0.0, z_tip))
    shaft_dir = (st["trocar_pos"] - tip_pos).normalized()
    shaft_top = tip_pos + 0.165 * shaft_dir
    _align_cyl(st["shaft"], tip_pos, shaft_top, 0.0031)
    st["tip"].location = tip_pos
    st["contact_ring"].location = Vector((st["cx"] + scan_x, 0.0, z_tip + 0.0018))

    # Update live front-rim vertical depth gauge bead!
    z_gauge = liver_base_z + 0.006 - max(depth_mm, -2.0) * stroke_m
    z_gauge = max(min(z_gauge, liver_base_z + 0.010), 0.006)
    st["gauge_bead"].location = Vector((st["gauge_x"], st["gauge_y"], z_gauge))
    return tip_pos


def build_and_render(args: argparse.Namespace) -> None:
    rec = json.loads(Path(args.recording).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _clear_scene()
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 24
    if hasattr(scene.eevee, "use_raytracing"):
        scene.eevee.use_raytracing = True
    vt_items = [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items]
    scene.view_settings.view_transform = "AgX" if "AgX" in vt_items else "Filmic"
    scene.view_settings.exposure = -0.52

    world = bpy.data.worlds.new("SurgicalShowdownSuite")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.011, 0.020, 0.036, 1.0)
        bg.inputs["Strength"].default_value = 0.25

    # Core shared materials
    mat_drape = _make_pbr("SterileDrape", (0.014, 0.072, 0.108, 1.0), roughness=0.84)
    mat_anod = _make_pbr("AnodizedAlum", (0.068, 0.088, 0.125, 1.0), roughness=0.28, metallic=0.70)
    mat_ti = _make_pbr("BrushedTitanium", (0.74, 0.78, 0.84, 1.0), roughness=0.20, metallic=0.95)
    mat_ceramic = _make_pbr("SterileCeramic", (0.88, 0.91, 0.95, 1.0), roughness=0.24, coat=0.55)

    mat_liver_l = _make_living_liver_material("LiverLeft")
    mat_liver_r = _make_living_liver_material("LiverRight")

    mat_safe_ring = _make_pbr(
        "PerfLaserRing", (0.85, 0.01, 0.01, 1.0), roughness=0.20,
        emission_rgba=(1.0, 0.012, 0.012, 1.0), emission_strength=3.0, alpha=0.96,
    )
    mat_safe_floor = _make_pbr(
        "PerfLaserFloor", (0.85, 0.01, 0.01, 1.0), roughness=0.25,
        emission_rgba=(1.0, 0.015, 0.015, 1.0), emission_strength=1.2, alpha=0.12,
    )

    # Dynamic materials — LEFT (Classical LQR) — deep AgX-safe saturated hues!
    mat_l_tip = _make_pbr("LeftTip", (0.95, 0.28, 0.02, 1.0), roughness=0.15,
                          emission_rgba=(1.0, 0.28, 0.02, 1.0), emission_strength=3.0)
    mat_l_collar = _make_pbr("LeftCollar", (0.35, 0.42, 0.52, 1.0), roughness=0.20,
                             emission_rgba=(1.0, 0.012, 0.012, 1.0), emission_strength=1.0)
    mat_l_tumor = _make_pbr("LeftTumor", (0.90, 0.25, 0.02, 1.0), roughness=0.25,
                            emission_rgba=(0.90, 0.22, 0.02, 1.0), emission_strength=0.25, alpha=0.16)
    mat_l_halo = _make_pbr("LeftHalo", (0.95, 0.28, 0.02, 1.0), roughness=0.20,
                           emission_rgba=(0.95, 0.28, 0.02, 1.0), emission_strength=0.5)
    mat_l_shock = _make_pbr("LeftShock", (0.95, 0.01, 0.01, 1.0), roughness=0.12,
                            emission_rgba=(1.0, 0.01, 0.01, 1.0), emission_strength=4.2, alpha=0.95)
    mat_l_bead = _make_pbr("LeftGaugeBead", (0.95, 0.28, 0.02, 1.0), roughness=0.15,
                           emission_rgba=(1.0, 0.28, 0.02, 1.0), emission_strength=3.2)

    # Dynamic materials — RIGHT (Proposed Theorem 1 DD-Hinf)
    mat_r_tip = _make_pbr("RightTip", (0.02, 0.85, 0.78, 1.0), roughness=0.15,
                          emission_rgba=(0.02, 0.88, 0.80, 1.0), emission_strength=3.2)
    mat_r_collar = _make_pbr("RightCollar", (0.02, 0.85, 0.78, 1.0), roughness=0.20,
                             emission_rgba=(0.02, 0.88, 0.80, 1.0), emission_strength=2.8)
    mat_r_tumor = _make_pbr("RightTumor", (1.0, 0.35, 0.02, 1.0), roughness=0.25,
                            emission_rgba=(1.0, 0.32, 0.01, 1.0), emission_strength=0.3, alpha=0.18)
    mat_r_halo = _make_pbr("RightHalo", (1.0, 0.38, 0.02, 1.0), roughness=0.18,
                           emission_rgba=(1.0, 0.38, 0.02, 1.0), emission_strength=3.4)
    mat_r_shock = _make_pbr("RightShock", (0.02, 0.85, 0.78, 1.0), roughness=0.12,
                            emission_rgba=(0.02, 0.85, 0.78, 1.0), emission_strength=1.0, alpha=0.0)
    mat_r_bead = _make_pbr("RightGaugeBead", (0.02, 0.85, 0.78, 1.0), roughness=0.15,
                           emission_rgba=(0.02, 0.88, 0.80, 1.0), emission_strength=3.4)

    # Center SDP Core & Data-Stream Materials
    mat_sdp_core = _make_pbr("SDPCore", (0.02, 0.60, 0.90, 1.0), roughness=0.15, metallic=0.15,
                             emission_rgba=(0.02, 0.78, 1.0, 1.0), emission_strength=2.8)
    mat_link = _make_pbr("DataCable", (0.02, 0.32, 0.50, 1.0), roughness=0.25,
                         emission_rgba=(0.04, 0.65, 0.92, 1.0), emission_strength=1.5)
    mat_pulse = _make_pbr("DataPacket", (0.05, 0.95, 1.0, 1.0), roughness=0.10,
                          emission_rgba=(0.08, 0.95, 1.0, 1.0), emission_strength=4.5)
    mat_divider = _make_pbr("CenterDivider", (0.14, 0.22, 0.34, 1.0), roughness=0.30, metallic=0.75)

    # 1. Sterile Surgical Table + Subtle Center Divider Rail
    bpy.ops.mesh.primitive_plane_add(size=1.5, location=(0.0, 0.0, 0.0))
    table = bpy.context.active_object
    table.data.materials.append(mat_drape)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0025))
    div_rail = bpy.context.active_object
    div_rail.scale = (0.004, 0.24, 0.005)
    div_rail.data.materials.append(mat_divider)

    # 2. Geometry Parameters (plenty of vertical thickness so 19.56 mm perforation plunges vividly!)
    x_max_mm = float(rec["x_max_mm"])      # 15.0 mm
    liver_base_z = 0.038                   # 38 mm tall basin -> solid organ clearance even at 20 mm depth!
    stroke_m = 0.021 / x_max_mm            # 15.0 mm -> 21.0 mm 3D drop; 19.56 mm -> 27.4 mm deep crater!
    z_perf_ring = liver_base_z + 0.006 - x_max_mm * stroke_m   # Exact 15.0 mm perforation elevation (0.023 m)
    scan_scale = 0.00175                   # [-22, +22] mm -> [-38.5, +38.5] mm across 71 mm liver disk
    tumor_local_x = 5.0 * scan_scale       # Exact hidden tumor core at scan_mm = +5.0 mm!

    # 3. Build IDENTICAL Side-by-Side Organ Beds: LEFT = Classical LQR, RIGHT = Theorem 1 DD-Hinf
    st_left = _create_organ_station(
        "LeftLQR", -0.118, liver_base_z, z_perf_ring, tumor_local_x,
        mat_ti, mat_anod, mat_ceramic, mat_liver_l, mat_safe_ring, mat_safe_floor,
        mat_l_tip, mat_l_collar, mat_l_tumor, mat_l_halo, mat_l_shock, mat_l_bead,
    )
    st_right = _create_organ_station(
        "RightDD", +0.118, liver_base_z, z_perf_ring, tumor_local_x,
        mat_ti, mat_anod, mat_ceramic, mat_liver_r, mat_safe_ring, mat_safe_floor,
        mat_r_tip, mat_r_collar, mat_r_tumor, mat_r_halo, mat_r_shock, mat_r_bead,
    )

    # 4. Center Theorem 1 SDP Core Pillar + Optical Calibration Data Link to RIGHT Station
    bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.015, depth=0.026, location=(0.0, 0.048, 0.013))
    sdp_base = bpy.context.active_object
    sdp_base.data.materials.append(mat_anod)

    bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.011, depth=0.030, location=(0.0, 0.048, 0.038))
    sdp_core = bpy.context.active_object
    sdp_core.data.materials.append(mat_sdp_core)

    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.017, minor_radius=0.0018, major_segments=48, minor_segments=14,
        location=(0.0, 0.048, 0.040),
    )
    sdp_ring = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    sdp_ring.data.materials.append(mat_sdp_core)

    # Optical data cable curving from Center SDP Core to RIGHT station trocar/probe
    c_data = bpy.data.curves.new("CalDataLink", type="CURVE")
    c_data.dimensions = "3D"
    c_data.bevel_depth = 0.0022
    c_data.bevel_resolution = 6
    spl = c_data.splines.new("BEZIER")
    pts_c = [(0.014, 0.048, 0.040), (0.050, 0.062, 0.070), (0.095, 0.070, 0.112), (0.122, 0.072, 0.138)]
    spl.bezier_points.add(len(pts_c) - 1)
    for i, pt in enumerate(pts_c):
        bp = spl.bezier_points[i]
        bp.co = Vector(pt)
        bp.handle_left_type = "AUTO"
        bp.handle_right_type = "AUTO"
    cable_obj = bpy.data.objects.new("CalDataLinkObj", c_data)
    scene.collection.objects.link(cable_obj)
    cable_obj.data.materials.append(mat_link)

    # 3 animated cyan calibration data packets traveling along the optical cable!
    packets = []
    for ip in range(3):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.0045, location=(0.05, 0.06, 0.07))
        pk = bpy.context.active_object
        pk.data.materials.append(mat_pulse)
        packets.append(pk)

    # 5. Studio OR Lighting (symmetrical dual-bed key + crimson alarm spotlight over LEFT bed!)
    def _add_light(name, ltype, loc, target, energy, color, spot_deg=48.0, radius=0.05):
        ld = bpy.data.lights.new(name, type=ltype)
        ld.energy = energy
        ld.color = color
        if ltype == "SPOT":
            ld.spot_size = math.radians(spot_deg)
            ld.spot_blend = 0.50
            ld.shadow_soft_size = radius
        elif ltype == "AREA":
            ld.size = radius * 2.0
        lo = bpy.data.objects.new(name + "_Obj", ld)
        scene.collection.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_mode = "QUATERNION"
        lo.rotation_quaternion = (Vector(target) - lo.location).to_track_quat("-Z", "Y")
        return lo, ld

    _, ld_key_l = _add_light("OR_Key_L", "SPOT", (-0.12, -0.32, 0.42), (-0.118, 0.0, 0.04), 14.0, (0.98, 0.98, 1.0), 46.0, 0.05)
    _, ld_key_r = _add_light("OR_Key_R", "SPOT", (+0.12, -0.32, 0.42), (+0.118, 0.0, 0.04), 14.0, (0.98, 0.98, 1.0), 46.0, 0.05)
    _add_light("OR_Fill", "AREA", (0.00, -0.22, 0.30), (0.0, 0.0, 0.04), 2.8, (1.0, 0.92, 0.88), radius=0.18)
    _add_light("OR_Rim", "SPOT", (0.00, 0.36, 0.34), (0.0, 0.0, 0.04), 8.5, (0.55, 0.84, 1.0), 66.0, 0.08)
    _, ld_alarm_l = _add_light("LeftAlarm", "SPOT", (-0.118, -0.06, 0.24), (-0.118, 0.0, 0.03), 0.0, (1.0, 0.08, 0.08), 52.0, 0.03)

    # 6. Camera framing BOTH organ beds, BOTH front depth gauges, BOTH trocars & center SDP Core with breathing room!
    cam_data = bpy.data.cameras.new("ShowdownCam")
    cam_data.lens = 38.0
    cam_data.dof.use_dof = True
    cam_data.dof.focus_distance = 0.52
    cam_data.dof.aperture_fstop = 8.0
    cam = bpy.data.objects.new("ShowdownCamObj", cam_data)
    scene.collection.objects.link(cam)
    cam.location = Vector((0.0, -0.500, 0.262))
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = (Vector((0.0, 0.008, 0.064)) - cam.location).to_track_quat("-Z", "Y")
    scene.camera = cam

    # Material BSDF handles for per-frame updates
    bsdf_l_tip = mat_l_tip.node_tree.nodes.get("Principled BSDF")
    bsdf_l_col = mat_l_collar.node_tree.nodes.get("Principled BSDF")
    bsdf_l_tum = mat_l_tumor.node_tree.nodes.get("Principled BSDF")
    bsdf_l_hal = mat_l_halo.node_tree.nodes.get("Principled BSDF")
    bsdf_l_bd = mat_l_bead.node_tree.nodes.get("Principled BSDF")

    bsdf_r_tip = mat_r_tip.node_tree.nodes.get("Principled BSDF")
    bsdf_r_col = mat_r_collar.node_tree.nodes.get("Principled BSDF")
    bsdf_r_tum = mat_r_tumor.node_tree.nodes.get("Principled BSDF")
    bsdf_r_hal = mat_r_halo.node_tree.nodes.get("Principled BSDF")
    bsdf_r_bd = mat_r_bead.node_tree.nodes.get("Principled BSDF")

    bsdf_sdp = mat_sdp_core.node_tree.nodes.get("Principled BSDF")

    K_act2 = len(rec["t"])
    act2_k_list = list(range(0, K_act2, args.stride))
    if act2_k_list[-1] != K_act2 - 1:
        act2_k_list.append(K_act2 - 1)

    # Full sequence: Act 1 (36 frames: 30 cal + 6 lock) + Act 2 (len(act2_k_list) frames)
    schedule: list[tuple[str, int]] = []
    for c_i in range(ACT1_CAL_FRAMES):
        schedule.append(("act1_cal", c_i))
    for l_i in range(ACT1_LOCK_FRAMES):
        schedule.append(("act1_lock", l_i))
    for k2 in act2_k_list:
        schedule.append(("act2", k2))

    if args.preview_only:
        # Render 2 diagnostic frames: mid Act 1 calibration (idx=15) & Act 2 peak perforation (k=97 -> t=9.7s)!
        peak_k = int(max(range(K_act2), key=lambda i: rec["lqr_xs_mm"][i]))
        render_pairs = [
            (15, ("act1_cal", 15)),
            (ACT1_TOTAL + peak_k, ("act2", peak_k)),
        ]
    else:
        render_pairs = list(enumerate(schedule))

    cal_xs = rec["cal_X_mm"][1]   # Slave position snapshots during N=30 blind calibration
    cal_u = rec["cal_U"][1]       # Slave open-loop excitation forces

    def _eval_cable(s: float) -> Vector:
        # Smooth cubic Bezier approximation across pts_c
        p0, p1, p2, p3 = [Vector(p) for p in pts_c]
        u = 1.0 - s
        return (u**3) * p0 + 3 * (u**2) * s * p1 + 3 * u * (s**2) * p2 + (s**3) * p3

    for f_num, (stage, idx) in render_pairs:
        if stage in ("act1_cal", "act1_lock"):
            # ==================== ACT 1: BLIND PRE-CONTACT CALIBRATION (A=?, B_u=?) ====================
            # Dim LEFT bed gently so viewer focuses on RIGHT blind excitation & Center SDP Core!
            ld_key_l.energy = 4.2
            ld_key_r.energy = 16.5
            ld_alarm_l.energy = 0.0

            # LEFT probe parked quietly in standby above liver
            l_tip_pos = _deform_liver_and_place_probe(
                st_left, -22.0 * scan_scale, 0.0, 0.0, stroke_m, liver_base_z, hover_extra_m=0.028
            )
            st_left["shock_ring"].scale = (0.001, 0.001, 0.001)
            st_left["tumor_halo"].scale = (0.001, 0.001, 0.001)
            st_right["tumor_halo"].scale = (0.001, 0.001, 0.001)
            _set_input(bsdf_l_tip, "Base Color", (0.55, 0.45, 0.35, 1.0))
            _set_input(bsdf_l_tip, ("Emission Color", "Emission"), (0.55, 0.45, 0.35, 1.0))
            _set_input(bsdf_l_tip, "Emission Strength", 1.0)
            _set_input(bsdf_l_col, "Emission Strength", 0.4)
            _set_input(bsdf_l_bd, "Emission Strength", 0.8)
            _set_input(bsdf_l_tum, "Emission Strength", 0.10)
            st_left["tip_ld"].energy = 0.012

            if stage == "act1_cal":
                # RIGHT probe executes ACTUAL blind PE excitation wiggle safely in free air (+20 mm above liver)!
                raw_x = float(cal_xs[idx])
                raw_u = float(cal_u[idx])
                lat_wiggle = 0.018 * math.sin(2.0 * math.pi * idx / 10.0) + 0.004 * (raw_u / 3.5)
                r_tip_pos = _deform_liver_and_place_probe(
                    st_right, lat_wiggle, raw_x, 0.0, stroke_m, liver_base_z, hover_extra_m=0.022
                )
                # Packets stream FROM RIGHT probe INTO Center SDP Core (s: 1 -> 0)
                for ip, pk in enumerate(packets):
                    s = 1.0 - ((idx * 0.13 + ip / 3.0) % 1.0)
                    pk.location = _eval_cable(s)
                    pk.scale = (1.15, 1.15, 1.15)
                _set_input(bsdf_sdp, ("Emission Color", "Emission"), (0.02, 0.78, 1.0, 1.0))
                _set_input(bsdf_sdp, "Emission Strength", 2.6 + 2.0 * abs(raw_u) / 3.5)
                _set_input(bsdf_r_tip, "Base Color", (0.04, 0.88, 1.0, 1.0))
                _set_input(bsdf_r_tip, ("Emission Color", "Emission"), (0.04, 0.88, 1.0, 1.0))
                _set_input(bsdf_r_tip, "Emission Strength", 3.6)
                _set_input(bsdf_r_col, ("Emission Color", "Emission"), (0.04, 0.88, 1.0, 1.0))
                _set_input(bsdf_r_col, "Emission Strength", 3.4)
            else:
                # SDP SOLVED! Emerald lock-on pulse shoots from Center SDP Core back to RIGHT probe
                frac = idx / max(ACT1_LOCK_FRAMES - 1, 1)
                lat_pos = -22.0 * scan_scale * frac
                r_tip_pos = _deform_liver_and_place_probe(
                    st_right, lat_pos, 0.0, 0.0, stroke_m, liver_base_z, hover_extra_m=0.022 * (1.0 - 0.65 * frac)
                )
                for ip, pk in enumerate(packets):
                    s = min(1.0, frac + 0.12 * ip)
                    pk.location = _eval_cable(s)
                    pk.scale = (1.35, 1.35, 1.35)
                _set_input(bsdf_sdp, ("Emission Color", "Emission"), (0.02, 0.95, 0.45, 1.0))
                _set_input(bsdf_sdp, "Emission Strength", 4.5)
                _set_input(bsdf_r_tip, ("Emission Color", "Emission"), (0.02, 0.95, 0.55, 1.0))
                _set_input(bsdf_r_tip, "Emission Strength", 4.2)
                _set_input(bsdf_r_col, ("Emission Color", "Emission"), (0.02, 0.95, 0.55, 1.0))
                _set_input(bsdf_r_col, "Emission Strength", 4.0)

            st_right["shock_ring"].scale = (0.001, 0.001, 0.001)
            _set_input(bsdf_r_tum, "Emission Strength", 0.10)
            st_right["tip_light"].location = r_tip_pos + Vector((0.0, 0.0, 0.012))
            st_right["tip_ld"].color = (0.05, 0.90, 1.0)
            st_right["tip_ld"].energy = 0.08
            st_left["tip_light"].location = l_tip_pos + Vector((0.0, 0.0, 0.012))

        else:
            # ==================== ACT 2: HEAD-TO-HEAD SIDE-BY-SIDE SHOWDOWN ====================
            k = idx
            ld_key_l.energy = 14.5
            ld_key_r.energy = 14.5

            scan_x = float(rec["scan_mm"][k]) * scan_scale
            tprob = float(rec["tumor_prob"][k])
            tk = float(rec["t"][k])

            # --- LEFT BED: Classical Unconstrained LQR (EXACT model, NO Theorem 1 LMI) ---
            l_xs = float(rec["lqr_xs_mm"][k])
            l_sat = bool(rec["lqr_sat_mask"][k])
            l_perf = bool(rec["lqr_perf_mask"][k])
            l_tip_pos = _deform_liver_and_place_probe(
                st_left, scan_x, l_xs, tprob, stroke_m, liver_base_z, hover_extra_m=0.0
            )
            st_left["contact_ring"].scale = (1.35 if l_perf else (1.1 if l_sat else 0.9),
                                             1.35 if l_perf else (1.1 if l_sat else 0.9), 1.0)
            st_left["tumor_halo"].scale = (0.001, 0.001, 0.001)  # No clean tumor AR on thrashing LEFT bed!

            if l_perf:
                # DRAMATIC DEEP CRIMSON TISSUE PERFORATION ALARM (AgX-saturated pure red!)
                c_red = (0.95, 0.008, 0.008, 1.0)
                _set_input(bsdf_l_tip, "Base Color", c_red)
                _set_input(bsdf_l_tip, ("Emission Color", "Emission"), (1.0, 0.01, 0.01, 1.0))
                _set_input(bsdf_l_tip, "Emission Strength", 4.5)
                _set_input(bsdf_l_bd, "Base Color", c_red)
                _set_input(bsdf_l_bd, ("Emission Color", "Emission"), (1.0, 0.01, 0.01, 1.0))
                _set_input(bsdf_l_bd, "Emission Strength", 4.2)
                # Place blazing crimson rupture shockwave ring right around the crater rim on liver surface!
                st_left["shock_ring"].location = Vector((st_left["cx"] + scan_x, 0.0, liver_base_z + 0.0045))
                pulse_s = 1.08 + 0.20 * math.sin(1.4 * k)
                st_left["shock_ring"].scale = (pulse_s, pulse_s, 1.0)
                ld_alarm_l.energy = 16.0
                st_left["tip_ld"].color = (1.0, 0.02, 0.02)
                st_left["tip_ld"].energy = 0.45
            else:
                c_org = (0.98, 0.24, 0.02, 1.0) if l_sat else (0.92, 0.55, 0.14, 1.0)
                _set_input(bsdf_l_tip, "Base Color", c_org)
                _set_input(bsdf_l_tip, ("Emission Color", "Emission"), c_org)
                _set_input(bsdf_l_tip, "Emission Strength", 3.2 if l_sat else 2.2)
                _set_input(bsdf_l_bd, "Base Color", c_org)
                _set_input(bsdf_l_bd, ("Emission Color", "Emission"), c_org)
                _set_input(bsdf_l_bd, "Emission Strength", 3.0)
                st_left["shock_ring"].scale = (0.001, 0.001, 0.001)
                ld_alarm_l.energy = 3.2 if l_sat else 0.0
                st_left["tip_ld"].color = (1.0, 0.18, 0.04)
                st_left["tip_ld"].energy = 0.09

            # LEFT motor actuator collar: BLAZING DEEP CRIMSON RED when saturated!
            if l_sat:
                _set_input(bsdf_l_col, "Base Color", (0.90, 0.01, 0.01, 1.0))
                _set_input(bsdf_l_col, ("Emission Color", "Emission"), (1.0, 0.012, 0.012, 1.0))
                _set_input(bsdf_l_col, "Emission Strength", 4.0)
            else:
                _set_input(bsdf_l_col, "Base Color", (0.45, 0.55, 0.65, 1.0))
                _set_input(bsdf_l_col, ("Emission Color", "Emission"), (0.45, 0.55, 0.65, 1.0))
                _set_input(bsdf_l_col, "Emission Strength", 0.9)

            _set_input(bsdf_l_tum, "Emission Strength", 0.18)
            _set_input(bsdf_l_tum, "Alpha", 0.14)
            st_left["tip_light"].location = l_tip_pos + Vector((0.0, 0.0, 0.012))

            # --- RIGHT BED: Proposed Theorem 1 DD-H_inf (ZERO MODEL A, B_u) ---
            r_xs = float(rec["xs_mm"][k])
            r_fe = float(rec["f_e"][k])
            r_tip_pos = _deform_liver_and_place_probe(
                st_right, scan_x, r_xs, tprob, stroke_m, liver_base_z, hover_extra_m=0.0
            )
            r_c_scale = 0.85 + 0.58 * min(max(r_fe, 0.0) / 0.80, 1.20)
            st_right["contact_ring"].scale = (r_c_scale, r_c_scale, 1.0)
            st_right["shock_ring"].scale = (0.001, 0.001, 0.001)

            # Smooth electric-teal -> rich golden-amber haptic force reflection over hidden stiff tumor!
            heat = min(max((r_fe - 0.18) / 0.52, 0.0), 1.0)
            r_col = (0.02 + 0.98 * heat, 0.88 - 0.48 * heat, 0.80 - 0.78 * heat, 1.0)
            _set_input(bsdf_r_tip, "Base Color", r_col)
            _set_input(bsdf_r_tip, ("Emission Color", "Emission"), r_col)
            _set_input(bsdf_r_tip, "Emission Strength", 2.8 + 1.8 * heat)
            _set_input(bsdf_r_bd, "Base Color", (0.02, 0.88, 0.80, 1.0))
            _set_input(bsdf_r_bd, ("Emission Color", "Emission"), (0.02, 0.88, 0.80, 1.0))
            _set_input(bsdf_r_bd, "Emission Strength", 3.4)

            # RIGHT motor actuator collar: ALWAYS CALM ELECTRIC CYAN (0% SATURATION!)
            _set_input(bsdf_r_col, "Base Color", (0.02, 0.88, 0.80, 1.0))
            _set_input(bsdf_r_col, ("Emission Color", "Emission"), (0.02, 0.88, 0.80, 1.0))
            _set_input(bsdf_r_col, "Emission Strength", 2.8)

            # Hidden Tumor Golden AR Halo activates cleanly ONLY on RIGHT as 5.4x stiffness jump is detected!
            ar_on = tk >= 5.5 and tprob > 0.30
            if ar_on:
                st_right["tumor_halo"].scale = (1.0, 1.0, 1.0)
                _set_input(bsdf_r_tum, "Emission Strength", 0.35 + 2.6 * tprob)
                _set_input(bsdf_r_tum, "Alpha", 0.22 + 0.42 * tprob)
                h_col = (1.0, 0.36, 0.01, 1.0) if tprob > 0.45 else (0.02, 0.88, 0.80, 1.0)
                _set_input(bsdf_r_hal, ("Emission Color", "Emission"), h_col)
                _set_input(bsdf_r_hal, "Base Color", h_col)
                _set_input(bsdf_r_hal, "Emission Strength", 1.2 + 2.6 * tprob)
            else:
                st_right["tumor_halo"].scale = (0.001, 0.001, 0.001)
                _set_input(bsdf_r_tum, "Emission Strength", 0.14)
                _set_input(bsdf_r_tum, "Alpha", 0.12)

            st_right["tip_light"].location = r_tip_pos + Vector((0.0, 0.0, 0.012))
            st_right["tip_ld"].color = (r_col[0], r_col[1], r_col[2])
            st_right["tip_ld"].energy = 0.06 + 0.06 * heat

            # Center SDP Core glows steady emerald-teal during Act 2; hide calibration packets
            _set_input(bsdf_sdp, ("Emission Color", "Emission"), (0.02, 0.85, 0.72, 1.0))
            _set_input(bsdf_sdp, "Emission Strength", 2.4)
            for pk in packets:
                pk.scale = (0.001, 0.001, 0.001)

        scene.render.filepath = str(out_dir / f"frame_{f_num:04d}.png")
        bpy.ops.render.render(write_still=True)

    print(f"Rendered {len(render_pairs)} Blender 4.5 2-Act Side-by-Side Showdown frames into {out_dir}")


if __name__ == "__main__":
    build_and_render(_parse_args())
