"""Blender 4.5 LTS Photorealistic Dual-Station Haptic Surgical Palpation Renderer.

Renders a studio-grade EEVEE Next raytraced 3D scene from results/blender_teleop_recording.json:
  - Left station:  Surgeon Haptic Master Console (brushed-titanium rails, articulated haptic stylus,
                   dynamic glowing force-feedback ring, 20 mm depth safety plane).
  - Center bridge: Optical teleoperation link with pulsing bidirectional data-flow bead.
  - Right station: Remote Endoscopic Patient Field with a real-time vertex-deforming wet subsurface-
                   scattering liver mesh that physically dimples beneath the scanning titanium Slave
                   Palpation Probe, plus an embedded hidden stiff fibrotic tumor nodule revealed via
                   an AR stiffness ring as haptic contact force jumps 3.4x!

Usage:
  blender --background --python blender_pipeline/render_teleop_blender.py -- \
    --recording results/blender_teleop_recording.json \
    --out-dir /tmp/blender_teleop_frames --stride 2 --width 1280 --height 680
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


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--recording", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=680)
    p.add_argument("--hero-only", action="store_true")
    p.add_argument("--hero-idx", type=int, default=-1)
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


def _make_living_liver_material() -> bpy.types.Material:
    """Wet subsurface-scattering organic liver tissue with subtle hidden sub-surface fibrotic zone."""
    mat = bpy.data.materials.new("LivingLiverTissue")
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
    name: str, center_xy: tuple[float, float], radius: float, base_z: float, n_r: int = 24, n_th: int = 48
) -> tuple[bpy.types.Object, list[tuple[float, float, float]]]:
    """Create a flush circular polar-grid organ mesh whose vertices deform live beneath the probe."""
    mesh = bpy.data.meshes.new(name + "_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = Vector((center_xy[0], center_xy[1], 0.0))

    bm = bmesh.new()
    # Center vertex (index 0)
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
            vz = base_z + dome + 0.0011 * math.sin(42.0 * vx) * math.cos(38.0 * vy) * (1.0 - frac * frac)
            ring.append(bm.verts.new((vx, vy, vz)))
        rings.append(ring)

    # Center fan
    for it in range(n_th):
        bm.faces.new((v_center, rings[0][it], rings[0][(it + 1) % n_th]))
    # Quads between rings
    for ir in range(n_r - 1):
        for it in range(n_th):
            it2 = (it + 1) % n_th
            bm.faces.new((rings[ir][it], rings[ir + 1][it], rings[ir + 1][it2], rings[ir][it2]))

    # Skirt down to base table so organ has solid thickness
    skirt_ring = [bm.verts.new((radius * math.cos(2.0 * math.pi * it / n_th),
                                radius * math.sin(2.0 * math.pi * it / n_th),
                                0.002)) for it in range(n_th)]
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
    scene.view_settings.exposure = -0.58

    world = bpy.data.worlds.new("SurgicalSuite")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.012, 0.024, 0.040, 1.0)
        bg.inputs["Strength"].default_value = 0.25

    # Materials
    mat_drape = _make_pbr("SterileDrape", (0.016, 0.088, 0.125, 1.0), roughness=0.84)
    mat_anod = _make_pbr("AnodizedAlum", (0.075, 0.095, 0.130, 1.0), roughness=0.28, metallic=0.68)
    mat_ti = _make_pbr("BrushedTitanium", (0.72, 0.76, 0.82, 1.0), roughness=0.20, metallic=0.95)
    mat_ceramic = _make_pbr("SterileCeramic", (0.88, 0.91, 0.95, 1.0), roughness=0.24, coat=0.55)
    mat_liver = _make_living_liver_material()
    mat_tumor_ar = _make_pbr(
        "HiddenTumorAR", (1.0, 0.42, 0.10, 1.0), roughness=0.25,
        emission_rgba=(1.0, 0.36, 0.08, 1.0), emission_strength=0.6, alpha=0.35
    )
    mat_ring_ar = _make_pbr(
        "StiffnessHalo", (0.10, 0.94, 0.84, 1.0), roughness=0.18,
        emission_rgba=(0.10, 0.94, 0.84, 1.0), emission_strength=4.2
    )
    mat_master_glow = _make_pbr(
        "MasterForceGlow", (0.10, 0.94, 0.84, 1.0), roughness=0.18,
        emission_rgba=(0.10, 0.94, 0.84, 1.0), emission_strength=4.5
    )
    mat_slave_tip = _make_pbr(
        "SlaveTipGlow", (0.10, 0.94, 0.84, 1.0), roughness=0.15,
        emission_rgba=(0.10, 0.94, 0.84, 1.0), emission_strength=5.5
    )
    mat_safety = _make_pbr(
        "SafetyDepthLaser", (0.98, 0.14, 0.16, 1.0), roughness=0.20,
        emission_rgba=(1.0, 0.15, 0.16, 1.0), emission_strength=3.5, alpha=0.85
    )
    mat_link = _make_pbr(
        "DataLink", (0.06, 0.35, 0.48, 1.0), roughness=0.25, metallic=0.2,
        emission_rgba=(0.08, 0.72, 0.90, 1.0), emission_strength=1.4
    )
    mat_pulse = _make_pbr(
        "DataPulse", (0.18, 0.96, 1.0, 1.0), roughness=0.10,
        emission_rgba=(0.20, 0.96, 1.0, 1.0), emission_strength=8.5
    )

    # 1. Sterile Surgical Table
    bpy.ops.mesh.primitive_plane_add(size=1.4, location=(0.0, 0.0, 0.0))
    table = bpy.context.active_object
    table.data.materials.append(mat_drape)

    # ==================== LEFT STATION: SURGEON HAPTIC MASTER CONSOLE ====================
    mx0 = -0.120
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(mx0, 0.0, 0.011))
    m_base = bpy.context.active_object
    m_base.scale = (0.140, 0.135, 0.022)
    m_base.data.materials.append(mat_anod)

    # Beveled brushed-titanium deck plate
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(mx0, 0.0, 0.0235))
    m_plate = bpy.context.active_object
    m_plate.scale = (0.126, 0.120, 0.003)
    m_plate.data.materials.append(mat_ti)

    # Twin precision guide rails + top gantry arch
    for dx in (-0.044, 0.044):
        bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.0052, depth=0.128, location=(mx0 + dx, 0.036, 0.088))
        post = bpy.context.active_object
        post.data.materials.append(mat_ti)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(mx0, 0.036, 0.154))
    arch = bpy.context.active_object
    arch.scale = (0.104, 0.018, 0.014)
    arch.data.materials.append(mat_anod)

    # Master 20 mm hard depth safety laser ring on base
    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.044, minor_radius=0.0014, major_segments=64, minor_segments=16,
        location=(mx0, -0.006, 0.036)
    )
    m_safe_ring = bpy.context.active_object
    m_safe_ring.data.materials.append(mat_safety)

    # Movable Master Stylus Assembly
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(mx0, 0.022, 0.105))
    m_carr = bpy.context.active_object
    m_carr.scale = (0.096, 0.022, 0.016)
    m_carr.data.materials.append(mat_anod)

    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.0042, depth=0.068, location=(mx0, -0.006, 0.085))
    m_shaft = bpy.context.active_object
    m_shaft.data.materials.append(mat_ti)

    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.0125, depth=0.036, location=(mx0, -0.006, 0.106))
    m_grip = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    m_grip.data.materials.append(mat_ceramic)

    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.0145, minor_radius=0.0032, major_segments=64, minor_segments=24,
        location=(mx0, -0.006, 0.088)
    )
    m_force_ring = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    m_force_ring.data.materials.append(mat_master_glow)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=36, ring_count=20, radius=0.0082, location=(mx0, -0.006, 0.052))
    m_ball = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    m_ball.data.materials.append(mat_master_glow)

    # ==================== CENTER: BILATERAL TELEOPERATION DATA BRIDGE ====================
    curve_data = bpy.data.curves.new("TeleopCable", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = 0.0026
    curve_data.bevel_resolution = 6
    spl = curve_data.splines.new("BEZIER")
    pts_link = [(-0.050, 0.036, 0.020), (-0.018, 0.044, 0.034), (0.018, 0.044, 0.034), (0.046, 0.036, 0.020)]
    spl.bezier_points.add(len(pts_link) - 1)
    for i, p_l in enumerate(pts_link):
        bp = spl.bezier_points[i]
        bp.co = Vector(p_l)
        bp.handle_left_type = "AUTO"
        bp.handle_right_type = "AUTO"
    link_obj = bpy.data.objects.new("TeleopCableObj", curve_data)
    scene.collection.objects.link(link_obj)
    link_obj.data.materials.append(mat_link)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=18, ring_count=12, radius=0.0052, location=(0.0, 0.044, 0.034))
    pulse_bead = bpy.context.active_object
    pulse_bead.data.materials.append(mat_pulse)

    # ==================== RIGHT STATION: REMOTE ENDOSCOPIC ORGAN FIELD ====================
    sx0 = 0.120
    # Brushed titanium surgical retractor ring + stainless surgical basin wall
    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.082, minor_radius=0.0095, major_segments=96, minor_segments=32,
        location=(sx0, 0.0, 0.029)
    )
    retractor = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    retractor.data.materials.append(mat_ti)

    bpy.ops.mesh.primitive_cylinder_add(vertices=72, radius=0.082, depth=0.028, location=(sx0, 0.0, 0.014))
    basin = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    basin.data.materials.append(mat_anod)

    # Flush deformable wet living liver tissue disk seated cleanly inside basin
    liver_base_z = 0.028
    liver_obj, liver_rest = _create_deformable_liver_disk(
        "LivingLiver", (sx0, 0.0), radius=0.075, base_z=liver_base_z, n_r=24, n_th=48
    )
    liver_obj.data.materials.append(mat_liver)

    # Hidden Sub-Surface Stiff Fibrotic Tumor Nodule (centered at scan_mm = +5.0 -> local x = +0.009 m)
    tumor_local_x = 0.0095
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=32, ring_count=20, radius=0.017,
        location=(sx0 + tumor_local_x, 0.0, liver_base_z + 0.001)
    )
    tumor_obj = bpy.context.active_object
    tumor_obj.scale = (1.05, 1.25, 0.42)
    tumor_obj.data.materials.append(mat_tumor_ar)

    # Holographic AR Stiffness Ring hovering over detected tumor region
    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.020, minor_radius=0.0014, major_segments=64, minor_segments=16,
        location=(sx0 + tumor_local_x, 0.0, liver_base_z + 0.0085)
    )
    tumor_halo = bpy.context.active_object
    tumor_halo.data.materials.append(mat_ring_ar)

    # Hard 20 mm Organ Perforation Safety Laser Ring around retractor inner rim
    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.073, minor_radius=0.0013, major_segments=80, minor_segments=14,
        location=(sx0, 0.0, liver_base_z - 0.014)
    )
    s_safe_ring = bpy.context.active_object
    s_safe_ring.data.materials.append(mat_safety)

    # Overhead Laparoscopic Trocar Port & Slave Arm
    trocar_pos = Vector((sx0 + 0.012, 0.075, 0.148))
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.014, depth=0.042, location=trocar_pos)
    trocar = bpy.context.active_object
    trocar.data.materials.append(mat_ceramic)

    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=1.0, depth=1.0)
    s_shaft = bpy.context.active_object
    s_shaft.data.materials.append(mat_ti)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=16, radius=0.0056)
    s_tip = bpy.context.active_object
    s_tip.data.materials.append(mat_slave_tip)

    # Glowing contact ring tracking exact probe-tissue indentation point
    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.011, minor_radius=0.0012, major_segments=48, minor_segments=14,
        location=(sx0, 0.0, liver_base_z + 0.006)
    )
    contact_ring = bpy.context.active_object
    contact_ring.data.materials.append(mat_slave_tip)

    # Dynamic Tip Point Light
    tip_ld = bpy.data.lights.new("ProbeTipLight", type="POINT")
    tip_ld.energy = 0.06
    tip_ld.shadow_soft_size = 0.009
    tip_light = bpy.data.objects.new("ProbeTipLightObj", tip_ld)
    scene.collection.objects.link(tip_light)

    # Studio OR Lighting
    def _add_light(name, ltype, loc, target, energy, color, spot_deg=45.0, radius=0.05):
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
        return lo

    _add_light("OR_Key", "SPOT", (0.04, -0.34, 0.44), (0.0, 0.0, 0.04), 22.0, (0.98, 0.98, 1.0), 54.0, 0.05)
    _add_light("OR_Fill", "AREA", (-0.28, -0.18, 0.28), (-0.02, 0.0, 0.04), 3.0, (1.0, 0.90, 0.85), radius=0.14)
    _add_light("OR_Rim", "SPOT", (0.00, 0.34, 0.32), (0.0, 0.0, 0.04), 8.5, (0.52, 0.82, 1.0), 62.0, 0.08)

    # Camera framing BOTH Master Console (left) and Remote Organ Field (right) cleanly with generous margin
    cam_data = bpy.data.cameras.new("DualCam")
    cam_data.lens = 40.0
    cam_data.dof.use_dof = True
    cam_data.dof.focus_distance = 0.48
    cam_data.dof.aperture_fstop = 8.0
    cam = bpy.data.objects.new("DualCamObj", cam_data)
    scene.collection.objects.link(cam)
    cam.location = Vector((0.0, -0.455, 0.252))
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = (Vector((0.0, 0.008, 0.052)) - cam.location).to_track_quat("-Z", "Y")
    scene.camera = cam

    K = len(rec["t"])
    if args.hero_only:
        idx = args.hero_idx if args.hero_idx >= 0 else int(K * 0.56)
        frame_indices = [idx]
    else:
        frame_indices = list(range(0, K, args.stride))
        if frame_indices[-1] != K - 1:
            frame_indices.append(K - 1)

    x_max_mm = float(rec["x_max_mm"])
    stroke_m = 0.022 / x_max_mm   # 20 mm physical depth -> 22 mm crisp 3D indentation stroke
    scan_scale = 0.0019           # [-24, +24] mm -> [-45.6, +45.6] mm across liver disk

    bsdf_m = mat_master_glow.node_tree.nodes.get("Principled BSDF")
    bsdf_s = mat_slave_tip.node_tree.nodes.get("Principled BSDF")
    bsdf_t = mat_tumor_ar.node_tree.nodes.get("Principled BSDF")
    bsdf_h = mat_ring_ar.node_tree.nodes.get("Principled BSDF")

    mesh_liver = liver_obj.data

    for f_num, k in enumerate(frame_indices):
        xm_mm = float(rec["xm_mm"][k])
        xs_mm = float(rec["xs_mm"][k])
        fe = float(rec["f_e"][k])
        scan_x = float(rec["scan_mm"][k]) * scan_scale
        tprob = float(rec["tumor_prob"][k])

        # 1. Master Stylus kinematics (synchronized depth xm_mm + gentle lateral follow)
        m_lat = mx0 + 0.35 * scan_x
        m_drop = xm_mm * stroke_m
        m_carr.location = Vector((mx0, 0.022, 0.114 - m_drop))
        m_shaft.location = Vector((m_lat, -0.006, 0.092 - m_drop))
        m_grip.location = Vector((m_lat, -0.006, 0.112 - m_drop))
        m_force_ring.location = Vector((m_lat, -0.006, 0.094 - m_drop))
        m_ball.location = Vector((m_lat, -0.006, 0.058 - m_drop))

        # 2. Live Vertex-Deforming Liver Surface Dimple directly under Slave Probe!
        indent_m = max(xs_mm, 0.0) * stroke_m
        # Stiff tumor creates a slightly tighter indentation basin than soft parenchyma!
        sigma = 0.0155 - 0.0038 * tprob
        inv_2s2 = 1.0 / (2.0 * sigma * sigma)
        for v, (rx, ry, rz) in zip(mesh_liver.vertices, liver_rest):
            if rz > 0.010:
                dx = rx - scan_x
                dy = ry
                r2 = dx * dx + dy * dy
                dimple = indent_m * math.exp(-r2 * inv_2s2)
                v.co.z = rz - dimple
        mesh_liver.update()

        # 3. Remote Slave Palpation Probe kinematics (descending into exact surface dimple!)
        surf_dome = 0.006 * math.cos(0.5 * math.pi * min(abs(scan_x) / 0.076, 1.0))
        z_tip = liver_base_z + surf_dome - indent_m + 0.0032
        tip_pos = Vector((sx0 + scan_x, 0.0, z_tip))
        shaft_dir = (trocar_pos - tip_pos).normalized()
        shaft_top = tip_pos + 0.145 * shaft_dir
        _align_cyl(s_shaft, tip_pos, shaft_top, 0.0030)
        s_tip.location = tip_pos
        contact_ring.location = Vector((sx0 + scan_x, 0.0, z_tip + 0.0018))
        r_c_scale = 0.85 + 0.65 * min(max(fe, 0.0) / 1.0, 1.3)
        contact_ring.scale = (r_c_scale, r_c_scale, 1.0)

        # 4. Pulsing optical data-link packet bead
        s_phase = 0.5 + 0.5 * math.sin(0.55 * f_num)
        bx = -0.045 + 0.090 * s_phase
        bz = 0.021 + 0.013 * math.sin(math.pi * s_phase)
        pulse_bead.location = Vector((bx, 0.041, bz))

        # 5. Dynamic Haptic Force Reflection Colors (cyan -> emerald -> bright amber-red on hidden tumor!)
        heat = min(max((fe - 0.28) / 0.62, 0.0), 1.0)
        col = (0.08 + 0.92 * heat, 0.92 - 0.62 * heat, 0.82 - 0.74 * heat, 1.0)
        _set_input(bsdf_m, "Base Color", col)
        _set_input(bsdf_m, ("Emission Color", "Emission"), col)
        _set_input(bsdf_m, "Emission Strength", 4.0 + 4.0 * heat)
        _set_input(bsdf_s, "Base Color", col)
        _set_input(bsdf_s, ("Emission Color", "Emission"), col)
        _set_input(bsdf_s, "Emission Strength", 4.5 + 4.5 * heat)

        # Hidden tumor AR glow activates as palpation discovers stiff nodule!
        ar_glow = 0.35 + 4.8 * tprob if (rec["t"][k] >= 10.0) else 0.15
        _set_input(bsdf_t, "Emission Strength", ar_glow)
        _set_input(bsdf_t, "Alpha", 0.18 + 0.48 * tprob if rec["t"][k] >= 10.0 else 0.10)
        _set_input(bsdf_h, "Emission Strength", 0.5 + 5.2 * tprob if rec["t"][k] >= 10.0 else 0.3)
        h_col = (1.0, 0.35, 0.08, 1.0) if tprob > 0.45 else (0.10, 0.94, 0.84, 1.0)
        _set_input(bsdf_h, ("Emission Color", "Emission"), h_col)
        _set_input(bsdf_h, "Base Color", h_col)

        tip_light.location = tip_pos + Vector((0.0, 0.0, 0.012))
        tip_ld.color = (col[0], col[1], col[2])
        tip_ld.energy = 0.055 + 0.065 * heat

        scene.render.filepath = str(out_dir / f"frame_{f_num:04d}.png")
        bpy.ops.render.render(write_still=True)

    print(f"Rendered {len(frame_indices)} Blender 4.5 dual-station surgical palpation frames into {out_dir}")


if __name__ == "__main__":
    build_and_render(_parse_args())
