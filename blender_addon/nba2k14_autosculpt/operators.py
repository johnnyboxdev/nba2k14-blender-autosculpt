"""
Blender 4.2+ / 5.1+ Operators for NBA 2K14 Auto-Sculpt.
"""

from __future__ import annotations

import os
from pathlib import Path

import bpy
from bpy.props import StringProperty
from bpy_extras.io_utils import ImportHelper, ExportHelper
import numpy as np

from .mesh_utils import (
    assign_texture_to_face_skin,
    bake_shape_keys_to_mesh,
    build_uv_landmark_dict,
    classify_2k14_parts,
    ensure_uv_backup,
    extract_face_skin_uv_loops,
    find_neck_rim_vertices,
    get_base_verts_numpy,
    get_face_skin_texture_path,
    map_uv_landmarks_to_3d,
    restore_uv_backup,
    set_shape_keys_from_deltas,
    setup_hair_materials_alpha,
    toggle_part_visibility_edit_hide,
)
from .character_creator import (
    ALL_CC_SHAPE_KEYS,
    CC_PRESETS,
    compute_character_creator_shape_keys,
)
from .tps_math import (
    REGION_LANDMARKS,
    compute_autosculpt_shape_keys,
    compute_eyelid_relax_deltas,
    compute_hair_tuck_deltas,
    compute_uv_auto_align,
)
from .worker_bridge import (
    check_worker_health,
    run_pair_analysis,
    run_single_uv_analysis,
)


AI_SHAPE_KEY_NAMES = ["AI_Full", "Eyelid_Relax", *REGION_LANDMARKS.keys()]


def _get_worker_dir_pref(context) -> str:
    props = context.scene.nba2k14_sculpt
    if props.worker_dir.strip():
        return bpy.path.abspath(props.worker_dir.strip())
    prefs = context.preferences.addons.get(__package__)
    if prefs and hasattr(prefs.preferences, "worker_dir") and prefs.preferences.worker_dir.strip():
        return bpy.path.abspath(prefs.preferences.worker_dir.strip())
    return ""


def _active_mesh_object(context) -> bpy.types.Object | None:
    obj = context.active_object
    if obj is not None and obj.type == "MESH":
        return obj
    for o in context.selected_objects:
        if o.type == "MESH":
            return o
    for o in context.scene.objects:
        if o.type == "MESH" and ("nba2k14" in o.name.lower() or "hihead" in o.name.lower()):
            return o
    return None


class NBA2K14_OT_check_worker(bpy.types.Operator):
    bl_idname = "nba2k14.check_worker"
    bl_label = "Check AI Worker & RTX GPU"
    bl_description = "Verify that the isolated Python AI Worker, MediaPipe, and RTX CUDA Depth model are ready"

    def execute(self, context):
        props = context.scene.nba2k14_sculpt
        info = check_worker_health(_get_worker_dir_pref(context), force=True)
        if info.get("ok"):
            if info.get("cuda") and info.get("depth_ready"):
                gpu = info.get("gpu_name") or "NVIDIA CUDA GPU"
                props.worker_status = f"OK: {gpu} + MediaPipe + Depth Anything V2"
            elif info.get("depth_ready"):
                props.worker_status = "OK: CPU Mode + MediaPipe + Depth Anything V2"
            else:
                props.worker_status = f"OK: MediaPipe v{info.get('mediapipe_version', '?')} (Depth optional)"
            if info.get("worker_dir") and not props.worker_dir.strip():
                props.worker_dir = str(Path(info["worker_dir"]).parent)
            self.report({"INFO"}, props.worker_status)
            return {"FINISHED"}

        err = info.get("error") or "Worker not found"
        props.worker_status = f"Not Ready: {err[:90]}"
        self.report({"WARNING"}, err)
        return {"CANCELLED"}


class NBA2K14_OT_import_hihead(bpy.types.Operator, ImportHelper):
    bl_idname = "nba2k14.import_hihead"
    bl_label = "Import 2K14 Head (.OBJ)"
    bl_description = "Import an NBA 2K14 *_hihead.obj with exact -Z Forward / Y Up settings and Validate Meshes OFF"
    filename_ext = ".obj"
    filter_glob: StringProperty(default="*.obj", options={"HIDDEN"})

    def execute(self, context):
        fp = bpy.path.abspath(self.filepath)
        if not os.path.isfile(fp):
            self.report({"ERROR"}, f"File not found: {fp}")
            return {"CANCELLED"}

        before = set(context.scene.objects)
        try:
            bpy.ops.wm.obj_import(
                filepath=fp,
                global_scale=1.0,
                forward_axis="NEGATIVE_Z",
                up_axis="Y",
                use_split_objects=True,
                use_split_groups=False,
                validate_meshes=False,
            )
        except TypeError:
            # Fallback if a future Blender version changes an optional kwarg name
            bpy.ops.wm.obj_import(filepath=fp)

        added = [o for o in context.scene.objects if o not in before and o.type == "MESH"]
        if not added:
            self.report({"ERROR"}, "No mesh object was imported from the selected .OBJ.")
            return {"CANCELLED"}

        obj = added[0]
        context.view_layer.objects.active = obj
        obj.select_set(True)
        obj["nba2k14_orig_vert_count"] = len(obj.data.vertices)
        obj["nba2k14_source_obj"] = fp

        # Remember sibling face_diffuse.png for automatic base landmark detection
        base_tex = Path(fp).parent / "face_diffuse.png"
        if base_tex.is_file():
            obj["nba2k14_base_tex_path"] = str(base_tex)

        # Automatically wire RGBA hair_diffuse.png (Color + Alpha cutout) onto 3D hair cards
        hair_mats_wired, hair_tex_used = setup_hair_materials_alpha(obj, source_obj_path=fp)

        # Switch viewport shading to Material Preview so the user immediately sees the face skin & 3D hair!
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        space.shading.type = "MATERIAL"

        parts = classify_2k14_parts(obj)
        hair_n = int(np.sum(parts["Hair_3D"]))
        hair_msg = f", hair alpha wired ({hair_mats_wired} mat)" if hair_mats_wired > 0 else ""
        self.report(
            {"INFO"},
            f"Loaded {obj.name}: {len(obj.data.vertices):,} verts "
            f"(Face_Skin={int(np.sum(parts['Face_Skin'])):,}, 3D Hair={hair_n:,}{hair_msg})",
        )
        return {"FINISHED"}


class NBA2K14_OT_auto_sculpt(bpy.types.Operator):
    bl_idname = "nba2k14.auto_sculpt"
    bl_label = "Auto-Sculpt 3D Head from Photo"
    bl_description = (
        "Analyze your 1 front photo with MediaPipe 3D landmarks + RTX Depth Anything V2 "
        "and build non-destructive Shape Keys on the active NBA 2K14 head"
    )

    def execute(self, context):
        props = context.scene.nba2k14_sculpt
        obj = _active_mesh_object(context)
        if obj is None:
            self.report({"ERROR"}, "Select an NBA 2K14 head mesh (e.g. NBA2K14_hihead) first.")
            return {"CANCELLED"}

        photo_path = bpy.path.abspath(props.target_photo.strip())
        if not photo_path or not os.path.isfile(photo_path):
            self.report({"ERROR"}, "Pick a clear front-facing photo first!")
            return {"CANCELLED"}

        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        # Record original vertex count if imported manually outside our Load button
        if "nba2k14_orig_vert_count" not in obj:
            obj["nba2k14_orig_vert_count"] = len(obj.data.vertices)

        # Resolve base player's face_diffuse.png (NEVER accidentally reuse the custom photo/UV sheet!)
        uv_tex = bpy.path.abspath(props.uv_target_texture.strip()) if props.uv_target_texture.strip() else ""
        base_tex = bpy.path.abspath(props.base_texture_override.strip()) if props.base_texture_override.strip() else ""
        if not base_tex or not os.path.isfile(base_tex):
            base_tex = get_face_skin_texture_path(obj, exclude_paths=(photo_path, uv_tex)) or ""

        res = run_pair_analysis(
            target_photo=photo_path,
            base_texture=base_tex if base_tex else None,
            use_depth=bool(props.use_depth_relief),
            preferred_dir=_get_worker_dir_pref(context),
        )
        if not res.get("ok"):
            err = res.get("error") or "AI worker analysis failed."
            props.last_result_msg = f"Error: {err[:100]}"
            self.report({"ERROR"}, err)
            return {"CANCELLED"}

        target_face = res["target"]
        base_face = res.get("base")

        parts = classify_2k14_parts(obj)
        verts = get_base_verts_numpy(obj)
        neck_idxs = find_neck_rim_vertices(obj, parts["Face_Skin"])

        base_uv_dict = build_uv_landmark_dict(base_face)
        base_lm_3d = map_uv_landmarks_to_3d(obj, parts["Face_Skin"], base_uv_dict)

        target_rect = np.asarray(target_face["rectified_xyz"], dtype=np.float64)
        target_dz = np.asarray(target_face["depth_z"], dtype=np.float64) if "depth_z" in target_face else None
        base_dz = (
            np.asarray(base_face["depth_z"], dtype=np.float64)
            if (base_face and "depth_z" in base_face)
            else None
        )

        shape_deltas, stats = compute_autosculpt_shape_keys(
            verts=verts,
            part_masks=parts,
            neck_indices=neck_idxs,
            base_lm_3d=base_lm_3d,
            target_rect_xyz=target_rect,
            target_depth_z=target_dz,
            base_depth_z=base_dz,
            depth_weight=float(props.depth_weight) if props.use_depth_relief else 0.0,
            max_delta_units=float(props.max_sculpt_cm) / 10.0,
            symmetry_blend=float(props.symmetry_blend),
        )

        # Also pre-generate Eyelid_Relax (opt-in slider starting at 0.0)
        # and Tuck_3D_Hair Shape Key if this head has 3D hair cards (e.g. Marc Gasol)
        defaults = {name: 0.0 for name in shape_deltas}
        defaults["AI_Full"] = 1.0
        if np.any(parts["Eyes"]):
            shape_deltas["Eyelid_Relax"] = compute_eyelid_relax_deltas(verts, parts)
            defaults["Eyelid_Relax"] = 0.0
        if np.any(parts["Hair_3D"]):
            shape_deltas["Tuck_3D_Hair"] = compute_hair_tuck_deltas(
                verts, parts["Face_Skin"], parts["Hair_3D"]
            )
            defaults["Tuck_3D_Hair"] = 0.0

        set_shape_keys_from_deltas(obj, verts, shape_deltas, default_values=defaults)

        depth_tag = (
            f" + Depth({res.get('depth_device', 'gpu').upper()})"
            if stats["depth_applied"]
            else ""
        )
        base_tag = "BaseTex" if base_face else "CanonicalUV"
        props.last_result_msg = (
            f"Sculpted ({stats['matched_landmarks']} lms, {base_tag}{depth_tag}, "
            f"max {stats['max_sculpt_cm']} cm)"
        )
        self.report({"INFO"}, props.last_result_msg)
        return {"FINISHED"}


class NBA2K14_OT_reset_sculpt(bpy.types.Operator):
    bl_idname = "nba2k14.reset_sculpt"
    bl_label = "Reset AI Shape Keys"
    bl_description = "Zero out all AI Auto-Sculpt Shape Keys back to the original base headshape"

    def execute(self, context):
        obj = _active_mesh_object(context)
        if obj is None or obj.data.shape_keys is None:
            return {"CANCELLED"}
        for name in AI_SHAPE_KEY_NAMES:
            kb = obj.data.shape_keys.key_blocks.get(name)
            if kb is not None:
                kb.value = 0.0
        obj.data.update()
        self.report({"INFO"}, "Reset all AI Shape Keys to 0.0.")
        return {"FINISHED"}


class NBA2K14_OT_bake_sculpt(bpy.types.Operator):
    bl_idname = "nba2k14.bake_sculpt"
    bl_label = "Apply / Bake Sculpt to Mesh"
    bl_description = (
        "Permanently apply all active AI Shape Key sliders into the mesh so Edit Mode, "
        "Sculpt Mode, and UV Editing work directly on the sculpted head without reverting to Basis"
    )

    def execute(self, context):
        obj = _active_mesh_object(context)
        if obj is None or obj.data.shape_keys is None:
            self.report({"WARNING"}, "No active Shape Keys to apply.")
            return {"CANCELLED"}
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        n = bake_shape_keys_to_mesh(obj)
        self.report(
            {"INFO"},
            f"Baked sculpt permanently into {obj.name} ({n:,} verts)! You can now Edit or Sculpt freely.",
        )
        return {"FINISHED"}


class NBA2K14_OT_auto_align_uv(bpy.types.Operator):
    bl_idname = "nba2k14.auto_align_uv"
    bl_label = "Auto-Align Face_Skin UVs"
    bl_description = (
        "Detect facial landmarks on your custom face texture (e.g. Gemini cyberface sheet) "
        "and smoothly align ONLY Face_Skin UVs to match it while pinning the outer 0..1 border"
    )

    def execute(self, context):
        props = context.scene.nba2k14_sculpt
        obj = _active_mesh_object(context)
        if obj is None:
            self.report({"ERROR"}, "Select an NBA 2K14 head mesh first.")
            return {"CANCELLED"}

        tex_path = bpy.path.abspath(props.uv_target_texture.strip())
        if not tex_path or not os.path.isfile(tex_path):
            self.report({"ERROR"}, "Pick your custom UV face texture image first!")
            return {"CANCELLED"}

        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        # 1. Remember the original base texture BEFORE replacing it on Face_Skin
        base_tex = bpy.path.abspath(props.base_texture_override.strip()) if props.base_texture_override.strip() else ""
        if not base_tex or not os.path.isfile(base_tex):
            base_tex = get_face_skin_texture_path(obj) or ""
        if base_tex and os.path.isfile(base_tex) and "nba2k14_base_tex_path" not in obj:
            obj["nba2k14_base_tex_path"] = base_tex

        # 2. Run MediaPipe landmark detection on BOTH the custom UV sheet and base texture
        target_res = run_single_uv_analysis(
            tex_path, is_uv_sheet=True, preferred_dir=_get_worker_dir_pref(context)
        )
        if not target_res.get("ok"):
            self.report({"ERROR"}, target_res.get("error") or "Could not detect face on UV texture.")
            return {"CANCELLED"}

        base_face = None
        if base_tex and os.path.isfile(base_tex) and os.path.abspath(base_tex) != os.path.abspath(tex_path):
            bres = run_single_uv_analysis(
                base_tex, is_uv_sheet=True, preferred_dir=_get_worker_dir_pref(context)
            )
            if bres.get("ok"):
                base_face = bres["face"]

        # 3. Assign the custom texture to Face_Skin so user sees it live in Material Preview!
        assign_texture_to_face_skin(obj, tex_path)

        # 4. Back up original UVs (if not already backed up) & restore before re-warping cleanly
        ensure_uv_backup(obj)
        restore_uv_backup(obj)

        parts = classify_2k14_parts(obj)
        loop_ids, orig_uvs = extract_face_skin_uv_loops(obj, parts["Face_Skin"])
        if not loop_ids:
            self.report({"ERROR"}, "No Face_Skin UV loops found.")
            return {"CANCELLED"}

        base_uv_lms = build_uv_landmark_dict(base_face)
        target_uv_lms = build_uv_landmark_dict(target_res["face"])

        new_uvs, uv_stats = compute_uv_auto_align(
            orig_uvs,
            base_uv_lms,
            target_uv_lms,
            strength=float(props.uv_align_strength),
        )

        uv_data = obj.data.uv_layers.active.data
        for li, (u, v) in zip(loop_ids, new_uvs):
            uv_data[li].uv.x = float(u)
            uv_data[li].uv.y = float(v)
        obj.data.update()

        self.report(
            {"INFO"},
            f"Aligned Face_Skin UVs ({uv_stats['matched_uv_landmarks']} landmarks, "
            f"max shift {uv_stats['max_uv_shift']:.3f})!",
        )
        return {"FINISHED"}


class NBA2K14_OT_reset_uv(bpy.types.Operator):
    bl_idname = "nba2k14.reset_uv"
    bl_label = "Reset UVs to Original"
    bl_description = "Restore Face_Skin UVs back to the original UVMap_Original backup"

    def execute(self, context):
        obj = _active_mesh_object(context)
        if obj is None:
            return {"CANCELLED"}
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        if restore_uv_backup(obj):
            self.report({"INFO"}, "Restored original UVs from UVMap_Original.")
            return {"FINISHED"}
        self.report({"WARNING"}, "No UVMap_Original backup found yet.")
        return {"CANCELLED"}


class NBA2K14_OT_select_face_skin(bpy.types.Operator):
    bl_idname = "nba2k14.select_face_skin"
    bl_label = "Isolate Face_Skin in UV / Edit Mode"
    bl_description = "Enter Edit Mode and select ONLY Face_Skin (hiding headband/eyes/hair spiderweb in the UV Editor!)"

    def execute(self, context):
        obj = _active_mesh_object(context)
        if obj is None:
            self.report({"ERROR"}, "Select an NBA 2K14 head mesh first.")
            return {"CANCELLED"}
        context.view_layer.objects.active = obj
        obj.select_set(True)
        if obj.mode != "EDIT":
            bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.reveal()
        bpy.ops.mesh.select_all(action="DESELECT")

        target_mi = 0
        for idx, mat in enumerate(obj.data.materials):
            if mat and "face_skin" in mat.name.lower():
                target_mi = idx
                break
        obj.active_material_index = target_mi
        bpy.ops.object.material_slot_select()
        bpy.ops.mesh.hide(unselected=True)
        self.report({"INFO"}, "Isolated Face_Skin! Press Alt+H in Edit Mode anytime to unhide other parts.")
        return {"FINISHED"}


class NBA2K14_OT_build_hair_tuck(bpy.types.Operator):
    bl_idname = "nba2k14.build_hair_tuck"
    bl_label = "Build / Toggle 3D Hair Tuck"
    bl_description = (
        "Create (or toggle) the Tuck_3D_Hair Shape Key to pull 3D hair cards inside the skull "
        "for a clean bald/short-hair head without deleting a single vertex"
    )

    def execute(self, context):
        obj = _active_mesh_object(context)
        if obj is None:
            self.report({"ERROR"}, "Select an NBA 2K14 head mesh first.")
            return {"CANCELLED"}
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        parts = classify_2k14_parts(obj)
        if not np.any(parts["Hair_3D"]):
            self.report({"INFO"}, "This base head has no separate 3D hair card meshes (already clean!).")
            return {"FINISHED"}

        verts = get_base_verts_numpy(obj)
        delta = compute_hair_tuck_deltas(verts, parts["Face_Skin"], parts["Hair_3D"])
        cur_val = 0.0
        if obj.data.shape_keys and "Tuck_3D_Hair" in obj.data.shape_keys.key_blocks:
            cur_val = obj.data.shape_keys.key_blocks["Tuck_3D_Hair"].value
        new_val = 0.0 if cur_val > 0.5 else 1.0
        set_shape_keys_from_deltas(obj, verts, {"Tuck_3D_Hair": delta}, default_values={"Tuck_3D_Hair": new_val})
        self.report(
            {"INFO"},
            "3D Hair tucked cleanly inside skull!" if new_val > 0.5 else "3D Hair restored to original position.",
        )
        return {"FINISHED"}


class NBA2K14_OT_apply_visibility(bpy.types.Operator):
    bl_idname = "nba2k14.apply_visibility"
    bl_label = "Apply Part Visibility"
    bl_description = "Hide or unhide Headband and 3D Hair cards without deleting any vertices"

    def execute(self, context):
        props = context.scene.nba2k14_sculpt
        obj = _active_mesh_object(context)
        if obj is None:
            return {"CANCELLED"}
        parts = classify_2k14_parts(obj)
        hide: set[str] = set()
        if props.hide_headband:
            hide.add("Headband")
        if props.hide_hair_3d:
            hide.add("Hair_3D")
        toggle_part_visibility_edit_hide(obj, parts, hide)
        return {"FINISHED"}


class NBA2K14_OT_export_2k14_obj(bpy.types.Operator, ExportHelper):
    bl_idname = "nba2k14.export_2k14_obj"
    bl_label = "Export 2K14-Ready .OBJ"
    bl_description = (
        "Verify exact NBA 2K14 vertex count, bake active Shape Keys, and export .OBJ with "
        "exact settings (Selected Only, -Z Forward, Y Up, UV Coordinates, Apply Transform)"
    )
    filename_ext = ".obj"
    filter_glob: StringProperty(default="*.obj", options={"HIDDEN"})

    def invoke(self, context, event):
        obj = _active_mesh_object(context)
        if obj is not None:
            stem = obj.name.replace("NBA2K14_", "").strip("_") or "custom_head"
            self.filepath = f"{stem}_autosculpt_hihead.obj"
        return super().invoke(context, event)

    def execute(self, context):
        obj = _active_mesh_object(context)
        if obj is None:
            self.report({"ERROR"}, "Select an NBA 2K14 head mesh to export.")
            return {"CANCELLED"}

        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        cur_verts = len(obj.data.vertices)
        orig_verts = obj.get("nba2k14_orig_vert_count")
        if orig_verts is not None and int(orig_verts) != cur_verts:
            self.report(
                {"ERROR"},
                f"Vertex count changed ({orig_verts:,} -> {cur_verts:,})! "
                "NBA 2K14 requires the exact original vertex count (no Remesh/Dyntopo/Subdivide).",
            )
            return {"CANCELLED"}

        # Ensure ONLY the target 2K14 head is selected (never Empty reference photos!)
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        context.view_layer.objects.active = obj

        # Temporarily unhide any hidden edit-mode faces before export so nothing is missed
        parts = classify_2k14_parts(obj)
        toggle_part_visibility_edit_hide(obj, parts, set())

        fp = bpy.path.abspath(self.filepath)
        try:
            bpy.ops.wm.obj_export(
                filepath=fp,
                export_selected_objects=True,
                global_scale=1.0,
                forward_axis="NEGATIVE_Z",
                up_axis="Y",
                export_uv=True,
                export_normals=True,
                export_materials=True,
                apply_modifiers=True,
            )
        except TypeError:
            bpy.ops.wm.obj_export(
                filepath=fp,
                export_selected_objects=True,
                forward_axis="NEGATIVE_Z",
                up_axis="Y",
            )

        # Re-apply user's viewport visibility checkboxes if any were checked
        props = context.scene.nba2k14_sculpt
        hide: set[str] = set()
        if props.hide_headband:
            hide.add("Headband")
        if props.hide_hair_3d:
            hide.add("Hair_3D")
        if hide:
            toggle_part_visibility_edit_hide(obj, parts, hide)

        self.report(
            {"INFO"},
            f"Exported 2K14-ready .OBJ ({cur_verts:,} verts, Shape Keys + UVs baked): {Path(fp).name}",
        )
        return {"FINISHED"}


class NBA2K14_OT_init_character_creator(bpy.types.Operator):
    bl_idname = "nba2k14.init_character_creator"
    bl_label = "Enable Character Creator Sliders"
    bl_description = (
        "Generate 18 real-time Character Creator facial sliders (Eyes, Nose Pango/Tangos, "
        "Mouth, Gaunt/Chubby Cheeks, Round/Oval Face Shape & Chin) on the active 2K14 head — "
        "works offline and stacks cleanly on top of AI Auto-Sculpt!"
    )

    def execute(self, context):
        obj = _active_mesh_object(context)
        if obj is None:
            self.report({"ERROR"}, "Select an NBA 2K14 head mesh first.")
            return {"CANCELLED"}
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        if "nba2k14_orig_vert_count" not in obj:
            obj["nba2k14_orig_vert_count"] = len(obj.data.vertices)

        parts = classify_2k14_parts(obj)
        verts = get_base_verts_numpy(obj)
        neck_idxs = find_neck_rim_vertices(obj, parts["Face_Skin"])

        cc_deltas, meta = compute_character_creator_shape_keys(verts, parts, neck_idxs)
        # Preserve existing slider values if user is re-initializing on the same head
        defaults: dict[str, float] = {}
        existing_kbs = obj.data.shape_keys.key_blocks if obj.data.shape_keys else None
        for sk in cc_deltas:
            if existing_kbs and sk in existing_kbs:
                defaults[sk] = float(existing_kbs[sk].value)
            else:
                defaults[sk] = 0.0

        set_shape_keys_from_deltas(
            obj,
            verts,
            cc_deltas,
            default_values=defaults,
            slider_min=-1.2,
            slider_max=1.2,
        )
        self.report(
            {"INFO"},
            f"Character Creator ready ({meta['count']} facial sliders, IOD={meta['iod_cm']} cm)! "
            "Drag any slider left/right in real time.",
        )
        return {"FINISHED"}


class NBA2K14_OT_apply_cc_preset(bpy.types.Operator):
    bl_idname = "nba2k14.apply_cc_preset"
    bl_label = "Apply Character Creator Preset"
    bl_description = "Apply a quick facial proportion preset (or reset all 18 sliders to 0)"

    preset: StringProperty(name="Preset", default="reset")

    def execute(self, context):
        obj = _active_mesh_object(context)
        if obj is None:
            self.report({"ERROR"}, "Select an NBA 2K14 head mesh first.")
            return {"CANCELLED"}
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        # Auto-initialize Character Creator sliders if not generated yet!
        if obj.data.shape_keys is None or ALL_CC_SHAPE_KEYS[0] not in obj.data.shape_keys.key_blocks:
            bpy.ops.nba2k14.init_character_creator()

        kbs = obj.data.shape_keys.key_blocks if obj.data.shape_keys else None
        if kbs is None:
            return {"CANCELLED"}

        values = CC_PRESETS.get(self.preset, {})
        for sk in ALL_CC_SHAPE_KEYS:
            if sk in kbs:
                kbs[sk].value = float(values.get(sk, 0.0))
        obj.data.update()
        self.report({"INFO"}, f"Applied Character Creator preset: {self.preset.title()}")
        return {"FINISHED"}


class NBA2K14_OT_fix_hair_material(bpy.types.Operator, ImportHelper):
    bl_idname = "nba2k14.fix_hair_material"
    bl_label = "Load / Fix 3D Hair Texture"
    bl_description = "Load a hair_diffuse.png (from NBA 2K14 Studio's Blender ZIP) and wire Color + Alpha transparency onto 3D hair cards"
    filename_ext = ".png"
    filter_glob: StringProperty(default="*.png;*.tga;*.dds;*.jpg;*.jpeg", options={"HIDDEN"})

    def invoke(self, context, event):
        obj = _active_mesh_object(context)
        if obj is not None:
            for key in ("nba2k14_hair_tex_path", "nba2k14_source_obj"):
                raw = str(obj.get(key) or "")
                if raw:
                    cand = Path(raw) if key == "nba2k14_hair_tex_path" else (Path(raw).parent / "hair_diffuse.png")
                    if cand.is_file():
                        self.filepath = str(cand)
                        break
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        obj = _active_mesh_object(context)
        if obj is None:
            self.report({"ERROR"}, "Select an NBA 2K14 head mesh first.")
            return {"CANCELLED"}
        fp = bpy.path.abspath(self.filepath)
        if not os.path.isfile(fp):
            self.report({"ERROR"}, f"Hair texture not found: {fp}")
            return {"CANCELLED"}
        count, _ = setup_hair_materials_alpha(obj, explicit_hair_image=fp)
        if count == 0:
            self.report({"WARNING"}, "No separate 3D hair material (e.g. Part_12) was found on this mesh.")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Wired 3D hair texture + Alpha cutout on {count} hair material(s): {os.path.basename(fp)}")
        return {"FINISHED"}


CLASSES = (
    NBA2K14_OT_check_worker,
    NBA2K14_OT_import_hihead,
    NBA2K14_OT_auto_sculpt,
    NBA2K14_OT_reset_sculpt,
    NBA2K14_OT_bake_sculpt,
    NBA2K14_OT_init_character_creator,
    NBA2K14_OT_apply_cc_preset,
    NBA2K14_OT_auto_align_uv,
    NBA2K14_OT_reset_uv,
    NBA2K14_OT_select_face_skin,
    NBA2K14_OT_build_hair_tuck,
    NBA2K14_OT_fix_hair_material,
    NBA2K14_OT_apply_visibility,
    NBA2K14_OT_export_2k14_obj,
)
