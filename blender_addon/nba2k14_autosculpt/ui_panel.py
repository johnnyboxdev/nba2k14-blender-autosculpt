"""
Blender 3D Viewport N-Panel UI ("2K14 Sculpt") for NBA 2K14 Auto-Sculpt.
"""

from __future__ import annotations

import bpy
import numpy as np

from .character_creator import ALL_CC_SHAPE_KEYS, CC_SLIDER_GROUPS
from .mesh_utils import classify_2k14_parts
from .operators import AI_SHAPE_KEY_NAMES, _active_mesh_object


class NBA2K14_PT_main_panel(bpy.types.Panel):
    bl_label = "NBA 2K14 Auto-Sculpt"
    bl_idname = "NBA2K14_PT_main_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "2K14 Sculpt"

    def draw(self, context):
        layout = self.layout
        props = context.scene.nba2k14_sculpt
        obj = _active_mesh_object(context)

        # --- 0. AI Worker & RTX GPU Status ---
        box_w = layout.box()
        row = box_w.row(align=True)
        row.label(text="AI Worker (RTX GPU)", icon="SHADERFX")
        row.operator("nba2k14.check_worker", text="Check", icon="FILE_REFRESH")
        box_w.prop(props, "worker_dir", text="Folder")
        if props.worker_status:
            icon = "CHECKMARK" if props.worker_status.startswith("OK:") else "ERROR"
            box_w.label(text=props.worker_status, icon=icon)

        # --- 1. Load 2K14 Head ---
        box_h = layout.box()
        box_h.label(text="1. Base 2K14 Head (.OBJ)", icon="MESH_DATA")
        box_h.operator("nba2k14.import_hihead", text="Import *_hihead.obj", icon="IMPORT")
        if obj is not None:
            cur_v = len(obj.data.vertices)
            orig_v = obj.get("nba2k14_orig_vert_count")
            v_ok = orig_v is None or int(orig_v) == cur_v
            box_h.label(
                text=f"Active: {obj.name} ({cur_v:,} verts)",
                icon="CHECKMARK" if v_ok else "ERROR",
            )
            if not v_ok:
                box_h.label(text=f"Vertex mismatch! Orig: {int(orig_v):,}", icon="CANCEL")
        else:
            box_h.label(text="No 2K14 head selected yet.", icon="INFO")

        # --- 2. AI Auto-Sculpt from 1 Front Photo ---
        box_s = layout.box()
        box_s.label(text="2. AI Photo Auto-Sculpt", icon="SCULPTMODE_HLT")
        box_s.prop(props, "target_photo", text="Front Photo")
        box_s.prop(props, "use_depth_relief", text="Use RTX Depth Anything V2 (3D Depth)")
        if props.use_depth_relief:
            box_s.prop(props, "depth_weight", slider=True)
        row_s = box_s.row(align=True)
        row_s.prop(props, "symmetry_blend", slider=True)
        row_s.prop(props, "max_sculpt_cm", slider=True)

        big = box_s.row()
        big.scale_y = 1.35
        big.operator("nba2k14.auto_sculpt", text="Auto-Sculpt 3D Head", icon="MOD_WARP")
        if props.last_result_msg:
            box_s.label(text=props.last_result_msg, icon="INFO")

        # --- 3. Live Non-Destructive Shape Key Sliders ---
        if obj is not None and obj.data.shape_keys is not None:
            kbs = obj.data.shape_keys.key_blocks
            present_ai = [n for n in AI_SHAPE_KEY_NAMES if n in kbs]
            if present_ai:
                box_k = layout.box()
                hdr = box_k.row(align=True)
                hdr.label(text="3. Live Likeness Sliders", icon="SHAPEKEY_DATA")
                hdr.operator("nba2k14.reset_sculpt", text="Reset", icon="LOOP_BACK")

                if "AI_Full" in kbs:
                    box_k.prop(kbs["AI_Full"], "value", text="Overall AI Likeness", slider=True)
                if "Eyelid_Relax" in kbs:
                    box_k.prop(kbs["Eyelid_Relax"], "value", text="Relax / Narrow Eyelids", slider=True)
                box_k.separator(factor=0.4)

                labels = {
                    "AI_Cheeks_Jaw": "Cheeks & Jaw",
                    "AI_Nose": "Nose Bridge & Tip",
                    "AI_Eyes_Brow": "Eyes & Eyebrows",
                    "AI_Lips_Mouth": "Lips & Mouth",
                    "AI_Chin": "Chin",
                    "AI_Skull_Forehead": "Forehead & Temples",
                }
                for key_name, nice_label in labels.items():
                    if key_name in kbs:
                        box_k.prop(kbs[key_name], "value", text=nice_label, slider=True)

                box_k.separator(factor=0.5)
                bake_row = box_k.row()
                bake_row.scale_y = 1.2
                bake_row.operator(
                    "nba2k14.bake_sculpt",
                    text="Apply / Bake Sculpt to Mesh (for Edit/Sculpt)",
                    icon="CHECKMARK",
                )

        # --- 4. 1-Click Auto UV Align ---
        box_u = layout.box()
        box_u.label(text="4. Auto-Align Face_Skin UVs", icon="UV")
        box_u.prop(props, "uv_target_texture", text="Face Texture")
        box_u.prop(props, "uv_align_strength", slider=True)
        row_u = box_u.row(align=True)
        row_u.operator("nba2k14.auto_align_uv", text="Auto-Align UVs", icon="UV_SYNC_SELECT")
        row_u.operator("nba2k14.reset_uv", text="Reset", icon="LOOP_BACK")
        box_u.operator("nba2k14.select_face_skin", text="Isolate Face_Skin (Clean UV View)", icon="RESTRICT_SELECT_OFF")

        # --- 5. 3D Hair & Headband Helpers ---
        box_hair = layout.box()
        box_hair.label(text="5. Hair & Headband Helpers", icon="MOD_CLOTH")
        row_v = box_hair.row(align=True)
        row_v.prop(props, "hide_headband", toggle=True)
        row_v.prop(props, "hide_hair_3d", toggle=True)
        box_hair.operator("nba2k14.fix_hair_material", text="Load / Fix 3D Hair Texture & Alpha", icon="IMAGE_ALPHA")
        box_hair.operator("nba2k14.build_hair_tuck", text="Tuck / Untuck 3D Hair Inside Skull", icon="STRANDS")
        if obj is not None and obj.data.shape_keys and "Tuck_3D_Hair" in obj.data.shape_keys.key_blocks:
            box_hair.prop(
                obj.data.shape_keys.key_blocks["Tuck_3D_Hair"],
                "value",
                text="Tuck 3D Hair Amount",
                slider=True,
            )

        # --- 6. Safe 2K14 Export ---
        box_e = layout.box()
        box_e.label(text="6. Safe Export to NBA 2K14 Studio", icon="EXPORT")
        exp = box_e.row()
        exp.scale_y = 1.3
        exp.operator("nba2k14.export_2k14_obj", text="Export 2K14-Ready .OBJ", icon="EXPORT")


_CAT_INDEX = {
    "EYES": 0,
    "NOSE": 1,
    "MOUTH": 2,
    "CHEEKS": 3,
    "SHAPE": 4,
}


class NBA2K14_PT_character_creator_panel(bpy.types.Panel):
    bl_label = "Character Creator Sliders"
    bl_idname = "NBA2K14_PT_character_creator_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "2K14 Sculpt"
    bl_order = 1

    def draw(self, context):
        layout = self.layout
        props = context.scene.nba2k14_sculpt
        obj = _active_mesh_object(context)

        if obj is None:
            layout.label(text="Select an NBA 2K14 head mesh first.", icon="INFO")
            return

        kbs = obj.data.shape_keys.key_blocks if obj.data.shape_keys else None
        has_cc = bool(kbs and any(sk in kbs for sk in ALL_CC_SHAPE_KEYS))

        # Top init / refresh + quick presets
        top_row = layout.row()
        top_row.scale_y = 1.25
        top_row.operator(
            "nba2k14.init_character_creator",
            text="Rebuild Sliders" if has_cc else "Enable Character Creator Sliders (18)",
            icon="OUTLINER_OB_ARMATURE",
        )

        # Quick 1-click starting presets
        pbox = layout.box()
        pbox.label(text="Quick Presets (Stacks w/ AI Sculpt)", icon="PRESET")
        prow = pbox.row(align=True)
        for pid, plabel in (
            ("filipino", "Filipino"),
            ("chubby", "Chubby"),
            ("tangos", "Tangos"),
            ("reset", "Reset"),
        ):
            op = prow.operator("nba2k14.apply_cc_preset", text=plabel)
            op.preset = pid

        if not has_cc:
            layout.label(text="Click 'Enable' or a preset to sculpt live!", icon="INFO")
            return

        # Category tabs so the user can focus on Nose / Cheeks / Eyes / Shape easily
        row_cat = layout.row(align=True)
        row_cat.prop(props, "cc_category", expand=True)

        sel_cat = props.cc_category
        for grp_idx, (grp_title, items) in enumerate(CC_SLIDER_GROUPS):
            if sel_cat != "ALL" and _CAT_INDEX.get(sel_cat) != grp_idx:
                continue
            gbox = layout.box()
            gbox.label(text=grp_title, icon="MOD_SIMPLEDEFORM")
            for sk_name, short_label, neg_lbl, pos_lbl in items:
                if sk_name not in kbs:
                    continue
                gbox.prop(
                    kbs[sk_name],
                    "value",
                    text=f"{short_label} ({neg_lbl} <-> {pos_lbl})",
                    slider=True,
                )

        # Bake button right inside Character Creator panel too!
        layout.separator(factor=0.4)
        bake_row = layout.row()
        bake_row.scale_y = 1.2
        bake_row.operator(
            "nba2k14.bake_sculpt",
            text="Apply / Bake All Sliders to Mesh",
            icon="CHECKMARK",
        )


CLASSES = (
    NBA2K14_PT_main_panel,
    NBA2K14_PT_character_creator_panel,
)
