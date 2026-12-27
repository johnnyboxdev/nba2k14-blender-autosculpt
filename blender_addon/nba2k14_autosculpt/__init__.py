"""
NBA 2K14 Auto-Sculpt — Standalone Blender 4.2+ / 5.1+ Addon.

Uses a local isolated RTX GPU AI worker (MediaPipe 478 3D Landmarks + Depth Anything V2)
to automatically sculpt any NBA 2K14 *_hihead.obj from 1 front photo using non-destructive
Shape Keys, auto-align Face_Skin UVs, tuck 3D hair cards inside the skull, and safely
export a 2K14-ready .OBJ preserving exact vertex count.
"""

from __future__ import annotations

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty

from . import operators, ui_panel


bl_info = {
    "name": "NBA 2K14 Auto-Sculpt",
    "author": "johnnyboxdev",
    "version": (1, 1, 1),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar (N) > 2K14 Sculpt",
    "description": "AI single-photo 3D cyberface sculpting, Character Creator sliders, UV auto-align, hair tuck & safe .OBJ export for NBA 2K14",
    "category": "Mesh",
}


def _on_visibility_toggle(self, context):
    try:
        bpy.ops.nba2k14.apply_visibility()
    except Exception:
        pass


class NBA2K14AutoSculptPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    worker_dir: StringProperty(
        name="Repo / AI Worker Folder",
        description="Path to your cloned nba2k14-blender-autosculpt folder containing ai_worker/",
        subtype="DIR_PATH",
        default="",
    )

    def draw(self, context):
        layout = self.layout
        layout.label(text="Point this to your cloned nba2k14-blender-autosculpt folder (after running Setup_AI_Worker.bat):")
        layout.prop(self, "worker_dir")


class NBA2K14SculptProperties(bpy.types.PropertyGroup):
    worker_dir: StringProperty(
        name="AI Worker Folder",
        description="Path to your cloned nba2k14-blender-autosculpt folder (auto-detected if left blank)",
        subtype="DIR_PATH",
        default="",
    )
    worker_status: StringProperty(
        name="Worker Status",
        default="",
    )
    target_photo: StringProperty(
        name="Front Photo",
        description="Clear front-facing portrait photo of the person to auto-sculpt (NOT a stretched UV sheet)",
        subtype="FILE_PATH",
        default="",
    )
    base_texture_override: StringProperty(
        name="Base Texture Override",
        description="Optional base face_diffuse.png override (auto-read from Face_Skin material if blank)",
        subtype="FILE_PATH",
        default="",
    )
    use_depth_relief: BoolProperty(
        name="Use RTX Depth Anything V2",
        description="Fuse monocular 3D depth estimation on your RTX GPU for richer nose, cheek, brow & chin depth",
        default=True,
    )
    depth_weight: FloatProperty(
        name="Depth Relief",
        description="Blend weight of RTX Depth Anything V2 3D depth relief",
        default=0.20,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    symmetry_blend: FloatProperty(
        name="Symmetry",
        description="Gentle left-right symmetry stabilization to cancel slight single-photo angle bias",
        default=0.35,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    max_sculpt_cm: FloatProperty(
        name="Max Move (cm)",
        description="Safety cap per facial landmark (in cm) to prevent wild mesh spikes",
        default=2.8,
        min=0.8,
        max=5.5,
    )
    uv_target_texture: StringProperty(
        name="Custom Face Texture",
        description="Your custom cyberface UV texture (e.g. Gemini-generated face sheet) to auto-align Face_Skin UVs onto",
        subtype="FILE_PATH",
        default="",
    )
    uv_align_strength: FloatProperty(
        name="UV Align Strength",
        description="Strength of 2D Thin-Plate Spline Face_Skin UV alignment",
        default=1.0,
        min=0.1,
        max=1.25,
        subtype="FACTOR",
    )
    hide_headband: BoolProperty(
        name="Hide Headband",
        description="Hide the Headband mesh while sculpting (safe — deletes zero vertices)",
        default=False,
        update=_on_visibility_toggle,
    )
    hide_hair_3d: BoolProperty(
        name="Hide 3D Hair",
        description="Hide 3D hair cards while sculpting (safe — deletes zero vertices)",
        default=False,
        update=_on_visibility_toggle,
    )
    cc_category: EnumProperty(
        name="Section",
        description="Filter Character Creator facial sliders by region",
        items=[
            ("ALL", "All", "Show all 18 Character Creator facial sliders"),
            ("EYES", "Eyes", "Eye height, spacing, size & brow ridge"),
            ("NOSE", "Nose", "Nose bridge (Asian/Tangos), tip, width, length & tilt"),
            ("MOUTH", "Mouth", "Mouth height, width & lip fullness"),
            ("CHEEKS", "Cheeks", "Gaunt/Chubby cheeks, high cheekbones & jaw width"),
            ("SHAPE", "Shape", "Round/Oval face shape, chin length & chin depth"),
        ],
        default="ALL",
    )
    last_result_msg: StringProperty(
        name="Last Result",
        default="",
    )


_CLASSES = (
    NBA2K14AutoSculptPreferences,
    NBA2K14SculptProperties,
    *operators.CLASSES,
    *ui_panel.CLASSES,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.nba2k14_sculpt = PointerProperty(type=NBA2K14SculptProperties)


def unregister():
    if hasattr(bpy.types.Scene, "nba2k14_sculpt"):
        del bpy.types.Scene.nba2k14_sculpt
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
