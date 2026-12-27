"""
Blender mesh utilities for NBA 2K14 cyberface hihead objects.

Handles material-based anatomical part classification (Face_Skin, Eyes, Mouth_Teeth,
Headband, Hair_3D), UV-to-3D barycentric landmark lookup (works on ANY base player's
vertex count!), neck-rim boundary detection, Shape Key management, and UV backups.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import bpy
import bmesh
import numpy as np

from .tps_math import ALL_CONTROL_INDICES, CANONICAL_2K14_UV_FALLBACK


def classify_2k14_parts(obj: bpy.types.Object) -> dict[str, np.ndarray]:
    """
    Classify every vertex of an NBA 2K14 hihead mesh into boolean masks:
      - Face_Skin
      - Eyes
      - Mouth_Teeth
      - Headband
      - Hair_3D (any extra hair card materials like Part_12 / Hair)
    Works on ANY player's hihead.obj regardless of vertex count or draw call count!
    """
    mesh = obj.data
    n = len(mesh.vertices)
    masks: dict[str, np.ndarray] = {
        "Face_Skin": np.zeros(n, dtype=bool),
        "Eyes": np.zeros(n, dtype=bool),
        "Mouth_Teeth": np.zeros(n, dtype=bool),
        "Headband": np.zeros(n, dtype=bool),
        "Hair_3D": np.zeros(n, dtype=bool),
    }

    mat_names = [m.name if m else "" for m in mesh.materials]
    if not mat_names:
        masks["Face_Skin"][:] = True
        return masks

    def _bucket(name: str) -> str:
        low = name.lower()
        if "face_skin" in low or low == "skin":
            return "Face_Skin"
        if "eye" in low:
            return "Eyes"
        if "mouth" in low or "teeth" in low or "tongue" in low:
            return "Mouth_Teeth"
        if "headband" in low or "band" in low:
            return "Headband"
        return "Hair_3D"

    for poly in mesh.polygons:
        mi = poly.material_index
        mname = mat_names[mi] if 0 <= mi < len(mat_names) else ""
        b = _bucket(mname)
        for vi in poly.vertices:
            masks[b][vi] = True

    # Fallback if material names were renamed: largest material bucket is Face_Skin
    if not np.any(masks["Face_Skin"]):
        counts = {}
        for poly in mesh.polygons:
            counts[poly.material_index] = counts.get(poly.material_index, 0) + 1
        if counts:
            biggest = max(counts, key=counts.get)
            masks["Hair_3D"][:] = False
            for poly in mesh.polygons:
                if poly.material_index == biggest:
                    for vi in poly.vertices:
                        masks["Face_Skin"][vi] = True
                else:
                    mname = mat_names[poly.material_index] if poly.material_index < len(mat_names) else ""
                    b = _bucket(mname)
                    if b == "Face_Skin":
                        b = "Hair_3D"
                    for vi in poly.vertices:
                        masks[b][vi] = True

    return masks


def get_base_verts_numpy(obj: bpy.types.Object) -> np.ndarray:
    """Read Basis (original un-sculpted) local vertex coordinates as (N, 3) float64."""
    mesh = obj.data
    n = len(mesh.vertices)
    if mesh.shape_keys and mesh.shape_keys.key_blocks:
        basis = mesh.shape_keys.key_blocks[0]
        coords = np.empty(n * 3, dtype=np.float32)
        basis.data.foreach_get("co", coords)
        return coords.reshape((n, 3)).astype(np.float64)
    coords = np.empty(n * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", coords)
    return coords.reshape((n, 3)).astype(np.float64)


def find_neck_rim_vertices(obj: bpy.types.Object, skin_mask: np.ndarray) -> np.ndarray:
    """
    Detect bottom neck-rim boundary vertices on Face_Skin so the neck-to-body seam
    stays strictly locked during auto-sculpting.
    """
    verts = get_base_verts_numpy(obj)
    skin_idxs = np.nonzero(skin_mask)[0]
    if len(skin_idxs) == 0:
        return np.zeros(0, dtype=np.int64)

    y_min = float(verts[skin_idxs, 1].min())
    y_max = float(verts[skin_idxs, 1].max())
    low_thresh = y_min + (y_max - y_min) * 0.14

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    neck = []
    for v in bm.verts:
        if not skin_mask[v.index]:
            continue
        if verts[v.index, 1] <= low_thresh and any(e.is_boundary for e in v.link_edges):
            neck.append(v.index)
    bm.free()

    # Fallback if mesh has no open boundary edges: take lowest 5% of Face_Skin vertices
    if not neck:
        cut = y_min + (y_max - y_min) * 0.05
        neck = [int(i) for i in skin_idxs if verts[i, 1] <= cut]
    return np.asarray(sorted(set(neck)), dtype=np.int64)


def map_uv_landmarks_to_3d(
    obj: bpy.types.Object,
    skin_mask: np.ndarray,
    uv_landmarks: dict[int, tuple[float, float]],
) -> dict[int, np.ndarray]:
    """
    Map 2D UV landmarks (u, v_blender) onto exact 3D surface positions on Face_Skin
    via barycentric triangle interpolation (with nearest-UV vertex fallback).
    Works cleanly on ANY NBA 2K14 player mesh regardless of topology or vertex count!
    """
    mesh = obj.data
    # Always use the un-warped UVMap_Original if the user already ran Auto-Align UVs!
    uv_layer = mesh.uv_layers.get("UVMap_Original") or mesh.uv_layers.active
    if uv_layer is None:
        raise ValueError("Selected mesh has no active UV map.")

    verts = get_base_verts_numpy(obj)
    uv_data = uv_layer.data

    # Collect Face_Skin triangles in UV and 3D space
    tris_uv = []
    tris_3d = []
    skin_uv_by_vert: dict[int, tuple[float, float]] = {}

    for poly in mesh.polygons:
        pvs = list(poly.vertices)
        if not all(skin_mask[vi] for vi in pvs):
            continue
        loops = list(poly.loop_indices)
        p_uvs = [(float(uv_data[li].uv.x), float(uv_data[li].uv.y)) for li in loops]
        for vi, uv in zip(pvs, p_uvs):
            if vi not in skin_uv_by_vert:
                skin_uv_by_vert[vi] = uv
        # Fan-triangulate polygon (2K14 OBJs are already triangles)
        for k in range(1, len(pvs) - 1):
            tris_uv.append((p_uvs[0], p_uvs[k], p_uvs[k + 1]))
            tris_3d.append((verts[pvs[0]], verts[pvs[k]], verts[pvs[k + 1]]))

    if not tris_uv:
        raise ValueError("No Face_Skin triangles found in selected mesh.")

    t_uv = np.asarray(tris_uv, dtype=np.float64)   # (T, 3, 2)
    t_3d = np.asarray(tris_3d, dtype=np.float64)   # (T, 3, 3)

    a = t_uv[:, 0, :]
    b = t_uv[:, 1, :]
    c = t_uv[:, 2, :]
    v0 = b - a
    v1 = c - a
    denom = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    valid_tri = np.abs(denom) > 1e-12
    safe_denom = np.where(valid_tri, denom, 1.0)

    skin_v_ids = np.array(list(skin_uv_by_vert.keys()), dtype=np.int64)
    skin_v_uvs = np.array(list(skin_uv_by_vert.values()), dtype=np.float64)

    out: dict[int, np.ndarray] = {}
    for lm_idx, (u, v) in uv_landmarks.items():
        p = np.array([u, v], dtype=np.float64)
        v2 = p[None, :] - a
        w1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / safe_denom
        w2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / safe_denom
        w0 = 1.0 - w1 - w2

        inside = valid_tri & (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        hits = np.nonzero(inside)[0]
        if len(hits) > 0:
            # If multiple triangles overlap (rare), pick front-most (+Z)
            best_t = hits[0]
            best_p = w0[best_t] * t_3d[best_t, 0] + w1[best_t] * t_3d[best_t, 1] + w2[best_t] * t_3d[best_t, 2]
            if len(hits) > 1:
                for ht in hits[1:]:
                    cand = w0[ht] * t_3d[ht, 0] + w1[ht] * t_3d[ht, 1] + w2[ht] * t_3d[ht, 2]
                    if cand[2] > best_p[2]:
                        best_p = cand
            out[lm_idx] = best_p
        else:
            # Nearest Face_Skin UV vertex fallback
            d2 = np.sum((skin_v_uvs - p[None, :]) ** 2, axis=1)
            nearest_vi = int(skin_v_ids[int(np.argmin(d2))])
            out[lm_idx] = verts[nearest_vi].copy()

    return out


def get_face_skin_texture_path(
    obj: bpy.types.Object,
    exclude_paths: tuple[str, ...] = (),
) -> str | None:
    """Find the original base player's face_diffuse.png for accurate base landmark matching."""
    excluded = {os.path.normcase(os.path.abspath(p)) for p in exclude_paths if p}

    def _allowed(path_str: str | None) -> str | None:
        if not path_str or not os.path.isfile(path_str):
            return None
        if os.path.normcase(os.path.abspath(path_str)) in excluded:
            return None
        return path_str

    stored = _allowed(str(obj.get("nba2k14_base_tex_path") or ""))
    if stored:
        return stored

    src_obj = str(obj.get("nba2k14_source_obj") or "")
    if src_obj:
        sib = _allowed(str(Path(src_obj).parent / "face_diffuse.png"))
        if sib:
            return sib

    mesh = obj.data
    for mat in mesh.materials:
        if mat is None:
            continue
        if "face_skin" not in mat.name.lower() and len(mesh.materials) > 1:
            continue
        if mat.use_nodes and mat.node_tree:
            for node in mat.node_tree.nodes:
                if node.type == "TEX_IMAGE" and node.image is not None:
                    fp = _allowed(bpy.path.abspath(node.image.filepath))
                    if fp:
                        return fp
    return None


def assign_texture_to_face_skin(obj: bpy.types.Object, image_path: str) -> bool:
    """Load an image into Blender and wire it into Face_Skin's Principled BSDF Base Color."""
    if not image_path or not os.path.isfile(image_path):
        return False
    mesh = obj.data
    target_mat = None
    for mat in mesh.materials:
        if mat and "face_skin" in mat.name.lower():
            target_mat = mat
            break
    if target_mat is None and mesh.materials:
        target_mat = mesh.materials[0]
    if target_mat is None:
        return False

    img = bpy.data.images.load(image_path, check_existing=True)
    try:
        img.reload()
    except Exception:
        pass

    target_mat.use_nodes = True
    nt = target_mat.node_tree
    tex_node = None
    bsdf = None
    for node in nt.nodes:
        if node.type == "TEX_IMAGE":
            tex_node = node
        elif node.type == "BSDF_PRINCIPLED":
            bsdf = node
    if tex_node is None:
        tex_node = nt.nodes.new("ShaderNodeTexImage")
        tex_node.location = (-360, 260)
    tex_node.image = img
    if bsdf is not None:
        nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    return True


def _is_hair_material_name(name: str) -> bool:
    low = (name or "").lower()
    if "face_skin" in low or low == "skin":
        return False
    if "eye" in low or "mouth" in low or "teeth" in low or "tongue" in low:
        return False
    if "headband" in low or "band" in low:
        return False
    return True


def setup_hair_materials_alpha(
    obj: bpy.types.Object,
    source_obj_path: str | None = None,
    explicit_hair_image: str | None = None,
) -> tuple[int, str | None]:
    """
    Wire `hair_diffuse.png` (Color + Alpha cutout) onto all 3D hair materials (`Part_12`, etc.)
    with double-sided hair cards and matte hair roughness for Blender 4.2+ / 5.1+ EEVEE.

    Returns (updated_material_count, resolved_hair_image_path).
    """
    mesh = obj.data
    hair_mats = [m for m in mesh.materials if m is not None and _is_hair_material_name(m.name)]
    if not hair_mats:
        return (0, None)

    # Resolve hair_diffuse.png path
    hair_path: str | None = None
    candidates: list[str] = []
    if explicit_hair_image:
        candidates.append(explicit_hair_image)
    for src in (source_obj_path, str(obj.get("nba2k14_source_obj") or ""), str(obj.get("nba2k14_base_tex_path") or "")):
        if src:
            candidates.append(str(Path(src).parent / "hair_diffuse.png"))

    for c in candidates:
        if c and os.path.isfile(c):
            hair_path = c
            break

    # Fallback: check if any hair material already references an existing hair image
    if hair_path is None:
        for mat in hair_mats:
            if mat.use_nodes and mat.node_tree:
                for node in mat.node_tree.nodes:
                    if node.type == "TEX_IMAGE" and node.image is not None:
                        fp = bpy.path.abspath(node.image.filepath)
                        if fp and os.path.isfile(fp) and "face_diffuse" not in os.path.basename(fp).lower():
                            hair_path = fp
                            break
            if hair_path:
                break

    if not hair_path:
        return (0, None)

    img = bpy.data.images.load(hair_path, check_existing=True)
    try:
        img.reload()
    except Exception:
        pass
    try:
        img.alpha_mode = "STRAIGHT"
    except Exception:
        pass

    updated = 0
    for mat in hair_mats:
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = None
        tex_nodes = []
        for node in nt.nodes:
            if node.type == "BSDF_PRINCIPLED":
                bsdf = node
            elif node.type == "TEX_IMAGE":
                tex_nodes.append(node)

        if bsdf is None:
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            bsdf.location = (0, 0)

        # Keep a single clean TEX_IMAGE node (Blender's MTL importer sometimes creates a second
        # grayscale map_d node that uses Color instead of Alpha!).
        if tex_nodes:
            tex_node = tex_nodes[0]
            for extra in tex_nodes[1:]:
                nt.nodes.remove(extra)
        else:
            tex_node = nt.nodes.new("ShaderNodeTexImage")
            tex_node.location = (-360, 260)

        tex_node.image = img
        # Clear any stale links into Base Color / Alpha before re-wiring cleanly
        for inp_name in ("Base Color", "Alpha"):
            if inp_name in bsdf.inputs:
                for lk in list(bsdf.inputs[inp_name].links):
                    nt.links.remove(lk)

        if "Base Color" in bsdf.inputs:
            nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
        if "Alpha" in bsdf.inputs and "Alpha" in tex_node.outputs:
            nt.links.new(tex_node.outputs["Alpha"], bsdf.inputs["Alpha"])
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = 0.72
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.25

        # Single-sided 2K14 hair cards must be visible from both sides with alpha cutouts
        try:
            mat.use_backface_culling = False
        except Exception:
            pass
        try:
            if hasattr(mat, "surface_render_method"):
                mat.surface_render_method = "DITHERED"
        except Exception:
            pass
        try:
            if hasattr(mat, "blend_method"):
                mat.blend_method = "HASHED"
        except Exception:
            pass

        updated += 1

    obj["nba2k14_hair_tex_path"] = hair_path
    return (updated, hair_path)


def set_shape_keys_from_deltas(
    obj: bpy.types.Object,
    basis_verts: np.ndarray,
    deltas_by_name: dict[str, np.ndarray],
    *,
    default_values: dict[str, float] | None = None,
    slider_min: float = -0.5,
    slider_max: float = 1.6,
) -> list[str]:
    """
    Create or update Blender Shape Keys on `obj` cleanly (preserving exact vertex count!).
    Ensures 'Basis' exists first, then writes each shape key = basis_verts + delta.
    """
    mesh = obj.data
    if mesh.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)

    created: list[str] = []
    defaults = default_values or {}
    for sk_name, delta in deltas_by_name.items():
        kb = mesh.shape_keys.key_blocks.get(sk_name)
        if kb is None:
            kb = obj.shape_key_add(name=sk_name, from_mix=False)
        coords = (basis_verts + delta).astype(np.float32).ravel()
        kb.data.foreach_set("co", coords)
        kb.slider_min = float(slider_min)
        kb.slider_max = float(slider_max)
        if sk_name in defaults:
            kb.value = float(defaults[sk_name])
        created.append(sk_name)

    # Select AI_Full (or latest non-Basis key) and enable Shape Key Edit Mode so Edit/Sculpt mode
    # immediately shows and edits the sculpted head instead of reverting to Basis!
    key_blocks = mesh.shape_keys.key_blocks
    ai_full_idx = key_blocks.find("AI_Full")
    if ai_full_idx >= 0:
        obj.active_shape_key_index = ai_full_idx
    elif len(key_blocks) > 1:
        obj.active_shape_key_index = len(key_blocks) - 1
    obj.use_shape_key_edit_mode = True

    mesh.update()
    return created


def bake_shape_keys_to_mesh(obj: bpy.types.Object) -> int:
    """
    Permanently bake all active Shape Keys (overall likeness, regional sliders, hair tuck)
    into the mesh vertices so Edit Mode, Sculpt Mode, and UV Editing work directly on the
    sculpted head without reverting to Basis. Preserves exact vertex count and UVs.
    """
    mesh = obj.data
    if mesh.shape_keys is None or not mesh.shape_keys.key_blocks:
        return 0
    baked = obj.shape_key_add(name="__NBA2K14_Baked__", from_mix=True)
    n = len(mesh.vertices)
    coords = np.empty(n * 3, dtype=np.float32)
    baked.data.foreach_get("co", coords)

    basis = mesh.shape_keys.key_blocks[0]
    basis.data.foreach_set("co", coords)
    for kb in list(reversed(mesh.shape_keys.key_blocks)):
        obj.shape_key_remove(kb)

    mesh.vertices.foreach_set("co", coords)
    mesh.update()
    return n


def toggle_part_visibility_edit_hide(
    obj: bpy.types.Object,
    part_masks: dict[str, np.ndarray],
    hide_parts: set[str],
) -> None:
    """
    Hide or unhide specific NBA 2K14 mesh parts (Headband, Hair_3D, Eyes, Mouth_Teeth)
    safely without deleting a single vertex.
    """
    mesh = obj.data
    prev_mode = obj.mode
    if prev_mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    hide_v = np.zeros(len(mesh.vertices), dtype=bool)
    for part in hide_parts:
        m = part_masks.get(part)
        if m is not None:
            hide_v |= m

    for v in mesh.vertices:
        v.hide = bool(hide_v[v.index])
    for poly in mesh.polygons:
        poly.hide = any(bool(hide_v[vi]) for vi in poly.vertices)
    for edge in mesh.edges:
        edge.hide = bool(hide_v[edge.vertices[0]] or hide_v[edge.vertices[1]])
    mesh.update()

    if prev_mode != "OBJECT":
        try:
            bpy.ops.object.mode_set(mode=prev_mode)
        except Exception:
            pass


def extract_face_skin_uv_loops(
    obj: bpy.types.Object,
    skin_mask: np.ndarray,
) -> tuple[list[int], np.ndarray]:
    """Return (loop_indices, (K, 2) UV array) for all loops belonging to Face_Skin polygons."""
    mesh = obj.data
    uv_layer = mesh.uv_layers.active
    if uv_layer is None:
        raise ValueError("Active mesh has no UV map.")
    uv_data = uv_layer.data

    loop_ids: list[int] = []
    uvs: list[tuple[float, float]] = []
    for poly in mesh.polygons:
        if all(skin_mask[vi] for vi in poly.vertices):
            for li in poly.loop_indices:
                loop_ids.append(li)
                uvs.append((float(uv_data[li].uv.x), float(uv_data[li].uv.y)))
    return loop_ids, np.asarray(uvs, dtype=np.float64)


def ensure_uv_backup(obj: bpy.types.Object) -> None:
    """Save a one-time backup UV layer ('UVMap_Original') before auto-aligning UVs."""
    mesh = obj.data
    active = mesh.uv_layers.active
    if active is None or "UVMap_Original" in mesh.uv_layers:
        return
    backup = mesh.uv_layers.new(name="UVMap_Original", do_init=True)
    for i in range(len(active.data)):
        backup.data[i].uv = active.data[i].uv.copy()
    mesh.uv_layers.active = active


def restore_uv_backup(obj: bpy.types.Object) -> bool:
    """Restore Face_Skin UVs from 'UVMap_Original' backup."""
    mesh = obj.data
    active = mesh.uv_layers.active
    backup = mesh.uv_layers.get("UVMap_Original")
    if active is None or backup is None:
        return False
    for i in range(len(active.data)):
        active.data[i].uv = backup.data[i].uv.copy()
    mesh.update()
    return True


def build_uv_landmark_dict(
    face_data: dict[str, Any] | None,
) -> dict[int, tuple[float, float]]:
    """Convert analyze_face.py's uv_blender list into dict[mp_idx -> (u, v_blender)]."""
    if not face_data or "uv_blender" not in face_data:
        return dict(CANONICAL_2K14_UV_FALLBACK)
    uv_list = face_data["uv_blender"]
    out: dict[int, tuple[float, float]] = {}
    for idx in ALL_CONTROL_INDICES:
        if idx < len(uv_list):
            out[idx] = (float(uv_list[idx][0]), float(uv_list[idx][1]))
    return out
