"""
Procedural Character Creator Morph Engine for NBA 2K14 Cyberfaces (pure NumPy).

Generates 18 bipolar (-1.0 .. +1.0) anatomical Blender Shape Keys that work on ANY
NBA 2K14 *_hihead.obj regardless of vertex count or base player, with:
  - Strict bottom neck-seam lock (zero head-to-body gap in-game)
  - Rigid Eye & Mouth_Teeth socket coupling (zero eyeball/teeth clipping)
  - Smooth carry onto Headband & 3D Hair cards (for face shape / brow changes)
  - Additive stacking with AI Auto-Sculpt Shape Keys!
"""

from __future__ import annotations

from typing import Any
import numpy as np

from .tps_math import (
    _apply_rigid_eye_and_mouth_coupling,
    _compute_neck_and_back_attenuation,
)


# Ordered slider groups for the Blender N-panel UI:
# Each entry: (shape_key_name, short_label, neg_end_label, pos_end_label)
CC_SLIDER_GROUPS: list[tuple[str, list[tuple[str, str, str, str]]]] = [
    ("Eyes & Brows", [
        ("CC_Eye_Height", "Eye Height", "Down", "Up"),
        ("CC_Eye_Spacing", "Eye Spacing", "Close", "Wide"),
        ("CC_Eye_Size", "Eye Size", "Almond", "Large"),
        ("CC_Brow_Depth", "Brow Ridge", "Smooth", "Strong"),
    ]),
    ("Nose (Pango <-> Tangos)", [
        ("CC_Nose_Bridge", "Nose Bridge", "Low/Asian", "High/Tangos"),
        ("CC_Nose_Tip", "Nose Tip", "Flat", "Tangos"),
        ("CC_Nose_Width", "Nose Width", "Narrow", "Wide"),
        ("CC_Nose_Length", "Nose Length", "Short", "Long"),
        ("CC_Nose_Tilt", "Nose Tilt", "Droopy", "Upturned"),
    ]),
    ("Mouth & Lips", [
        ("CC_Mouth_Height", "Mouth Height", "Down", "Up"),
        ("CC_Mouth_Width", "Mouth Width", "Narrow", "Wide"),
        ("CC_Lip_Fullness", "Lip Fullness", "Thin", "Full"),
    ]),
    ("Cheeks & Jaw", [
        ("CC_Cheek_Fullness", "Cheeks", "Gaunt", "Chubby"),
        ("CC_Cheekbone_High", "Cheekbones", "Soft", "High"),
        ("CC_Jaw_Width", "Jaw Width", "V-Slim", "Wide/Sq"),
    ]),
    ("Face Shape & Chin", [
        ("CC_Face_Shape", "Face Shape", "Round", "Oval/Long"),
        ("CC_Chin_Length", "Chin Length", "Short", "Long"),
        ("CC_Chin_Projection", "Chin Depth", "Recessed", "Prominent"),
    ]),
]

ALL_CC_SHAPE_KEYS: list[str] = [
    sk for _, items in CC_SLIDER_GROUPS for (sk, _, _, _) in items
]

# Quick 1-click starting presets (user can fine-tune every slider afterwards!)
CC_PRESETS: dict[str, dict[str, float]] = {
    "reset": {sk: 0.0 for sk in ALL_CC_SHAPE_KEYS},
    "filipino": {
        "CC_Eye_Size": -0.25,
        "CC_Brow_Depth": -0.20,
        "CC_Nose_Bridge": -0.55,
        "CC_Nose_Tip": -0.25,
        "CC_Nose_Width": 0.45,
        "CC_Lip_Fullness": 0.25,
        "CC_Cheekbone_High": 0.35,
        "CC_Face_Shape": -0.15,
    },
    "chubby": {
        "CC_Cheek_Fullness": 0.85,
        "CC_Jaw_Width": 0.55,
        "CC_Face_Shape": -0.55,
        "CC_Chin_Length": -0.20,
        "CC_Nose_Width": 0.25,
        "CC_Eye_Size": -0.15,
    },
    "tangos": {
        "CC_Eye_Size": -0.10,
        "CC_Brow_Depth": 0.35,
        "CC_Nose_Bridge": 0.70,
        "CC_Nose_Tip": 0.55,
        "CC_Nose_Width": -0.35,
        "CC_Cheek_Fullness": -0.40,
        "CC_Cheekbone_High": 0.55,
        "CC_Face_Shape": 0.45,
        "CC_Chin_Projection": 0.30,
    },
}


def _detect_anatomical_anchors(
    verts: np.ndarray,
    part_masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    """
    Measure exact 3D facial landmark centers dynamically from ANY NBA 2K14 hihead mesh
    (in Blender local decimeters: +X right, +Y up, +Z forward toward nose).
    Zero hardcoded vertex IDs — works on Kobe, Marc Gasol, Steve Nash, Boris Diaw, etc.
    """
    skin_mask = part_masks.get("Face_Skin", np.ones(len(verts), dtype=bool))
    skin_idxs = np.nonzero(skin_mask)[0]
    sv = verts[skin_idxs]

    cx = float(np.median(sv[:, 0]))
    y_min, y_max = float(sv[:, 1].min()), float(sv[:, 1].max())
    z_min, z_max = float(sv[:, 2].min()), float(sv[:, 2].max())

    # 1. Left & Right eye centers directly from the Eyes mesh (super accurate!)
    eyes_mask = part_masks.get("Eyes")
    if eyes_mask is not None and np.any(eyes_mask):
        e_idxs = np.nonzero(eyes_mask)[0]
        ev = verts[e_idxs]
        l_ev = ev[ev[:, 0] < cx]
        r_ev = ev[ev[:, 0] >= cx]
        eye_l = l_ev.mean(axis=0) if len(l_ev) else np.array([cx - 0.35, y_min + 0.70 * (y_max - y_min), z_max - 0.32])
        eye_r = r_ev.mean(axis=0) if len(r_ev) else np.array([cx + 0.35, y_min + 0.70 * (y_max - y_min), z_max - 0.32])
    else:
        eye_y = y_min + 0.70 * (y_max - y_min)
        eye_z = z_max - 0.32
        eye_l = np.array([cx - 0.35, eye_y, eye_z], dtype=np.float64)
        eye_r = np.array([cx + 0.35, eye_y, eye_z], dtype=np.float64)

    eye_mid = 0.5 * (eye_l + eye_r)
    iod = max(0.35, float(abs(eye_r[0] - eye_l[0])))  # typically ~0.70 Blender units (7.0 cm)

    # 2. Nose tip: front-most (+Z) Face_Skin point near midline below eyes
    mid_band = sv[(np.abs(sv[:, 0] - cx) < iod * 0.25) & (sv[:, 1] < eye_mid[1]) & (sv[:, 1] > eye_mid[1] - iod * 1.1)]
    if len(mid_band) > 0:
        nose_tip = mid_band[int(np.argmax(mid_band[:, 2]))].copy()
    else:
        nose_tip = np.array([cx, eye_mid[1] - iod * 0.58, z_max], dtype=np.float64)

    # 3. Mouth center: from Mouth_Teeth front-most band, or anatomical offset below nose
    mouth_mask = part_masks.get("Mouth_Teeth")
    if mouth_mask is not None and np.any(mouth_mask):
        mv = verts[np.nonzero(mouth_mask)[0]]
        # Front-most 30% of Mouth_Teeth sits right behind the lips
        front_cut = float(np.percentile(mv[:, 2], 70))
        m_front = mv[mv[:, 2] >= front_cut]
        mouth_y = float(m_front[:, 1].mean())
        mouth_z = float(m_front[:, 2].max()) + 0.04
        # Sanity check relative to nose_tip
        if mouth_y > nose_tip[1] - iod * 0.12 or mouth_y < nose_tip[1] - iod * 0.85:
            mouth_y = float(nose_tip[1] - iod * 0.44)
        mouth = np.array([cx, mouth_y, mouth_z], dtype=np.float64)
    else:
        mouth = np.array([cx, nose_tip[1] - iod * 0.44, nose_tip[2] - 0.22], dtype=np.float64)

    # 4. Chin center: prominent front-lower Face_Skin point below mouth
    chin_band = sv[
        (np.abs(sv[:, 0] - cx) < iod * 0.35)
        & (sv[:, 1] < mouth[1] - iod * 0.22)
        & (sv[:, 1] > mouth[1] - iod * 1.05)
        & (sv[:, 2] > eye_mid[2] - iod * 0.55)
    ]
    if len(chin_band) > 0:
        chin = chin_band[int(np.argmax(chin_band[:, 2]))].copy()
    else:
        chin = np.array([cx, mouth[1] - iod * 0.56, mouth[2] - 0.06], dtype=np.float64)

    # 5. Nose bridge (between eyes, slightly lower than eye_mid)
    nose_bridge = np.array([
        cx,
        float(0.65 * eye_mid[1] + 0.35 * nose_tip[1]),
        float(0.55 * eye_mid[2] + 0.45 * nose_tip[2]),
    ], dtype=np.float64)

    # 6. Face height reference (eye_mid to chin)
    face_h = max(0.8, float(eye_mid[1] - chin[1]))

    return {
        "cx": cx,
        "iod": iod,
        "face_h": face_h,
        "eye_l": eye_l,
        "eye_r": eye_r,
        "eye_mid": eye_mid,
        "nose_bridge": nose_bridge,
        "nose_tip": nose_tip,
        "mouth": mouth,
        "chin": chin,
        "y_min": y_min,
        "y_max": y_max,
        "z_min": z_min,
        "z_max": z_max,
    }


def _ellipsoid_weight(
    pts: np.ndarray,
    center: np.ndarray,
    radii: tuple[float, float, float],
    power: float = 1.6,
) -> np.ndarray:
    """Smooth C-infinity Gaussian-like falloff inside an ellipsoid (zero outside cutoff)."""
    rx, ry, rz = radii
    dx = (pts[:, 0] - center[0]) / max(rx, 1e-4)
    dy = (pts[:, 1] - center[1]) / max(ry, 1e-4)
    dz = (pts[:, 2] - center[2]) / max(rz, 1e-4)
    r2 = dx * dx + dy * dy + dz * dz
    w = np.exp(-power * r2)
    # Smooth compact cutoff at r2 = 2.6 so distant regions stay 100% untouched
    fade = np.clip((2.6 - r2) / 0.8, 0.0, 1.0)
    return w * fade


def compute_character_creator_shape_keys(
    verts: np.ndarray,
    part_masks: dict[str, np.ndarray],
    neck_indices: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """
    Build all 18 Character Creator Shape Keys (CC_*) for any NBA 2K14 hihead mesh.
    Every Shape Key is calibrated so:
      - slider =  0.0 -> neutral base head
      - slider = +1.0 -> strong, clean, anatomically natural positive sculpt
      - slider = -1.0 -> strong, clean, anatomically natural opposite sculpt
    """
    verts = np.asarray(verts, dtype=np.float64)
    n = verts.shape[0]
    skin_mask = part_masks.get("Face_Skin", np.ones(n, dtype=bool))
    skin_idxs = np.nonzero(skin_mask)[0]
    attenuation = _compute_neck_and_back_attenuation(verts, skin_indices=skin_idxs)

    a = _detect_anatomical_anchors(verts, part_masks)
    cx = a["cx"]
    iod = a["iod"]
    face_h = a["face_h"]
    eye_l = a["eye_l"]
    eye_r = a["eye_r"]
    eye_mid = a["eye_mid"]
    nose_bridge = a["nose_bridge"]
    nose_tip = a["nose_tip"]
    mouth = a["mouth"]
    chin = a["chin"]

    # Convenience masks: only deform Face_Skin + carry Headband/Hair on macro head morphs;
    # Eyes & Mouth_Teeth are ALWAYS rigidly coupled afterwards!
    eyes_or_mouth = part_masks.get("Eyes", np.zeros(n, dtype=bool)) | part_masks.get("Mouth_Teeth", np.zeros(n, dtype=bool))
    non_rigid_mask = (~eyes_or_mouth).astype(np.float64)
    skin_f = skin_mask.astype(np.float64)

    def _finalize(disp: np.ndarray, *, affect_hair_headband: bool = False) -> np.ndarray:
        mask_use = non_rigid_mask if affect_hair_headband else skin_f
        out = disp * (attenuation * mask_use)[:, None]
        if len(neck_indices) > 0:
            out[neck_indices] = 0.0
        _apply_rigid_eye_and_mouth_coupling(verts, out, part_masks)
        return out

    keys: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # 1. EYES & BROWS
    # ------------------------------------------------------------------
    w_eye_l = _ellipsoid_weight(verts, eye_l + np.array([0.0, 0.0, 0.06]), (iod * 0.34, iod * 0.25, iod * 0.42))
    w_eye_r = _ellipsoid_weight(verts, eye_r + np.array([0.0, 0.0, 0.06]), (iod * 0.34, iod * 0.25, iod * 0.42))
    w_eyes = np.maximum(w_eye_l, w_eye_r)

    # CC_Eye_Height: Down (-1) <-> Up (+1)
    d = np.zeros_like(verts)
    d[:, 1] = w_eyes * (iod * 0.16)
    keys["CC_Eye_Height"] = _finalize(d)

    # CC_Eye_Spacing: Close (-1) <-> Wide (+1)
    d = np.zeros_like(verts)
    d[:, 0] = (w_eye_r - w_eye_l) * (iod * 0.14)
    keys["CC_Eye_Spacing"] = _finalize(d)

    # CC_Eye_Size: Sleek/Almond (-1) <-> Large/Open (+1)
    d = np.zeros_like(verts)
    for ec, we in ((eye_l, w_eye_l), (eye_r, w_eye_r)):
        upper_w = np.clip((verts[:, 1] - ec[1]) / (iod * 0.07), 0.0, 1.0)
        lower_w = np.clip((ec[1] - verts[:, 1]) / (iod * 0.07), 0.0, 1.0)
        # +1 opens eyelids slightly; -1 narrows into sleek almond eyes
        d[:, 1] += (0.045 * upper_w - 0.025 * lower_w) * we
        # Keep eyelids gently forward (+Z) when narrowing (-1) so cornea stays cleared
        d[:, 2] += (-0.012 * (upper_w + lower_w)) * we
    keys["CC_Eye_Size"] = _finalize(d)

    # CC_Brow_Depth: Smooth/Flat (-1) <-> Strong Brow Ridge (+1)
    brow_c = np.array([cx, eye_mid[1] + iod * 0.24, eye_mid[2] + 0.08], dtype=np.float64)
    w_brow = _ellipsoid_weight(verts, brow_c, (iod * 0.78, iod * 0.22, iod * 0.38))
    d = np.zeros_like(verts)
    d[:, 2] = w_brow * 0.11
    d[:, 1] = w_brow * (-0.025)  # strong brow sits slightly lower/intense
    keys["CC_Brow_Depth"] = _finalize(d, affect_hair_headband=True)

    # ------------------------------------------------------------------
    # 2. NOSE (Asian / Pango <-> Tangos)
    # ------------------------------------------------------------------
    # CC_Nose_Bridge: Low/Flat Asian (-1) <-> High Tangos (+1)
    w_bridge = _ellipsoid_weight(verts, nose_bridge + np.array([0.0, 0.02, 0.08]), (iod * 0.22, iod * 0.32, iod * 0.38))
    d = np.zeros_like(verts)
    d[:, 2] = w_bridge * 0.14
    # Slightly narrow bridge ridge as it rises (authentic tangos contour!)
    d[:, 0] = -np.sign(verts[:, 0] - cx) * np.minimum(np.abs(verts[:, 0] - cx), 0.16) * w_bridge * 0.18
    keys["CC_Nose_Bridge"] = _finalize(d)

    # CC_Nose_Tip: Flat/Short (-1) <-> Pointed Tangos (+1)
    w_ntip = _ellipsoid_weight(verts, nose_tip, (iod * 0.24, iod * 0.24, iod * 0.36))
    d = np.zeros_like(verts)
    d[:, 2] = w_ntip * 0.16
    # Subtle refinement of tip width as it projects forward
    d[:, 0] = -np.sign(verts[:, 0] - cx) * np.minimum(np.abs(verts[:, 0] - cx), 0.18) * w_ntip * 0.15
    keys["CC_Nose_Tip"] = _finalize(d)

    # CC_Nose_Width: Narrow (-1) <-> Wide Alar/Nostrils (+1)
    alar_c = np.array([cx, nose_tip[1] - iod * 0.04, nose_tip[2] - 0.10], dtype=np.float64)
    w_nwide = _ellipsoid_weight(verts, alar_c, (iod * 0.34, iod * 0.22, iod * 0.32))
    d = np.zeros_like(verts)
    dx_n = verts[:, 0] - cx
    d[:, 0] = dx_n * w_nwide * 0.42
    keys["CC_Nose_Width"] = _finalize(d)

    # CC_Nose_Length: Short (-1) <-> Long (+1)
    w_nlen = _ellipsoid_weight(verts, nose_tip + np.array([0.0, 0.02, -0.05]), (iod * 0.28, iod * 0.32, iod * 0.40))
    d = np.zeros_like(verts)
    d[:, 1] = -w_nlen * (iod * 0.18)  # +1 elongates nose downward
    keys["CC_Nose_Length"] = _finalize(d)

    # CC_Nose_Tilt: Droopy (-1) <-> Upturned (+1)
    d = np.zeros_like(verts)
    d[:, 1] = w_ntip * (iod * 0.14)
    d[:, 2] = w_ntip * 0.03
    keys["CC_Nose_Tilt"] = _finalize(d)

    # ------------------------------------------------------------------
    # 3. MOUTH & LIPS
    # ------------------------------------------------------------------
    w_mouth = _ellipsoid_weight(verts, mouth + np.array([0.0, 0.0, 0.04]), (iod * 0.48, iod * 0.24, iod * 0.38))

    # CC_Mouth_Height: Down (-1) <-> Up (+1)
    d = np.zeros_like(verts)
    d[:, 1] = w_mouth * (iod * 0.16)
    keys["CC_Mouth_Height"] = _finalize(d)

    # CC_Mouth_Width: Narrow (-1) <-> Wide (+1)
    d = np.zeros_like(verts)
    d[:, 0] = (verts[:, 0] - cx) * w_mouth * 0.32
    keys["CC_Mouth_Width"] = _finalize(d)

    # CC_Lip_Fullness: Thin (-1) <-> Full/Plump (+1)
    w_lip_tight = _ellipsoid_weight(verts, mouth + np.array([0.0, 0.0, 0.06]), (iod * 0.38, iod * 0.16, iod * 0.28))
    d = np.zeros_like(verts)
    dy_m = verts[:, 1] - mouth[1]
    d[:, 1] = np.sign(dy_m) * np.minimum(np.abs(dy_m), 0.14) * w_lip_tight * 0.42
    d[:, 2] = w_lip_tight * 0.085
    keys["CC_Lip_Fullness"] = _finalize(d)

    # ------------------------------------------------------------------
    # 4. CHEEKS & JAW
    # ------------------------------------------------------------------
    # CC_Cheek_Fullness: Gaunt/Hollow (-1) <-> Chubby/Full (+1)
    cheek_y = float(0.45 * nose_tip[1] + 0.55 * mouth[1])
    cheek_z = float(0.55 * eye_mid[2] + 0.45 * mouth[2]) - 0.18
    c_chk_l = np.array([cx - iod * 0.72, cheek_y, cheek_z], dtype=np.float64)
    c_chk_r = np.array([cx + iod * 0.72, cheek_y, cheek_z], dtype=np.float64)
    w_chk_l = _ellipsoid_weight(verts, c_chk_l, (iod * 0.52, face_h * 0.34, iod * 0.65), power=1.35)
    w_chk_r = _ellipsoid_weight(verts, c_chk_r, (iod * 0.52, face_h * 0.34, iod * 0.65), power=1.35)
    # Also gentle sub-chin / jowl fullness for chubby look
    jowl_c = np.array([cx, chin[1] - 0.06, chin[2] - 0.24], dtype=np.float64)
    w_jowl = _ellipsoid_weight(verts, jowl_c, (iod * 0.75, face_h * 0.20, iod * 0.55), power=1.5)
    d = np.zeros_like(verts)
    d[:, 0] = (w_chk_r - w_chk_l) * 0.20
    d[:, 2] = (w_chk_l + w_chk_r) * 0.11 + w_jowl * 0.06
    d[:, 1] = -(w_chk_l + w_chk_r) * 0.03 - w_jowl * 0.07
    keys["CC_Cheek_Fullness"] = _finalize(d)

    # CC_Cheekbone_High: Soft (-1) <-> High/Prominent Zygomatic Cheekbones (+1)
    zb_y = float(0.75 * eye_mid[1] + 0.25 * nose_tip[1]) - 0.08
    zb_z = float(eye_mid[2]) - 0.12
    c_zb_l = np.array([cx - iod * 0.78, zb_y, zb_z], dtype=np.float64)
    c_zb_r = np.array([cx + iod * 0.78, zb_y, zb_z], dtype=np.float64)
    w_zb_l = _ellipsoid_weight(verts, c_zb_l, (iod * 0.42, face_h * 0.20, iod * 0.50), power=1.6)
    w_zb_r = _ellipsoid_weight(verts, c_zb_r, (iod * 0.42, face_h * 0.20, iod * 0.50), power=1.6)
    d = np.zeros_like(verts)
    d[:, 0] = (w_zb_r - w_zb_l) * 0.14
    d[:, 2] = (w_zb_l + w_zb_r) * 0.10
    d[:, 1] = (w_zb_l + w_zb_r) * 0.04
    keys["CC_Cheekbone_High"] = _finalize(d)

    # CC_Jaw_Width: V-Shape/Narrow (-1) <-> Wide/Square Jaw (+1)
    jaw_y = float(0.35 * mouth[1] + 0.65 * chin[1])
    jaw_z = float(chin[2]) - 0.42
    c_jaw_l = np.array([cx - iod * 0.74, jaw_y, jaw_z], dtype=np.float64)
    c_jaw_r = np.array([cx + iod * 0.74, jaw_y, jaw_z], dtype=np.float64)
    w_jaw_l = _ellipsoid_weight(verts, c_jaw_l, (iod * 0.52, face_h * 0.28, iod * 0.72), power=1.35)
    w_jaw_r = _ellipsoid_weight(verts, c_jaw_r, (iod * 0.52, face_h * 0.28, iod * 0.72), power=1.35)
    d = np.zeros_like(verts)
    d[:, 0] = (w_jaw_r - w_jaw_l) * 0.20
    d[:, 1] = -(w_jaw_l + w_jaw_r) * 0.04
    keys["CC_Jaw_Width"] = _finalize(d)

    # ------------------------------------------------------------------
    # 5. FACE SHAPE & CHIN
    # ------------------------------------------------------------------
    # CC_Face_Shape: Round/Short/Wide (-1) <-> Oval/Long/Slim (+1)
    head_c = np.array([cx, float(0.65 * eye_mid[1] + 0.35 * nose_tip[1]), float(0.5 * (a["z_min"] + a["z_max"]))], dtype=np.float64)
    w_head = _ellipsoid_weight(verts, head_c, (iod * 1.85, face_h * 1.15, iod * 2.2), power=0.65)
    # Taper strongly above lower neck so neck seam stays zero
    above_neck = np.clip((verts[:, 1] - (chin[1] - 0.28)) / 0.45, 0.0, 1.0)
    above_neck = above_neck * above_neck * (3.0 - 2.0 * above_neck)
    w_fs = w_head * above_neck
    d = np.zeros_like(verts)
    # +1 = Oval/Long (slimmer width X, taller vertical Y); -1 = Round (wider X, shorter Y)
    d[:, 0] = -(verts[:, 0] - cx) * w_fs * 0.13
    d[:, 1] = (verts[:, 1] - nose_tip[1]) * w_fs * 0.10
    keys["CC_Face_Shape"] = _finalize(d, affect_hair_headband=True)

    # CC_Chin_Length: Short (-1) <-> Long (+1)
    w_chin = _ellipsoid_weight(verts, chin + np.array([0.0, -0.02, -0.04]), (iod * 0.46, face_h * 0.22, iod * 0.50), power=1.5)
    d = np.zeros_like(verts)
    d[:, 1] = -w_chin * 0.18
    keys["CC_Chin_Length"] = _finalize(d)

    # CC_Chin_Projection: Recessed (-1) <-> Prominent (+1)
    d = np.zeros_like(verts)
    d[:, 2] = w_chin * 0.16
    keys["CC_Chin_Projection"] = _finalize(d)

    meta = {
        "count": len(keys),
        "iod_cm": round(iod * 10.0, 2),
        "face_height_cm": round(face_h * 10.0, 2),
    }
    return keys, meta
