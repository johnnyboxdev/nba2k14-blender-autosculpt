"""
Pure-NumPy 3D & 2D Thin-Plate Spline (TPS) deformation engine for NBA 2K14 Cyberfaces.

Runs directly inside Blender's bundled NumPy (zero SciPy or compiled wheel dependencies)
so it stays 100% compatible with Blender 4.2, 5.0, 5.1 (Python 3.13), and beyond.
"""

from __future__ import annotations

from typing import Any
import numpy as np


# Curated, anatomically balanced MediaPipe 478 landmark subsets by facial region.
# Using ~86 representative points (instead of all 478) gives smooth, artifact-free TPS
# solves in <4 ms with zero overfitting to noisy photo pixels.
REGION_LANDMARKS: dict[str, list[int]] = {
    "AI_Eyes_Brow": [
        # Left eye (viewer's left)
        33, 133, 159, 145, 160, 144, 158, 153,
        # Right eye (viewer's right)
        362, 263, 386, 374, 385, 380, 387, 373,
        # Left & right eyebrows
        70, 63, 105, 66, 107,
        336, 296, 334, 293, 300,
    ],
    "AI_Nose": [
        168, 6, 197, 195, 5, 4, 1, 2,           # Bridge, tip, subnasale
        98, 97, 129, 49, 102,                    # Left alar / wing
        327, 326, 358, 279, 331,                 # Right alar / wing
    ],
    "AI_Lips_Mouth": [
        61, 291,                                 # Mouth corners
        0, 37, 39, 40, 267, 269, 270,            # Upper lip outer
        17, 84, 181, 91, 314, 405, 321,          # Lower lip outer
        13, 14,                                  # Inner lip center
    ],
    "AI_Cheeks_Jaw": [
        234, 93, 132, 58, 172, 136, 150,         # Left jaw/cheek silhouette
        454, 323, 361, 288, 397, 365, 379,       # Right jaw/cheek silhouette
        116, 123, 147, 187, 207, 50, 205,        # Left cheekbone & mid-cheek volume
        345, 352, 376, 411, 427, 280, 425,       # Right cheekbone & mid-cheek volume
    ],
    "AI_Chin": [
        152, 148, 176, 149, 377, 400, 378, 175, 199, 200,
    ],
    "AI_Skull_Forehead": [
        10, 109, 67, 103, 54, 21, 162, 127,      # Forehead & left temple
        338, 297, 332, 284, 251, 389, 356,       # Forehead & right temple
    ],
}

# Deduplicated ordered list of all control landmark indices
ALL_CONTROL_INDICES: list[int] = []
for _reg_idxs in REGION_LANDMARKS.values():
    for _idx in _reg_idxs:
        if _idx not in ALL_CONTROL_INDICES:
            ALL_CONTROL_INDICES.append(_idx)

# Rigid eye + nose-bridge anchors for Kabsch / Umeyama similarity alignment
RIGID_ALIGN_INDICES: list[int] = [33, 133, 362, 263, 168, 6, 197, 195]

# Left/right eye socket rings and inner mouth ring for rigid Eye / Mouth_Teeth coupling
LEFT_EYE_INDICES: list[int] = [33, 133, 159, 145, 160, 144, 158, 153]
RIGHT_EYE_INDICES: list[int] = [362, 263, 386, 374, 385, 380, 387, 373]
MOUTH_RING_INDICES: list[int] = [61, 291, 0, 17, 13, 14]

# Fallback canonical NBA 2K14 UV coordinates (u, v_blender) measured from retail png0195.iff
# Used only if base face_diffuse.png is missing or MediaPipe cannot detect the base texture.
CANONICAL_2K14_UV_FALLBACK: dict[int, tuple[float, float]] = {
    33: (0.358, 0.640), 133: (0.440, 0.638), 159: (0.400, 0.654), 145: (0.400, 0.625),
    362: (0.560, 0.638), 263: (0.642, 0.640), 386: (0.600, 0.654), 374: (0.600, 0.625),
    70: (0.340, 0.680), 105: (0.398, 0.692), 107: (0.456, 0.680),
    336: (0.544, 0.680), 334: (0.602, 0.692), 300: (0.660, 0.680),
    168: (0.500, 0.650), 6: (0.500, 0.618), 197: (0.500, 0.585), 1: (0.500, 0.528),
    2: (0.500, 0.498), 129: (0.452, 0.514), 358: (0.548, 0.514),
    61: (0.432, 0.428), 291: (0.568, 0.428), 0: (0.500, 0.448), 17: (0.500, 0.406),
    13: (0.500, 0.430), 14: (0.500, 0.424),
    234: (0.295, 0.575), 454: (0.705, 0.575),
    172: (0.345, 0.415), 397: (0.655, 0.415),
    150: (0.415, 0.340), 379: (0.585, 0.340),
    152: (0.500, 0.312), 10: (0.500, 0.785),
    116: (0.335, 0.580), 345: (0.665, 0.580),
    50: (0.382, 0.540), 280: (0.618, 0.540),
}


def umeyama_similarity_3d(
    src: np.ndarray,
    dst: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray]:
    """
    Compute optimal 3D similarity transform (R, s, t) minimizing ||s * (src @ R.T) + t - dst||^2
    using Umeyama's SVD closed-form solution.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    cs = src - mu_s
    cd = dst - mu_d
    var_s = float(np.sum(cs * cs) / len(src))
    if var_s < 1e-12:
        return np.eye(3), 1.0, mu_d - mu_s
    cov = (cd.T @ cs) / len(src)
    u, d_vals, vt = np.linalg.svd(cov)
    s_mat = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s_mat[2, 2] = -1.0
    rot = u @ s_mat @ vt
    scale = float(np.trace(np.diag(d_vals) @ s_mat) / var_s)
    trans = mu_d - scale * (rot @ mu_s)
    return rot, scale, trans


def solve_tps_3d(
    ctrl_pts: np.ndarray,
    ctrl_deltas: np.ndarray,
    eval_pts: np.ndarray,
    reg: float = 2.5e-3,
) -> np.ndarray:
    """
    3D Biharmonic Thin-Plate Spline (kernel phi(r) = r) with affine polynomial term [1, x, y, z].
    Returns smoothly interpolated (M, 3) displacements at eval_pts.
    """
    ctrl = np.asarray(ctrl_pts, dtype=np.float64)
    deltas = np.asarray(ctrl_deltas, dtype=np.float64)
    ev = np.asarray(eval_pts, dtype=np.float64)
    n = ctrl.shape[0]
    if n < 4 or ev.shape[0] == 0:
        return np.zeros((ev.shape[0], 3), dtype=np.float64)

    # Pairwise Euclidean distances (N, N)
    diff = ctrl[:, None, :] - ctrl[None, :, :]
    k_mat = np.sqrt(np.sum(diff * diff, axis=2))
    k_mat[np.diag_indices(n)] += float(reg) * max(1.0, float(np.mean(k_mat)))

    p_mat = np.hstack([np.ones((n, 1), dtype=np.float64), ctrl])  # (N, 4)
    a_mat = np.zeros((n + 4, n + 4), dtype=np.float64)
    a_mat[:n, :n] = k_mat
    a_mat[:n, n:] = p_mat
    a_mat[n:, :n] = p_mat.T
    # Tiny diagonal stabilizer on affine block prevents singular matrix on coplanar inputs
    a_mat[n:, n:] = np.eye(4, dtype=np.float64) * 1e-8

    rhs = np.zeros((n + 4, 3), dtype=np.float64)
    rhs[:n, :] = deltas

    try:
        weights = np.linalg.solve(a_mat, rhs)
    except np.linalg.LinAlgError:
        weights, *_ = np.linalg.lstsq(a_mat, rhs, rcond=None)

    w_rbf = weights[:n, :]   # (N, 3)
    w_aff = weights[n:, :]   # (4, 3)

    # Evaluate in chunks to keep memory tiny even on dense meshes
    out = np.zeros((ev.shape[0], 3), dtype=np.float64)
    chunk = 1024
    for s in range(0, ev.shape[0], chunk):
        e = min(ev.shape[0], s + chunk)
        ec = ev[s:e]
        d_ev = ec[:, None, :] - ctrl[None, :, :]
        r_ev = np.sqrt(np.sum(d_ev * d_ev, axis=2))
        p_ev = np.hstack([np.ones((e - s, 1), dtype=np.float64), ec])
        out[s:e] = r_ev @ w_rbf + p_ev @ w_aff
    return out


def solve_tps_2d(
    ctrl_uv: np.ndarray,
    uv_deltas: np.ndarray,
    eval_uv: np.ndarray,
    reg: float = 1.5e-3,
) -> np.ndarray:
    """
    2D Thin-Plate Spline (kernel phi(r) = r^2 * log(r)) with affine term [1, u, v].
    Used for smooth, fold-free Face_Skin UV auto-alignment.
    """
    ctrl = np.asarray(ctrl_uv, dtype=np.float64)
    deltas = np.asarray(uv_deltas, dtype=np.float64)
    ev = np.asarray(eval_uv, dtype=np.float64)
    n = ctrl.shape[0]
    if n < 3 or ev.shape[0] == 0:
        return np.zeros((ev.shape[0], 2), dtype=np.float64)

    diff = ctrl[:, None, :] - ctrl[None, :, :]
    r2 = np.sum(diff * diff, axis=2)
    k_mat = 0.5 * r2 * np.log(r2 + 1e-12)
    k_mat[np.diag_indices(n)] += float(reg)

    p_mat = np.hstack([np.ones((n, 1), dtype=np.float64), ctrl])  # (N, 3)
    a_mat = np.zeros((n + 3, n + 3), dtype=np.float64)
    a_mat[:n, :n] = k_mat
    a_mat[:n, n:] = p_mat
    a_mat[n:, :n] = p_mat.T
    a_mat[n:, n:] = np.eye(3, dtype=np.float64) * 1e-8

    rhs = np.zeros((n + 3, 2), dtype=np.float64)
    rhs[:n, :] = deltas

    try:
        weights = np.linalg.solve(a_mat, rhs)
    except np.linalg.LinAlgError:
        weights, *_ = np.linalg.lstsq(a_mat, rhs, rcond=None)

    w_rbf = weights[:n, :]
    w_aff = weights[n:, :]

    out = np.zeros((ev.shape[0], 2), dtype=np.float64)
    chunk = 1024
    for s in range(0, ev.shape[0], chunk):
        e = min(ev.shape[0], s + chunk)
        ec = ev[s:e]
        d_ev = ec[:, None, :] - ctrl[None, :, :]
        r2_ev = np.sum(d_ev * d_ev, axis=2)
        k_ev = 0.5 * r2_ev * np.log(r2_ev + 1e-12)
        p_ev = np.hstack([np.ones((e - s, 1), dtype=np.float64), ec])
        out[s:e] = k_ev @ w_rbf + p_ev @ w_aff
    return out


def _build_static_anchor_pins(
    verts: np.ndarray,
    skin_indices: np.ndarray,
    neck_indices: np.ndarray,
) -> np.ndarray:
    """
    Select evenly-spaced zero-displacement anchor pins along the neck rim and back of
    the skull so the neck seam stays 100% locked and the back of the head stays smooth.
    """
    pins: list[np.ndarray] = []
    if len(neck_indices) > 0:
        step = max(1, len(neck_indices) // 18)
        pins.append(verts[neck_indices[::step]])

    if len(skin_indices) > 0:
        sv = verts[skin_indices]
        z_min, z_max = float(sv[:, 2].min()), float(sv[:, 2].max())
        back_thresh = z_min + (z_max - z_min) * 0.34
        back_vs = sv[sv[:, 2] <= back_thresh]
        if len(back_vs) > 0:
            step = max(1, len(back_vs) // 20)
            pins.append(back_vs[::step])

    if not pins:
        return np.zeros((0, 3), dtype=np.float64)
    return np.vstack(pins)


def _compute_neck_and_back_attenuation(
    verts: np.ndarray,
    skin_indices: np.ndarray,
) -> np.ndarray:
    """
    Per-vertex weight in [0, 1]:
      - 0.0 right at the bottom neck seam (locks neck-to-body connection seamlessly!)
      - smoothly ramps to 1.0 above the lower neck
      - smoothly tapers behind the ears so the back of the skull never ripples.
    """
    n = verts.shape[0]
    w = np.ones(n, dtype=np.float64)
    if len(skin_indices) == 0:
        return w

    sv = verts[skin_indices]
    y_min, y_max = float(sv[:, 1].min()), float(sv[:, 1].max())
    z_min, z_max = float(sv[:, 2].min()), float(sv[:, 2].max())
    y_span = max(1e-4, y_max - y_min)
    z_span = max(1e-4, z_max - z_min)

    # Neck lock: 0% at bottom 6%, smooth ramp 6%..24%
    y_norm = (verts[:, 1] - y_min) / y_span
    w_neck = np.clip((y_norm - 0.06) / 0.18, 0.0, 1.0)
    w_neck = w_neck * w_neck * (3.0 - 2.0 * w_neck)  # smoothstep

    # Back-of-head taper: smooth ramp from 15%..45% of Z depth
    z_norm = (verts[:, 2] - z_min) / z_span
    w_back = np.clip((z_norm - 0.12) / 0.34, 0.0, 1.0)
    w_back = w_back * w_back * (3.0 - 2.0 * w_back)

    return w * w_neck * w_back


def compute_autosculpt_shape_keys(
    verts: np.ndarray,
    part_masks: dict[str, np.ndarray],
    neck_indices: np.ndarray,
    base_lm_3d: dict[int, np.ndarray],
    target_rect_xyz: np.ndarray,
    *,
    target_depth_z: np.ndarray | None = None,
    base_depth_z: np.ndarray | None = None,
    depth_weight: float = 0.35,
    max_delta_units: float = 0.28,
    symmetry_blend: float = 0.35,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """
    Compute non-destructive Blender Shape Key displacements (AI_Full + 6 anatomical
    regional Shape Keys) for ANY NBA 2K14 hihead mesh.

    Parameters
    ----------
    verts : (N, 3) Blender local mesh vertex positions (decimeters: head height ~3.3 units)
    part_masks : dict mapping 'Face_Skin', 'Eyes', 'Mouth_Teeth', 'Headband', 'Hair_3D' -> bool mask (N,)
    neck_indices : 1D int array of bottom neck-rim vertices to keep strictly locked
    base_lm_3d : dict[mp_idx -> (3,) xyz] exact 3D positions of MediaPipe landmarks on base mesh
    target_rect_xyz : (468+, 3) pose-rectified target landmarks from analyze_face.py
    target_depth_z : optional (468+,) Depth Anything V2 relative Z at target landmarks
    base_depth_z : optional (468+,) Depth Anything V2 relative Z at base texture landmarks
    depth_weight : blend weight for RTX Depth Anything V2 Z relief (0..1)
    max_delta_units : safety clamp per landmark in Blender units (0.28 = 2.8 cm in 2K14)
    symmetry_blend : gentle left-right symmetrization (0..1) to cancel single-photo lighting/pose bias
    """
    verts = np.asarray(verts, dtype=np.float64)
    n_verts = verts.shape[0]
    skin_mask = part_masks.get("Face_Skin", np.ones(n_verts, dtype=bool))
    skin_indices = np.nonzero(skin_mask)[0]

    # 1. Align target 3D landmarks onto base 2K14 mesh using rigid eye + nose-bridge anchors
    align_ids = [i for i in RIGID_ALIGN_INDICES if i in base_lm_3d and i < len(target_rect_xyz)]
    if len(align_ids) < 4:
        raise ValueError(f"Not enough matched rigid facial anchors ({len(align_ids)} found, need >=4).")

    target_pts = np.asarray(target_rect_xyz, dtype=np.float64).copy()

    # Optional RTX Depth Anything V2 Z-relief fusion (blends true monocular depth with MediaPipe Z)
    depth_applied = False
    if target_depth_z is not None and depth_weight > 0.01:
        tz = np.asarray(target_depth_z, dtype=np.float64)
        if len(tz) >= len(target_pts):
            # Subtract base depth if available, else compare against target MediaPipe canonical Z
            if base_depth_z is not None and len(base_depth_z) >= len(target_pts):
                bz = np.asarray(base_depth_z, dtype=np.float64)
                dz_extra = np.clip((tz[:len(target_pts)] - bz[:len(target_pts)]), -0.35, 0.35)
                target_pts[:, 2] += dz_extra * float(depth_weight) * 0.55
            else:
                mp_z = target_pts[:, 2]
                # Align depth scale/mean to mp_z across control landmarks
                valid_c = [i for i in ALL_CONTROL_INDICES if i < len(target_pts)]
                tz_c = tz[valid_c]
                mp_c = mp_z[valid_c]
                tz_std = max(float(np.std(tz_c)), 1e-5)
                mp_std = max(float(np.std(mp_c)), 1e-5)
                tz_norm = (tz[:len(target_pts)] - float(np.mean(tz_c))) * (mp_std / tz_std) + float(np.mean(mp_c))
                target_pts[:, 2] = (1.0 - float(depth_weight)) * mp_z + float(depth_weight) * tz_norm
            depth_applied = True

    src_align = np.array([target_pts[i] for i in align_ids], dtype=np.float64)
    dst_align = np.array([base_lm_3d[i] for i in align_ids], dtype=np.float64)
    rot, scale, trans = umeyama_similarity_3d(src_align, dst_align)
    target_aligned = scale * (target_pts @ rot.T) + trans

    # 2. Build raw control deltas for every curated landmark present on the base mesh
    ctrl_ids = [i for i in ALL_CONTROL_INDICES if i in base_lm_3d and i < len(target_aligned)]
    if len(ctrl_ids) < 12:
        raise ValueError(f"Too few matched control landmarks ({len(ctrl_ids)}) on base head.")

    raw_delta_by_id: dict[int, np.ndarray] = {}
    for idx in ctrl_ids:
        d = target_aligned[idx] - base_lm_3d[idx]
        # Soft clamp to prevent wild spikes from occluded landmarks
        mag = float(np.linalg.norm(d))
        if mag > max_delta_units:
            d = d * (max_delta_units / mag)
        raw_delta_by_id[idx] = d

    # Protect natural NBA 2K14 eyelid aperture: keep eye position/spacing/tilt 100%,
    # but dampen vertical eyelid stretching relative to each eye's center so players
    # never get a wide-eyed / surprised stare in-game!
    for eye_ring in (LEFT_EYE_INDICES, RIGHT_EYE_INDICES):
        present_eye = [i for i in eye_ring if i in raw_delta_by_id]
        if len(present_eye) >= 4:
            mean_d = np.mean([raw_delta_by_id[i] for i in present_eye], axis=0)
            for i in present_eye:
                rel = raw_delta_by_id[i] - mean_d
                # Keep horizontal width/tilt mostly intact, heavily dampen vertical widening & Z bulge
                rel[1] *= 0.22
                rel[2] *= 0.35
                raw_delta_by_id[i] = mean_d + rel

    # 3. Static zero-displacement anchor pins (neck rim + back of skull)
    static_pins = _build_static_anchor_pins(verts, skin_indices, neck_indices)
    static_zeros = np.zeros((len(static_pins), 3), dtype=np.float64)
    attenuation = _compute_neck_and_back_attenuation(verts, skin_indices)

    def _solve_for_active_ids(active_ids: list[int], reg_val: float = 3.0e-3) -> np.ndarray:
        """
        Solve TPS where `active_ids` carry their target deltas while all other curated
        landmarks act as soft zero anchors (isolating regional Shape Keys cleanly!).
        """
        active_set = set(active_ids)
        c_pts = []
        c_del = []
        for cid in ctrl_ids:
            c_pts.append(base_lm_3d[cid])
            if cid in active_set:
                c_del.append(raw_delta_by_id[cid])
            else:
                c_del.append(np.zeros(3, dtype=np.float64))
        if len(static_pins) > 0:
            ctrl_all = np.vstack([np.asarray(c_pts, dtype=np.float64), static_pins])
            del_all = np.vstack([np.asarray(c_del, dtype=np.float64), static_zeros])
        else:
            ctrl_all = np.asarray(c_pts, dtype=np.float64)
            del_all = np.asarray(c_del, dtype=np.float64)

        disp = solve_tps_3d(ctrl_all, del_all, verts, reg=reg_val)
        disp *= attenuation[:, None]

        # Enforce hard zero on the very bottom neck seam vertices
        if len(neck_indices) > 0:
            disp[neck_indices] = 0.0

        # Optional gentle symmetry stabilization on Face_Skin X/Y/Z
        if symmetry_blend > 1e-3:
            # Symmetrize displacement only subtly via mirror-X nearest check on skin
            disp = _gentle_symmetrize_disp(verts, disp, skin_indices, strength=symmetry_blend)

        # Rigidly couple Eyes (Left & Right separately) and Mouth_Teeth so eyeballs never squish!
        _apply_rigid_eye_and_mouth_coupling(
            verts, disp, part_masks, base_lm_3d, ctrl_all, del_all, reg_val
        )
        return disp

    shape_keys: dict[str, np.ndarray] = {}
    shape_keys["AI_Full"] = _solve_for_active_ids(ctrl_ids, reg_val=2.8e-3)

    for reg_name, reg_ids in REGION_LANDMARKS.items():
        present = [i for i in reg_ids if i in raw_delta_by_id]
        if present:
            shape_keys[reg_name] = _solve_for_active_ids(present, reg_val=3.8e-3)

    # Compute summary stats in centimeters (1 Blender unit = 10 cm in 2K14)
    full_mags = np.linalg.norm(shape_keys["AI_Full"][skin_indices], axis=1) if len(skin_indices) else np.zeros(1)
    stats = {
        "matched_landmarks": len(ctrl_ids),
        "depth_applied": depth_applied,
        "max_sculpt_cm": round(float(full_mags.max()) * 10.0, 2),
        "avg_sculpt_cm": round(float(full_mags.mean()) * 10.0, 2),
        "shape_keys": list(shape_keys.keys()),
    }
    return shape_keys, stats


def _gentle_symmetrize_disp(
    verts: np.ndarray,
    disp: np.ndarray,
    skin_indices: np.ndarray,
    strength: float = 0.30,
) -> np.ndarray:
    """
    Blend each Face_Skin displacement slightly with its X-mirrored twin to cancel out
    slight single-photo lighting/perspective asymmetry while preserving natural character.
    """
    if len(skin_indices) == 0 or strength <= 0.0:
        return disp
    out = disp.copy()
    sv = verts[skin_indices]
    sd = disp[skin_indices]
    # Center X around median skin X (~0.0)
    cx = float(np.median(sv[:, 0]))
    mirrored = sv.copy()
    mirrored[:, 0] = 2.0 * cx - mirrored[:, 0]

    # Fast batched squared distance on ~1400 skin verts (~4 ms in NumPy!)
    d2 = np.sum((mirrored[:, None, :] - sv[None, :, :]) ** 2, axis=2)
    nn = np.argmin(d2, axis=1)
    min_d = np.sqrt(d2[np.arange(len(sv)), nn])
    valid = min_d < 0.14  # only symmetrize matched twin pairs

    twin_d = sd[nn].copy()
    twin_d[:, 0] = -twin_d[:, 0]  # flip X displacement for mirror twin
    sym = 0.5 * (sd + twin_d)
    blended = (1.0 - strength) * sd + strength * sym
    sd_new = np.where(valid[:, None], blended, sd)
    out[skin_indices] = sd_new
    return out


def _apply_rigid_eye_and_mouth_coupling(
    verts: np.ndarray,
    disp: np.ndarray,
    part_masks: dict[str, np.ndarray],
    base_lm_3d: dict[int, np.ndarray],
    ctrl_all: np.ndarray,
    del_all: np.ndarray,
    reg_val: float,
) -> None:
    """Translate Left Eyeball, Right Eyeball, and Mouth_Teeth rigidly with their socket centers."""
    eyes_mask = part_masks.get("Eyes")
    if eyes_mask is not None and np.any(eyes_mask):
        eye_idxs = np.nonzero(eyes_mask)[0]
        cx = float(np.median(verts[eye_idxs, 0]))
        left_eye_vs = eye_idxs[verts[eye_idxs, 0] < cx]
        right_eye_vs = eye_idxs[verts[eye_idxs, 0] >= cx]

        l_pts = [base_lm_3d[i] for i in LEFT_EYE_INDICES if i in base_lm_3d]
        r_pts = [base_lm_3d[i] for i in RIGHT_EYE_INDICES if i in base_lm_3d]
        if l_pts and len(left_eye_vs) > 0:
            l_shift = solve_tps_3d(ctrl_all, del_all, np.asarray(l_pts), reg=reg_val).mean(axis=0)
            # Never let eyeballs push forward ahead of the eyelid rim (causes bug-eyed stare)
            l_shift[2] = min(l_shift[2], 0.0) - 0.012
            disp[left_eye_vs] = l_shift
        if r_pts and len(right_eye_vs) > 0:
            r_shift = solve_tps_3d(ctrl_all, del_all, np.asarray(r_pts), reg=reg_val).mean(axis=0)
            r_shift[2] = min(r_shift[2], 0.0) - 0.012
            disp[right_eye_vs] = r_shift

    mouth_mask = part_masks.get("Mouth_Teeth")
    if mouth_mask is not None and np.any(mouth_mask):
        mouth_idxs = np.nonzero(mouth_mask)[0]
        m_pts = [base_lm_3d[i] for i in MOUTH_RING_INDICES if i in base_lm_3d]
        if m_pts:
            m_shift = solve_tps_3d(ctrl_all, del_all, np.asarray(m_pts), reg=reg_val).mean(axis=0)
            disp[mouth_idxs] = m_shift


def compute_eyelid_relax_deltas(
    verts: np.ndarray,
    part_masks: dict[str, np.ndarray],
) -> np.ndarray:
    """
    Compute the `Eyelid_Relax` Shape Key that gently relaxes/narrows upper & lower eyelids
    around each eyeball (eliminating wide-eyed stares and dialing in sleek almond eyes).
    """
    verts = np.asarray(verts, dtype=np.float64)
    disp = np.zeros_like(verts)
    eyes_mask = part_masks.get("Eyes")
    skin_mask = part_masks.get("Face_Skin")
    if eyes_mask is None or skin_mask is None or not np.any(eyes_mask) or not np.any(skin_mask):
        return disp

    eye_idxs = np.nonzero(eyes_mask)[0]
    skin_idxs = np.nonzero(skin_mask)[0]
    sv = verts[skin_idxs]
    cx = float(np.median(verts[eye_idxs, 0]))

    for side_idxs in (eye_idxs[verts[eye_idxs, 0] < cx], eye_idxs[verts[eye_idxs, 0] >= cx]):
        if len(side_idxs) == 0:
            continue
        ev = verts[side_idxs]
        ec = ev.mean(axis=0)
        # Slightly recess eyeball deeper (-Z) as Eyelid_Relax increases
        disp[side_idxs, 2] = -0.022

        dx = (sv[:, 0] - ec[0]) / 0.23
        dy = (sv[:, 1] - ec[1]) / 0.13
        dz = (sv[:, 2] - (ec[2] + 0.03)) / 0.22
        r2 = dx * dx + dy * dy + dz * dz
        w = np.exp(-1.6 * r2) * (r2 < 2.2)
        if not np.any(w > 1e-4):
            continue

        # Upper eyelid pulls smoothly down; lower eyelid nudges smoothly up
        upper_w = np.clip((sv[:, 1] - ec[1]) / 0.045, 0.0, 1.0)
        lower_w = np.clip((ec[1] - sv[:, 1]) / 0.045, 0.0, 1.0)
        dy_move = (-0.055 * upper_w + 0.030 * lower_w) * w
        dz_move = (0.014 * (upper_w + lower_w)) * w

        disp[skin_idxs, 1] += dy_move
        disp[skin_idxs, 2] += dz_move

    return disp


def compute_hair_tuck_deltas(
    verts: np.ndarray,
    skin_mask: np.ndarray,
    hair_mask: np.ndarray,
    inward_margin: float = 0.16,
) -> np.ndarray:
    """
    Compute Shape Key displacements for `Tuck_3D_Hair` that pull all 3D hair card vertices
    smoothly inside the Face_Skin skull volume (without deleting a single vertex!).
    """
    verts = np.asarray(verts, dtype=np.float64)
    disp = np.zeros_like(verts)
    hair_idxs = np.nonzero(hair_mask)[0]
    skin_idxs = np.nonzero(skin_mask)[0]
    if len(hair_idxs) == 0 or len(skin_idxs) == 0:
        return disp

    # Skull center is inside the upper head (slightly above median Face_Skin Y, near Z=0.2)
    sv = verts[skin_idxs]
    skull_center = np.array([
        float(np.median(sv[:, 0])),
        float(np.percentile(sv[:, 1], 72)),
        float(np.percentile(sv[:, 2], 42)),
    ], dtype=np.float64)

    hv = verts[hair_idxs]
    # For each hair vertex, find nearest Face_Skin point and pull slightly inside skull_center
    d2 = np.sum((hv[:, None, :] - sv[None, :, :]) ** 2, axis=2)
    nearest_skin = sv[np.argmin(d2, axis=1)]

    to_center = skull_center[None, :] - nearest_skin
    norms = np.linalg.norm(to_center, axis=1, keepdims=True)
    dirs = to_center / np.maximum(norms, 1e-6)
    target_inside = nearest_skin + dirs * float(inward_margin)
    disp[hair_idxs] = target_inside - hv
    return disp


def compute_uv_auto_align(
    face_skin_uvs: np.ndarray,
    base_uv_lms: dict[int, tuple[float, float]],
    target_uv_lms: dict[int, tuple[float, float]],
    *,
    strength: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Smoothly align Face_Skin UVs so eyes, brows, nose, lips, and jaw snap directly onto
    the uploaded custom face texture while keeping the [0..1] border strictly pinned.
    """
    uvs = np.asarray(face_skin_uvs, dtype=np.float64)
    matched = [i for i in ALL_CONTROL_INDICES if i in base_uv_lms and i in target_uv_lms]
    if len(matched) < 10:
        raise ValueError(f"Not enough matched UV landmarks ({len(matched)} found, need >=10).")

    ctrl_uv = []
    uv_deltas = []
    for idx in matched:
        bu, bv = base_uv_lms[idx]
        tu, tv = target_uv_lms[idx]
        du = float(np.clip(tu - bu, -0.25, 0.25)) * float(strength)
        dv = float(np.clip(tv - bv, -0.25, 0.25)) * float(strength)
        ctrl_uv.append([bu, bv])
        uv_deltas.append([du, dv])

    # Pin the entire [0, 1] x [0, 1] perimeter so back-of-head and neck seams stay locked!
    border_pts = []
    for t in np.linspace(0.0, 1.0, 9):
        border_pts.append([float(t), 0.0])
        border_pts.append([float(t), 1.0])
    for t in np.linspace(0.125, 0.875, 7):
        border_pts.append([0.0, float(t)])
        border_pts.append([1.0, float(t)])

    ctrl_all = np.vstack([np.asarray(ctrl_uv, dtype=np.float64), np.asarray(border_pts, dtype=np.float64)])
    del_all = np.vstack([np.asarray(uv_deltas, dtype=np.float64), np.zeros((len(border_pts), 2), dtype=np.float64)])

    shift = solve_tps_2d(ctrl_all, del_all, uvs, reg=2.0e-3)
    new_uvs = np.clip(uvs + shift, 0.001, 0.999)
    mags = np.linalg.norm(new_uvs - uvs, axis=1)
    return new_uvs, {
        "matched_uv_landmarks": len(matched),
        "max_uv_shift": round(float(mags.max()), 4),
        "avg_uv_shift": round(float(mags.mean()), 4),
    }
