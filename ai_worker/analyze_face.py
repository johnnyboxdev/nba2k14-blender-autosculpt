#!/usr/bin/env python3
"""
NBA 2K14 Blender Auto-Sculpt — Local AI Face Analyzer Worker.

Runs in an isolated Python virtual environment (.venv) alongside the Blender 5.1+
addon so compiled AI packages (MediaPipe + PyTorch CUDA Depth Anything V2) never
conflict with Blender's embedded Python 3.13.

Modes:
  --mode health
      Report Python/GPU/CUDA, MediaPipe, and Depth-Anything-V2 availability.

  --mode analyze --image <path> [--use-depth] [--is-uv-sheet] --output <json>
      Extract 478 3D facial landmarks + optional RTX GPU depth relief for one image.

  --mode pair --target <path> [--base <path>] [--use-depth] --output <json>
      Analyze target front photo (and optional base face_diffuse.png) in a single
      fast worker invocation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    from PIL import Image, ImageOps
except ImportError:
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]


MODEL_DIR = Path(__file__).resolve().parent / "models"
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
FACE_LANDMARKER_PATH = MODEL_DIR / "face_landmarker.task"
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"

# Rigid alignment anchor indices (MediaPipe 468/478 topology):
# Left/Right eye inner & outer corners + nose bridge/root (stable across expressions)
RIGID_ANCHOR_INDICES = [
    33, 133, 362, 263,   # Eye outer/inner corners
    168, 6, 197, 195,    # Nose bridge
    1, 2,                # Nose tip / subnasale
]


def _ensure_landmarker_model() -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if FACE_LANDMARKER_PATH.exists() and FACE_LANDMARKER_PATH.stat().st_size > 500_000:
        return FACE_LANDMARKER_PATH
    tmp_path = FACE_LANDMARKER_PATH.with_suffix(".task.part")
    urllib.request.urlretrieve(FACE_LANDMARKER_URL, str(tmp_path))
    tmp_path.replace(FACE_LANDMARKER_PATH)
    return FACE_LANDMARKER_PATH


def _load_rgb_image(path: str | Path) -> Image.Image:
    img = Image.open(path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    # Cap huge smartphone photos so inference stays sub-second while keeping crisp precision
    max_dim = 1600
    if max(img.size) > max_dim:
        scale = max_dim / float(max(img.size))
        img = img.resize(
            (max(64, int(round(img.width * scale))), max(64, int(round(img.height * scale)))),
            Image.Resampling.LANCZOS,
        )
    return img


def _pad_image_for_detection(img: Image.Image, pad_frac: float = 0.35) -> tuple[Image.Image, int, int]:
    """
    Pad image symmetrically using stretched border pixels so edge-to-edge UV sheets
    (like 512x512 NBA 2K14 cyberface textures) are detected 100% reliably by MediaPipe.
    """
    w, h = img.size
    px = int(round(w * pad_frac))
    py = int(round(h * pad_frac))
    arr = np.asarray(img, dtype=np.uint8)
    padded = np.pad(arr, ((py, py), (px, px), (0, 0)), mode="edge")
    return Image.fromarray(padded, mode="RGB"), px, py


def _create_landmarker():
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    model_path = _ensure_landmarker_model()
    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.25,
        min_face_presence_confidence=0.25,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=True,
    )
    return mp_vision.FaceLandmarker.create_from_options(options), mp


def _detect_landmarks_mediapipe(
    landmarker,
    mp_mod,
    img: Image.Image,
    *,
    is_uv_sheet: bool = False,
) -> dict[str, Any]:
    """
    Run MediaPipe Face Landmarker on img. Automatically retries with border padding
    if the face fills the entire frame (common for UV sheets and close-up portraits).
    """
    w, h = img.size
    attempts = [0.35, 0.0, 0.60] if is_uv_sheet else [0.0, 0.35, 0.60]

    result = None
    used_pad_x = 0
    used_pad_y = 0
    det_w, det_h = w, h

    for pad_frac in attempts:
        if pad_frac > 0.0:
            test_img, px, py = _pad_image_for_detection(img, pad_frac)
        else:
            test_img, px, py = img, 0, 0
        arr = np.ascontiguousarray(np.asarray(test_img, dtype=np.uint8))
        mp_image = mp_mod.Image(image_format=mp_mod.ImageFormat.SRGB, data=arr)
        res = landmarker.detect(mp_image)
        if res.face_landmarks:
            result = res
            used_pad_x, used_pad_y = px, py
            det_w, det_h = test_img.size
            break

    if result is None or not result.face_landmarks:
        raise RuntimeError(
            "No face detected in image. Please use a clear, well-lit front-facing photo."
        )

    lms = result.face_landmarks[0]
    # Map coordinates back from padded image space into exact original image normalized [0..1]
    uv_blender: list[list[float]] = []   # [u, v_blender] where v=1 top, v=0 bottom
    img_xy: list[list[float]] = []       # [x_norm, y_norm] where y=0 top, y=1 bottom
    iso_xyz: list[list[float]] = []      # Aspect-corrected 3D (x right, y up, z forward)

    for lm in lms:
        x_orig_px = lm.x * det_w - used_pad_x
        y_orig_px = lm.y * det_h - used_pad_y
        # MediaPipe z is scaled by detection image width, negative = closer to camera (forward)
        z_orig_px = -lm.z * det_w

        u = x_orig_px / float(w)
        y_norm = y_orig_px / float(h)
        v_bl = 1.0 - y_norm

        img_xy.append([float(u), float(y_norm)])
        uv_blender.append([float(u), float(v_bl)])
        # Standard right-handed face space: +X right (viewer's right), +Y up, +Z out of face (nose)
        iso_xyz.append([float(x_orig_px), float(h - y_orig_px), float(z_orig_px)])

    iso_arr = np.asarray(iso_xyz, dtype=np.float64)

    # Extract optional 4x4 facial pose matrix from MediaPipe to undo slight yaw/pitch/roll
    pose_mat = None
    if result.facial_transformation_matrixes:
        pose_mat = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)

    rectified_arr = _rectify_face_pose(iso_arr, pose_mat)

    return {
        "width": w,
        "height": h,
        "num_landmarks": len(lms),
        "img_xy": img_xy,
        "uv_blender": uv_blender,
        "iso_xyz": iso_arr.tolist(),
        "rectified_xyz": rectified_arr.tolist(),
        "pad_used": [used_pad_x, used_pad_y],
    }


def _rectify_face_pose(iso_xyz: np.ndarray, pose_mat: np.ndarray | None = None) -> np.ndarray:
    """
    Center and remove head roll/yaw/pitch so a slightly tilted front photo produces
    clean, symmetric frontal 3D coordinates scaled by inter-ocular distance = 1.0.
    """
    pts = iso_xyz.copy()
    # Left eye center (viewer's left) and right eye center (viewer's right)
    left_eye = 0.5 * (pts[33] + pts[133])
    right_eye = 0.5 * (pts[362] + pts[263])
    nose_bridge = pts[168]
    chin = pts[152]

    eye_mid = 0.5 * (left_eye + right_eye)
    pts -= eye_mid

    # Build orthonormal frontal basis from eye axis & nose-to-chin vertical axis
    x_axis = right_eye - left_eye
    iod = float(np.linalg.norm(x_axis))
    if iod < 1e-6:
        iod = 1.0
    x_axis = x_axis / iod

    y_approx = nose_bridge - chin
    y_norm = float(np.linalg.norm(y_approx))
    if y_norm < 1e-6:
        y_approx = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        y_approx = y_approx / y_norm

    # Orthogonalize Y and Z (right-handed: +X right, +Y up, +Z forward toward camera)
    z_axis = np.cross(x_axis, y_approx)
    zn = float(np.linalg.norm(z_axis))
    if zn < 1e-6:
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        z_axis = z_axis / zn
    # Ensure +Z points toward the nose tip
    if float(np.dot(pts[1], z_axis)) < 0.0:
        z_axis = -z_axis
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / max(float(np.linalg.norm(y_axis)), 1e-8)

    rot = np.stack([x_axis, y_axis, z_axis], axis=1)  # columns are basis vectors
    rect = (pts @ rot) / iod

    # Optional secondary de-yaw sanity using MediaPipe's 3x3 rotation matrix if available
    if pose_mat is not None and pose_mat.shape == (4, 4):
        # Basis construction above already removes roll/yaw/pitch cleanly on canonical 3D landmarks
        pass

    return rect


class _DepthEstimator:
    """Lazy-loaded Depth Anything V2 Small model using RTX CUDA when available."""

    def __init__(self) -> None:
        self._loaded = False
        self._available = False
        self._device = "cpu"
        self._processor = None
        self._model = None
        self._error: str | None = None

    def load(self) -> bool:
        if self._loaded:
            return self._available
        self._loaded = True
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if self._device == "cuda" else torch.float32
            self._processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID)
            self._model = AutoModelForDepthEstimation.from_pretrained(
                DEPTH_MODEL_ID,
                torch_dtype=dtype,
            ).to(self._device)
            self._model.eval()
            self._available = True
        except Exception as exc:
            self._error = str(exc)
            self._available = False
        return self._available

    def sample_landmark_depths(
        self,
        img: Image.Image,
        img_xy: list[list[float]],
    ) -> list[float] | None:
        """
        Estimate per-pixel relative depth via Depth Anything V2 and sample at every
        landmark (x_norm, y_norm), normalized to inter-ocular scale (higher = closer/forward).
        """
        if not self.load():
            return None
        import torch

        inputs = self._processor(images=img, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        if self._device == "cuda":
            inputs = {k: (v.half() if v.is_floating_point() else v) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)
            pred = outputs.predicted_depth  # (1, H', W')
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(1).float(),
                size=(img.height, img.width),
                mode="bicubic",
                align_corners=False,
            ).squeeze()
            depth_map = pred.cpu().numpy().astype(np.float64)

        h, w = depth_map.shape
        raw_vals = np.zeros(len(img_xy), dtype=np.float64)
        for i, (xn, yn) in enumerate(img_xy):
            px = int(round(max(0.0, min(1.0, xn)) * (w - 1)))
            py = int(round(max(0.0, min(1.0, yn)) * (h - 1)))
            # 3x3 median neighborhood suppresses single-pixel noise
            x0, x1 = max(0, px - 1), min(w, px + 2)
            y0, y1 = max(0, py - 1), min(h, py + 2)
            raw_vals[i] = float(np.median(depth_map[y0:y1, x0:x1]))

        # Normalize depth relative to eye-midplane and nose-tip-to-cheek span so units match IOD
        eye_z = 0.25 * (raw_vals[33] + raw_vals[133] + raw_vals[362] + raw_vals[263])
        nose_z = raw_vals[1]
        cheek_z = 0.5 * (raw_vals[234] + raw_vals[454])  # left/right cheek-ear boundary
        span = abs(nose_z - cheek_z)
        if span < 1e-6:
            return None
        # Ensure positive = forward (nose closer than ears/cheeks)
        sign = 1.0 if nose_z >= cheek_z else -1.0
        # Typical human nose-to-ear depth is ~0.95 * inter-ocular distance
        norm_z = sign * (raw_vals - eye_z) / span * 0.95
        return [round(float(v), 5) for v in norm_z]


def _check_health() -> dict[str, Any]:
    info: dict[str, Any] = {
        "ok": False,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "mediapipe": False,
        "mediapipe_version": None,
        "torch": False,
        "cuda": False,
        "gpu_name": None,
        "transformers": False,
        "depth_ready": False,
        "landmarker_cached": FACE_LANDMARKER_PATH.exists(),
        "errors": [],
    }
    try:
        import mediapipe as mp
        info["mediapipe"] = True
        info["mediapipe_version"] = getattr(mp, "__version__", "unknown")
    except Exception as exc:
        info["errors"].append(f"mediapipe: {exc}")

    try:
        import torch
        info["torch"] = True
        info["cuda"] = bool(torch.cuda.is_available())
        if info["cuda"]:
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception as exc:
        info["errors"].append(f"torch: {exc}")

    try:
        import transformers  # noqa: F401
        info["transformers"] = True
    except Exception as exc:
        info["errors"].append(f"transformers: {exc}")

    info["depth_ready"] = bool(info["torch"] and info["transformers"])
    info["ok"] = bool(info["mediapipe"])
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="NBA 2K14 Auto-Sculpt AI Worker")
    parser.add_argument("--mode", choices=["health", "analyze", "pair"], required=True)
    parser.add_argument("--image", help="Single image path (for --mode analyze)")
    parser.add_argument("--target", help="Target front photo path (for --mode pair)")
    parser.add_argument("--base", help="Optional base face_diffuse.png path (for --mode pair)")
    parser.add_argument("--is-uv-sheet", action="store_true", help="Hint that input is an unwrapped UV texture")
    parser.add_argument("--use-depth", action="store_true", help="Run Depth Anything V2 for 3D depth relief")
    parser.add_argument("--output", help="Path to write JSON output (prints to stdout if omitted)")
    args = parser.parse_args()

    try:
        if args.mode == "health":
            payload = _check_health()
        elif args.mode == "analyze":
            if not args.image:
                raise ValueError("--image is required for --mode analyze")
            landmarker, mp_mod = _create_landmarker()
            img = _load_rgb_image(args.image)
            data = _detect_landmarks_mediapipe(
                landmarker, mp_mod, img, is_uv_sheet=bool(args.is_uv_sheet)
            )
            depth_used = False
            if args.use_depth:
                de = _DepthEstimator()
                dz = de.sample_landmark_depths(img, data["img_xy"])
                if dz is not None:
                    data["depth_z"] = dz
                    depth_used = True
                    data["depth_device"] = de._device
            payload = {"ok": True, "depth_used": depth_used, "face": data}
        elif args.mode == "pair":
            if not args.target:
                raise ValueError("--target is required for --mode pair")
            landmarker, mp_mod = _create_landmarker()
            target_img = _load_rgb_image(args.target)
            target_data = _detect_landmarks_mediapipe(
                landmarker, mp_mod, target_img, is_uv_sheet=bool(args.is_uv_sheet)
            )
            base_data = None
            base_error = None
            if args.base and Path(args.base).exists():
                try:
                    base_img = _load_rgb_image(args.base)
                    base_data = _detect_landmarks_mediapipe(
                        landmarker, mp_mod, base_img, is_uv_sheet=True
                    )
                except Exception as exc:
                    base_error = str(exc)

            depth_used = False
            depth_device = None
            if args.use_depth:
                de = _DepthEstimator()
                dz_t = de.sample_landmark_depths(target_img, target_data["img_xy"])
                if dz_t is not None:
                    target_data["depth_z"] = dz_t
                    depth_used = True
                    depth_device = de._device
                    if base_data is not None and args.base and Path(args.base).exists():
                        dz_b = de.sample_landmark_depths(_load_rgb_image(args.base), base_data["img_xy"])
                        if dz_b is not None:
                            base_data["depth_z"] = dz_b

            payload = {
                "ok": True,
                "depth_used": depth_used,
                "depth_device": depth_device,
                "target": target_data,
                "base": base_data,
                "base_error": base_error,
            }
        else:
            raise ValueError(f"Unknown mode: {args.mode}")
    except Exception as exc:
        payload = {"ok": False, "error": str(exc)}

    out_text = json.dumps(payload, separators=(",", ":"))
    if args.output:
        Path(args.output).write_text(out_text, encoding="utf-8")
    else:
        print(out_text)
    return 0 if payload.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
