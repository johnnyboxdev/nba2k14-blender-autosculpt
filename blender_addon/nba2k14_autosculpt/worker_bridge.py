"""
Subprocess bridge between Blender 5.1+ (Python 3.13) and the isolated local AI worker
(.venv running MediaPipe 478 3D landmarks + RTX CUDA Depth Anything V2).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


_HEALTH_CACHE: dict[str, Any] | None = None


def find_worker_root(preferred_dir: str = "") -> Path | None:
    """
    Locate the `ai_worker` directory containing `analyze_face.py`.
    Searches:
      1) User-configured path in Add-on Preferences or Scene panel
      2) Environment variable NBA2K14_AUTOSCULPT_WORKER
      3) Relative to this addon (when installed directly from cloned repo)
      4) Common Windows & home folder clone locations
    """
    candidates: list[Path] = []
    if preferred_dir:
        p = Path(os.path.expanduser(preferred_dir.strip()))
        candidates.extend([p, p / "ai_worker"])

    env_p = os.environ.get("NBA2K14_AUTOSCULPT_WORKER", "").strip()
    if env_p:
        ep = Path(env_p)
        candidates.extend([ep, ep / "ai_worker"])

    here = Path(__file__).resolve()
    for parent in [here.parent, here.parent.parent, here.parent.parent.parent]:
        candidates.append(parent / "ai_worker")

    home = Path.home()
    common_roots = [
        Path("C:/Games/NBA2kMods/nba2k14-blender-autosculpt"),
        Path("C:/NBA2kMods/nba2k14-blender-autosculpt"),
        home / "nba2k14-blender-autosculpt",
        home / "Documents" / "nba2k14-blender-autosculpt",
        home / "Desktop" / "nba2k14-blender-autosculpt",
        home / "Downloads" / "nba2k14-blender-autosculpt",
    ]
    for r in common_roots:
        candidates.append(r / "ai_worker")

    seen: set[str] = set()
    for cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        if (cand / "analyze_face.py").is_file():
            return cand
    return None


def find_worker_python(worker_dir: Path) -> Path | None:
    """Locate the isolated virtual environment Python executable for the AI worker."""
    repo_root = worker_dir.parent
    candidates = [
        worker_dir / ".venv" / "Scripts" / "python.exe",
        repo_root / ".venv" / "Scripts" / "python.exe",
        worker_dir / ".venv" / "bin" / "python",
        repo_root / ".venv" / "bin" / "python",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def _run_worker_cmd(
    worker_dir: Path,
    args: list[str],
    timeout_sec: int = 180,
) -> dict[str, Any]:
    py_exe = find_worker_python(worker_dir)
    if py_exe is None:
        return {
            "ok": False,
            "error": (
                f"AI Worker virtual environment (.venv) not found in '{worker_dir.parent}'. "
                "Please double-click Setup_AI_Worker.bat first!"
            ),
        }

    script = worker_dir / "analyze_face.py"
    if not script.is_file():
        return {"ok": False, "error": f"analyze_face.py not found in '{worker_dir}'."}

    with tempfile.NamedTemporaryFile(
        prefix="nba2k14_ai_", suffix=".json", delete=False
    ) as tf:
        out_json = Path(tf.name)

    cmd = [str(py_exe), str(script), *args, "--output", str(out_json)]
    creationflags = 0
    if sys.platform == "win32":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(worker_dir.parent),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            creationflags=creationflags,
        )
        if out_json.exists() and out_json.stat().st_size > 0:
            data = json.loads(out_json.read_text(encoding="utf-8"))
            if not data.get("ok") and proc.stderr.strip():
                data.setdefault("stderr", proc.stderr.strip()[-500:])
            return data
        err_msg = (proc.stderr or proc.stdout or f"Worker exited with code {proc.returncode}").strip()
        return {"ok": False, "error": err_msg[-600:]}
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "error": (
                "AI Worker timed out. On the very first run with Depth Anything V2 enabled, "
                "HuggingFace downloads a ~99 MB model — please check your internet and try again."
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        try:
            out_json.unlink(missing_ok=True)
        except Exception:
            pass


def check_worker_health(preferred_dir: str = "", *, force: bool = False) -> dict[str, Any]:
    global _HEALTH_CACHE
    if _HEALTH_CACHE is not None and not force:
        return _HEALTH_CACHE
    wdir = find_worker_root(preferred_dir)
    if wdir is None:
        res = {
            "ok": False,
            "error": (
                "Could not find ai_worker folder. Set 'Repo / AI Worker Folder' in the panel "
                "to your cloned nba2k14-blender-autosculpt folder."
            ),
        }
        _HEALTH_CACHE = res
        return res
    res = _run_worker_cmd(wdir, ["--mode", "health"], timeout_sec=30)
    res["worker_dir"] = str(wdir)
    _HEALTH_CACHE = res
    return res


def run_pair_analysis(
    target_photo: str,
    base_texture: str | None,
    *,
    use_depth: bool = True,
    preferred_dir: str = "",
) -> dict[str, Any]:
    wdir = find_worker_root(preferred_dir)
    if wdir is None:
        return {
            "ok": False,
            "error": "AI Worker folder not found. Set 'Repo / AI Worker Folder' in the 2K14 Sculpt panel.",
        }
    args = ["--mode", "pair", "--target", target_photo]
    if base_texture and os.path.isfile(base_texture):
        args.extend(["--base", base_texture])
    if use_depth:
        args.append("--use-depth")
    return _run_worker_cmd(wdir, args, timeout_sec=240)


def run_single_uv_analysis(
    image_path: str,
    *,
    is_uv_sheet: bool = True,
    preferred_dir: str = "",
) -> dict[str, Any]:
    wdir = find_worker_root(preferred_dir)
    if wdir is None:
        return {
            "ok": False,
            "error": "AI Worker folder not found. Set 'Repo / AI Worker Folder' in the 2K14 Sculpt panel.",
        }
    args = ["--mode", "analyze", "--image", image_path]
    if is_uv_sheet:
        args.append("--is-uv-sheet")
    return _run_worker_cmd(wdir, args, timeout_sec=120)
