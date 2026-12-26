#!/usr/bin/env python3
"""
Package blender_addon/nba2k14_autosculpt/ into nba2k14_autosculpt_addon.zip
following Blender 4.2+ / 5.1+ Extension ZIP layout (blender_manifest.toml + __init__.py at ZIP root).
"""

from __future__ import annotations

import zipfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "blender_addon" / "nba2k14_autosculpt"
OUT_ZIP = REPO_ROOT / "nba2k14_autosculpt_addon.zip"


def build_zip() -> Path:
    if not (SRC_DIR / "blender_manifest.toml").is_file():
        raise FileNotFoundError(f"Missing blender_manifest.toml in {SRC_DIR}")

    count = 0
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(SRC_DIR.rglob("*")):
            if path.is_dir():
                continue
            if "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo"):
                continue
            arcname = path.relative_to(SRC_DIR).as_posix()
            zf.write(path, arcname=arcname)
            count += 1
    print(f"Built {OUT_ZIP.name} ({count} files, {OUT_ZIP.stat().st_size:,} bytes)")
    return OUT_ZIP


if __name__ == "__main__":
    build_zip()
