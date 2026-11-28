"""Where Blender comes from, for the checks. Mirrors `src/blender.cpp`.

The C++ side decides this once for the application; the checks that start Blender
themselves must reach the same executable, or a green check on one machine says
nothing about another.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path


def locate(root: Path) -> Path | None:
    for env in ("RGB_MOCAP_BLENDER", "RGBMOCAP_BLENDER"):
        value = os.environ.get(env)
        if value:
            path = Path(value)
            if path.is_dir():
                path = path / "blender.exe"
            if path.is_file():
                return path
    for relative in ("tools/blender/blender.exe", "blender/blender.exe"):
        path = root / relative
        if path.is_file():
            return path
    found = shutil.which("blender")
    if found:
        return Path(found)
    # The usual install folders, newest first, one level below the root.
    for base in (Path("C:/Program Files/Blender Foundation"),
                 Path("C:/BlenderLauncher/Blender/stable")):
        if not base.is_dir():
            continue
        for child in sorted(base.iterdir(), reverse=True):
            executable = child / "blender.exe" if child.is_dir() else child
            if executable.is_file():
                return executable
    return None
