"""Headless check that the browser viewer actually renders the exported motion.

Starts the loopback server, loads `viewer.html` in a headless Chromium-family
browser with `?selftest=1` (the page reads its own framebuffer back and reports how
many pixels it lit), and asserts that something was drawn. Skips when no browser
is installed or the project has no BVH yet.

usage: runtime/python.exe native_engine/tools/check_viewer_render.py [project]
"""
from __future__ import annotations

import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "native_engine" / "gpu_run" / "mocap_server.exe"
BROWSERS = (
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
)
PORT = 8799


def browser() -> Path | None:
    for candidate in BROWSERS:
        if candidate.is_file():
            return candidate
    return None


def render(executable: Path, project: str, mode: str) -> bool:
    suffix = "&surface=1" if mode == "surface" else ""
    target = (f"http://127.0.0.1:{PORT}/viewer.html?project={project}&selftest=1{suffix}")
    result = subprocess.run([str(executable), "--headless=new", "--enable-unsafe-swiftshader",
                             "--window-size=1000,700", "--virtual-time-budget=8000",
                             "--dump-dom", target], capture_output=True, text=True)
    match = re.search(r"selftest: (\d+) lit pixels of (\d+)", result.stdout or "")
    if match is None:
        message = re.search(r'id="viewer-status"[^>]*>([^<]*)<', result.stdout or "")
        print(f"  {mode}: the page did not report a self-test: " +
              (message.group(1) if message else "no status"))
        return False
    lit, total = int(match.group(1)), int(match.group(2))
    ratio = lit / max(1, total)
    ok = lit > 1000
    print(f"  {project} [{mode}]: {lit} of {total} pixels drawn ({ratio:.2%})"
          f" -> {'OK' if ok else 'FAIL'}")
    return ok


def main() -> int:
    project = sys.argv[1] if len(sys.argv) > 1 else "_e2e_test"
    motion = ROOT / "projects" / project / "motion.bvh"
    if not motion.is_file():
        print(f"  projects/{project}/motion.bvh is missing; run the pipeline first")
        return 0
    mesh = ROOT / "projects" / project / "motion_mesh.json"
    if not mesh.is_file():
        prediction = ROOT / "projects" / project / "flow_prediction.npz"
        exporter = ROOT / "native_engine" / "build_gpu" / "Release" / "export_mesh.exe"
        model = ROOT / "models" / "body_models" / "smplh" / "neutral" / "model.npz"
        if prediction.is_file() and exporter.is_file():
            subprocess.run([str(exporter), "--model", str(model),
                            "--prediction", str(prediction),
                            "--out", str(ROOT / "projects" / project)],
                           capture_output=True, check=False)
    executable = browser()
    if executable is None:
        print("  no Chromium-family browser installed; skipped")
        return 0
    if not SERVER.is_file():
        print("  mocap_server.exe is not deployed; run tools/build_native.py")
        return 0

    server = subprocess.Popen([str(SERVER), "--port", str(PORT), "--root", str(ROOT)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(40):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=1)
                break
            except OSError:
                time.sleep(0.25)
        ok = render(executable, project, "skeleton")
        if mesh.is_file():
            ok = render(executable, project, "surface") and ok
        else:
            print("  no motion_mesh.json; the surface pass is skipped")
        print("OK" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    sys.exit(main())
