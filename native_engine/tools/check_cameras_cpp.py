"""Check the camera overlay: the sampled cameras the motion was estimated against.

`flow_camera.npz` holds one world-to-camera matrix per sampled view, in the same
Y-up scene as the joints. The project serves them, and the viewport draws wire
frustums when the Cameras toggle is on. Display only: nothing is refitted.

usage: check.cmd check_cameras_cpp.py
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_workspace_cpp import SERVER, browser, dump, fixture  # noqa: E402

PORT = 8889


def call(path: str):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=20) as reply:
            return reply.status, json.loads(reply.read() or b"{}")
    except urllib.error.HTTPError as failure:
        return failure.code, json.loads(failure.read() or b"{}")


def camera_track(eye) -> dict:
    # World-to-camera for a camera at `eye` looking down +Z (OpenCV axes), so the
    # translation is -eye and the eye lands where the test asks for it.
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, 3] = -np.asarray(eye, np.float32)
    return matrix


def main() -> int:
    if not SERVER.is_file():
        print("  skipped: the server is missing")
        return 0
    root = Path(tempfile.mkdtemp(prefix="cameras_root_"))
    project = fixture(root)
    track = np.stack([camera_track([0.0, 1.2, -3.0]), camera_track([-0.4, 1.2, -2.6])])
    np.savez(project / "flow_camera.npz",
             camera_RT=track, camera_RT_yup=track,
             K=np.asarray([[800.0, 0.0, 320.0], [0.0, 800.0, 180.0], [0.0, 0.0, 1.0]],
                          np.float32),
             camera_sample_indices=np.asarray([0, 8], np.int64))

    server = subprocess.Popen([str(SERVER), "--port", str(PORT), "--root", str(root)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = []
    try:
        for _ in range(240):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health",
                                            timeout=1) as reply:
                    if Path(json.loads(reply.read())["root"]).resolve() != root.resolve():
                        raise SystemExit(f"port {PORT} is held by another server")
                break
            except OSError:
                time.sleep(0.25)

        status, document = call("/api/projects/demo/cameras.json")
        served = (status == 200 and document.get("frames") == 2
                  and len(document.get("track") or []) == 2
                  and len(document["track"][0]) == 16
                  and abs(document["track"][1][3] - 0.4) < 1e-6
                  and document.get("samples") == [0, 8]
                  and len(document.get("intrinsic") or []) == 9)
        ok.append(served)
        print(f"  camera track: status={status} frames={document.get('frames')} "
              f"samples={document.get('samples')} -> {'OK' if served else 'FAIL'}")

        # A project without a camera stage answers 404 instead of an empty track.
        modern = root / "projects" / "plain"
        modern.mkdir()
        (modern / "project.json").write_text(json.dumps({"frames": 4, "fps": 30.0}),
                                             encoding="utf-8")
        status, _ = call("/api/projects/plain/cameras.json")
        missing = status == 404
        ok.append(missing)
        print(f"  no camera stage: {status} -> {'OK' if missing else 'FAIL'}")

        executable = browser()
        if executable is None:
            print("  viewport: no browser installed: skipped")
        else:
            dom = dump(executable, f"http://127.0.0.1:{PORT}/?project=demo&selftest=render", 240)
            # `diag.js` records a handler that threw into the document this dump is read from.
            quiet = "js-errors" not in dom
            ok.append(quiet)
            print(f"  the page threw nothing -> {'OK' if quiet else 'FAIL'}")
            found = re.search(r"cams=(\d+)", dom)
            preview = re.search(r"view=(\w+)", dom)
            lit = re.search(r"render-selftest: (\d+) lit pixels", dom)
            # Looking through the track must change the view, not just the toggle.
            drawn = (bool(found) and int(found.group(1)) == 2
                     and bool(preview) and preview.group(1) == "camera")
            ok.append(drawn)
            print(f"  viewport frustums: cams={found.group(1) if found else '?'} "
                  f"view={preview.group(1) if preview else '?'} "
                  f"lit={lit.group(1) if lit else '?'} -> {'OK' if drawn else 'FAIL'}")
    finally:
        server.terminate()
        server.wait(timeout=10)
        shutil.rmtree(root, ignore_errors=True)
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
