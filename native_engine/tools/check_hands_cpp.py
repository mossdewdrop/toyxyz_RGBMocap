"""Check the HaMeR switch: the project option and the job entry point.

`GET/POST /api/projects/<id>/hands` stores `flow_options.hamer` in project.json,
defaults to on like the original, and rejects anything that is not a boolean. A
job may start at the hand pass only when the motion chain has run. The finger
stage itself is covered by check_hand_refine_cpp.py.

usage: check.cmd check_hands_cpp.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_workspace_cpp import browser, dump  # noqa: E402
SERVER = ROOT / "native_engine" / "build_gpu" / "Release" / "mocap_server.exe"
PORT = 8871


def call(method: str, path: str, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data, method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as reply:
            return reply.status, json.loads(reply.read() or b"{}")
    except urllib.error.HTTPError as failure:
        return failure.code, json.loads(failure.read() or b"{}")


def manifest(project: Path) -> dict:
    return json.loads((project / "project.json").read_text(encoding="utf-8"))


def main() -> int:
    if not SERVER.is_file():
        print("  skipped: mocap_server is not built")
        return 0
    root = Path(tempfile.mkdtemp(prefix="hands_root_"))
    shutil.copytree(ROOT / "web", root / "web")
    project = root / "projects" / "demo"
    project.mkdir(parents=True)
    (project / "project.json").write_text(
        json.dumps({"fps": 30.0, "frames": 2, "width": 320, "height": 180,
                    "pipeline": {"model": "flowhmr"}}), encoding="utf-8")
    (project / "flow_prediction.npz").write_bytes(b"placeholder")
    bare = root / "projects" / "bare"
    bare.mkdir(parents=True)
    (bare / "project.json").write_text(json.dumps({"fps": 30.0}), encoding="utf-8")

    server = subprocess.Popen([str(SERVER), "--port", str(PORT), "--root", str(root)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = []
    try:
        for _ in range(240):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=1):
                    break
            except OSError:
                time.sleep(0.25)

        status, document = call("GET", "/api/projects/demo/hands")
        defaults = (status == 200 and document.get("hamer") is True
                    and document.get("has_hands") is False)
        ok.append(defaults)
        print(f"  default: status={status} hamer={document.get('hamer')} "
              f"has_hands={document.get('has_hands')} -> {'OK' if defaults else 'FAIL'}")

        status, document = call("POST", "/api/projects/demo/hands", {"hamer": False})
        stored = manifest(project).get("flow_options", {})
        off = (status == 200 and document.get("hamer") is False and stored.get("hamer") is False)
        ok.append(off)
        print(f"  off: status={status} stored={stored.get('hamer')} -> "
              f"{'OK' if off else 'FAIL'}")

        status, _ = call("POST", "/api/projects/demo/hands", {"hamer": True})
        status_after, document = call("GET", "/api/projects/demo/hands")
        back_on = (status == 200 and status_after == 200 and document.get("hamer") is True
                   and manifest(project).get("flow_options", {}).get("hamer") is True)
        ok.append(back_on)
        print(f"  on again: hamer={document.get('hamer')} -> {'OK' if back_on else 'FAIL'}")

        rejected = []
        for payload in ({"hamer": "yes"}, {"hamer": 1}, {}):
            status, _ = call("POST", "/api/projects/demo/hands", payload)
            rejected.append(status == 400)
        ok.append(all(rejected))
        print(f"  invalid payloads rejected: {rejected} -> {'OK' if all(rejected) else 'FAIL'}")

        status, _ = call("GET", "/api/projects/nope/hands")
        ok.append(status == 404)
        print(f"  missing project: {status} -> {'OK' if status == 404 else 'FAIL'}")

        status, _ = call("POST", "/api/jobs", {"project": "bare", "from": "hands"})
        ok.append(status == 409)
        print(f"  hand pass without motion: {status} -> {'OK' if status == 409 else 'FAIL'}")

        status, _ = call("POST", "/api/jobs", {"project": "demo", "from": "banana"})
        ok.append(status == 400)
        print(f"  unknown start: {status} -> {'OK' if status == 400 else 'FAIL'}")

        status, document = call("GET", "/api/projects/demo")
        ok.append(status == 200 and "has_hands" in document)
        print(f"  project detail exposes has_hands: {document.get('has_hands')} -> "
              f"{'OK' if status == 200 and 'has_hands' in document else 'FAIL'}")

        # The page's button, in a real browser: the pass cannot run without its model, so what
        # the click posts is what gets asserted.
        executable = browser()
        if executable is None:
            print("  no browser installed: the button was not clicked")
        else:
            page = dump(executable, f"http://127.0.0.1:{PORT}/?project=demo&selftest=hands")
            clicked = "hands-selftest: ok" in page
            if "js-errors" in page:
                print("  the page threw: see #js-errors -> FAIL")
                clicked = False
            ok.append(clicked)
            print(f"  the sidebar button posts a hands job -> {'OK' if clicked else 'FAIL'}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
