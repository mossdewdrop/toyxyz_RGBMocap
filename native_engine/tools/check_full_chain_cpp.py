"""Run the whole FlowHMR chain through the server and check what it delivers.

Every other check exercises one stage; this one starts a job the way the page does
and follows it to `finished`, then asserts the artifacts and the routes the
workspace reads: people → FlowHMR → HaMeR → correction → export, the BVH, the FBX,
the preview surface and the export receipt. It is the only check that covers the
stage wiring itself, and it needs the GPU services.

usage: check.cmd check_full_chain_cpp.py     (about a minute on the GPU)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = sys.platform.startswith("win")
SUFFIX = ".exe" if WINDOWS else ""
# The Visual Studio layout puts the build under build_gpu/Release; a single-config
# generator (Linux) puts it straight in the build folder.
SERVER = next((path for path in (
    Path(os.environ["MOCAP_SERVER"]) if os.environ.get("MOCAP_SERVER") else None,
    ROOT / "native_engine" / "build_gpu" / "Release" / f"mocap_server{SUFFIX}",
    ROOT / "native_engine" / "build" / f"mocap_server{SUFFIX}",
) if path is not None and path.is_file()),
    ROOT / "native_engine" / "build_gpu" / "Release" / f"mocap_server{SUFFIX}")
FIXTURE = ROOT / "projects" / "_native_sam_test" / "person_001"
PORT = 8875
STAGES = ("people", "flowhmr", "hand_refine", "correct", "flow_export", "motion_mesh")
DELIVERED = ("flow_prediction.npz", "flow_hand_boxes.npy", "flow_hamer_hands.npz",
             "flow_hamer_prediction.npz", "corrected_initial.npz", "motion.bvh", "motion.fbx",
             "motion_mesh.json")


def call(method: str, path: str, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data, method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=300) as reply:
            return reply.status, reply.read()
    except urllib.error.HTTPError as failure:
        return failure.code, failure.read()


def main() -> int:
    if not SERVER.is_file():
        print("  skipped: mocap_server is not built")
        return 0
    if not (FIXTURE / "input.mp4").is_file():
        print("  skipped: the recorded clip is missing")
        return 0

    root = Path(tempfile.mkdtemp(prefix="full_chain_root_"))
    shutil.copytree(ROOT / "web", root / "web")
    # The stages resolve the graphs and engine data against the server's root, so
    # the temporary tree borrows them instead of copying several gigabytes.
    for name in ("models", "data"):
        try:
            if WINDOWS:
                result = subprocess.run(["cmd", "/c", "mklink", "/J", str(root / name),
                                         str(ROOT / name)], capture_output=True, text=True)
                if result.returncode != 0:
                    raise OSError(result.stderr.strip())
            else:
                os.symlink(ROOT / name, root / name)
        except OSError as failure:
            print(f"  skipped: cannot link the {name} folder ({str(failure)[:80]})")
            return 0
    project = root / "projects" / "demo"
    person = project / "people" / "person_0001"
    person.mkdir(parents=True)
    shutil.copy2(FIXTURE / "input.mp4", project / "input.mp4")
    shutil.copy2(FIXTURE / "tracking.npz", person / "tracking.npz")
    state = {"fps": 30.0, "frames": 12, "width": 1920, "height": 1080,
             "pipeline": {"model": "flowhmr"}}
    (project / "project.json").write_text(json.dumps(state), encoding="utf-8")
    (project / "people.json").write_text(json.dumps(
        {"active": 1, "people": [{"id": 1, "checked": True, "name": "person"}]}), encoding="utf-8")

    server = subprocess.Popen([str(SERVER), "--port", str(PORT), "--root", str(root)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = []
    try:
        for _ in range(80):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=1):
                    break
            except OSError:
                time.sleep(0.25)

        started = time.monotonic()
        status, body = call("POST", "/api/jobs", {"project": "demo"})
        job = json.loads(body).get("id") if status == 202 else None
        if job is None:
            print(f"  job start: status={status} -> FAIL")
            return 1
        detail = {}
        for _ in range(600):
            status, body = call("GET", f"/api/jobs/{job}")
            detail = json.loads(body or b"{}")
            if detail.get("state") in ("finished", "failed", "cancelled"):
                break
            time.sleep(1)
        elapsed = time.monotonic() - started
        finished = detail.get("state") == "finished"
        ok.append(finished)
        print(f"  job: state={detail.get('state')} in {elapsed:.0f}s -> "
              f"{'OK' if finished else 'FAIL'}")
        if not finished:
            _, log = call("GET", "/api/projects/demo/log?lines=20")
            print("  " + log.decode("utf-8", "replace").strip().replace("\n", "\n  ")[-600:])
            return 1

        status, body = call("GET", "/api/projects/demo")
        described = json.loads(body)
        # What each stage put on the card, in the job document and in the page's log:
        # these are the numbers the residency plan is built from.
        peaks = (detail.get("vram") or {}).get("stages") or {}
        flow_peak = (peaks.get("flowhmr") or {}).get("peak_mb") or 0
        logged = "vram: flowhmr peak" in (detail.get("log") or "")
        vram_ok = flow_peak > 0 and logged
        ok.append(vram_ok)
        print("  vram peaks: "
              + ", ".join(f"{name}={entry.get('peak_mb')}" for name, entry in peaks.items())
              + f" logged={logged} -> {'OK' if vram_ok else 'FAIL'}")
        stages = described.get("stages", {})
        missing = [name for name in STAGES if (stages.get(name) or {}).get("status") != "complete"]
        ok.append(not missing)
        print(f"  stages complete: {[name for name in STAGES if name not in missing]}"
              + (f" missing={missing}" if missing else "") + f" -> {'OK' if not missing else 'FAIL'}")

        absent = [name for name in DELIVERED if not (project / name).is_file()]
        ok.append(not absent)
        print(f"  artifacts: {len(DELIVERED) - len(absent)}/{len(DELIVERED)}"
              + (f" missing={absent}" if absent else "") + f" -> {'OK' if not absent else 'FAIL'}")

        flags = (described.get("has_bvh") is True and described.get("has_fbx") is True
                 and described.get("has_hands") is True)
        ok.append(flags)
        print(f"  listing flags: bvh={described.get('has_bvh')} fbx={described.get('has_fbx')} "
              f"hands={described.get('has_hands')} -> {'OK' if flags else 'FAIL'}")

        status, payload = call("GET", "/api/projects/demo/motion.fbx")
        fbx_ok = status == 200 and payload[:18] == b"Kaydara FBX Binary"
        ok.append(fbx_ok)
        print(f"  GET motion.fbx: status={status} bytes={len(payload)} -> "
              f"{'OK' if fbx_ok else 'FAIL'}")

        status, payload = call("GET", "/api/projects/demo/motion.bvh")
        text = payload.decode("utf-8", "replace")
        bvh_ok = status == 200 and "Frames: 12" in text and text.count("JOINT") == 51
        ok.append(bvh_ok)
        print(f"  GET motion.bvh: status={status} frames=12 joints=52 -> "
              f"{'OK' if bvh_ok else 'FAIL'}")

        receipt = json.loads((project / "motion_artifacts.json").read_text(encoding="utf-8"))
        outputs = sorted(receipt.get("outputs", {}))
        receipt_ok = outputs == ["motion.bvh", "motion.fbx"]
        ok.append(receipt_ok)
        print(f"  export receipt: {outputs} -> {'OK' if receipt_ok else 'FAIL'}")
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
