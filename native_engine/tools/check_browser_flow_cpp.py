"""Walk the whole workflow through the page, the way a user does.

Copies a real clip into a throwaway root, then drives the real controls in a
headless browser: Find person (detect only) -> trim a take -> Reconstruct 3D on
that take -> play -> Export... -> Export Preview. Every job runs on the server, so
this only waits for it; each action is a click in the page, and the page reports
what it did through its own `?selftest=flow` hook.

usage: check.cmd check_browser_flow_cpp.py [--clip <file>] [--frames 24]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from runtime_names import browser, link_tree

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "native_engine" / "build_gpu" / "Release" / "mocap_server.exe"
DEFAULT_CLIP = Path(r"D:\Tools\hitomi_downloader_GUI\hitomi_downloaded_bili\游戏参考手册"
                    r"\【动作参考】飞扑前滚翻接地 (1MdBoYjEQf).mp4")
FALLBACK_CLIP = ROOT / "projects" / "_native_sam_test" / "person_001" / "input.mp4"
# Picked per run: a fixed port can be left listening by an earlier aborted run,
# and then the new server dies while the health check answers the stale one.
PORT = 0
# The browser the page is dumped from: Chromium-family, found per platform or through
# `RGB_MOCAP_BROWSER` — see `runtime_names.browser`.

def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def dump(executable: Path, url: str, budget: int = 30000, limit: float = 240) -> str:
    # A pending fetch can freeze a virtual-time browser indefinitely, so the wall
    # clock is the only thing that ends a stuck step.
    try:
        result = subprocess.run([str(executable), "--headless=new",
                                 "--enable-unsafe-swiftshader", "--disable-gpu",
                                 "--window-size=1440,900",
                                 f"--virtual-time-budget={budget}", "--dump-dom", url],
                                capture_output=True, text=True, timeout=limit)
    except subprocess.TimeoutExpired:
        return ""
    return result.stdout or ""


def call(method: str, path: str, payload=None, body: bytes | None = None):
    data = body if body is not None else (
        None if payload is None else json.dumps(payload).encode())
    headers = {"Content-Type": "application/octet-stream" if body is not None
               else "application/json"}
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data, method=method,
                                     headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=120) as reply:
            return reply.status, reply.read()
    except urllib.error.HTTPError as failure:
        return failure.code, failure.read()
    except OSError as failure:
        # A dropped server must surface as a FAIL line, not a traceback.
        return 0, str(failure).encode()


def log_tail(path: Path, lines: int = 12) -> str:
    try:
        text = path.read_text(errors="replace").strip().splitlines()
    except OSError:
        return "(no log)"
    return " | ".join(text[-lines:]) or "(empty log)"


def wait_job(job: str, timeout: float) -> tuple[str, float]:
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        status, body = call("GET", f"/api/jobs/{job}")
        detail = json.loads(body or b"{}")
        if detail.get("state") in ("finished", "failed", "cancelled"):
            return detail.get("state", "?"), time.monotonic() - started
        time.sleep(1)
    return "timeout", time.monotonic() - started


# Every step reads a dump; a handler that threw is recorded there by `diag.js` and nowhere else,
# so the name of each offending step is kept for one assertion at the end.
THREW: list[str] = []


def flow_step(executable: Path, project: str, step: str, extra: str = "",
              budget: int = 30000, limit: float = 240) -> str:
    url = f"http://127.0.0.1:{PORT}/?project={project}&selftest=flow&step={step}{extra}"
    page = dump(executable, url, budget, limit)
    if "js-errors" in page:
        THREW.append(step)
    match = re.search(r"flow-selftest: ([^<\"]*)", page)
    return match.group(1).strip() if match else "no report"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip", default=str(DEFAULT_CLIP))
    parser.add_argument("--frames", type=int, default=24)
    options = parser.parse_args()
    executable = browser()
    if executable is None:
        print("  skipped: no browser installed")
        return 0
    clip = Path(options.clip)
    if not clip.is_file():
        clip = FALLBACK_CLIP
    if not clip.is_file() or not SERVER.is_file():
        print("  skipped: the clip or mocap_server is missing")
        return 0
    take_frames = max(8, options.frames)
    global PORT
    PORT = free_port()

    root = Path(tempfile.mkdtemp(prefix="browser_flow_"))
    shutil.copytree(ROOT / "web", root / "web")
    for name in ("models", "data"):
        link_tree(str(ROOT / name), str(root / name))
    server_log = root / "server.log"
    log = server_log.open("w")
    server = subprocess.Popen([str(SERVER), "--port", str(PORT), "--root", str(root)],
                              stdout=log, stderr=log)
    ok = []
    try:
        healthy = False
        for _ in range(240):
            if server.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=1):
                    healthy = True
                    break
            except OSError:
                time.sleep(0.25)
        if not healthy:
            print(f"  server did not start on port {PORT}: {log_tail(server_log)}")
            return 1

        # The drop handler posts the clip this way; the page's own drag path is
        # covered by check_workspace_cpp.py (?selftest=upload).
        status, body = call("POST", "/api/projects?name=flow&source=clip.mp4",
                            body=clip.read_bytes())
        created = status == 201
        ok.append(created)
        state = json.loads(body or b"{}")
        print(f"  clip: {state.get('frames')} frames {state.get('width')}x{state.get('height')}"
              f" -> {'OK' if created else 'FAIL'}")
        if not created:
            return 1
        # The trim below cannot ask for more frames than the clip has. The default clip here is
        # long enough for `--frames`, but the fallback is twelve frames and asking for
        # [0, 24) of it is a 400 "the range must fit the clip" that reads like a page failure.
        available = int(state.get("frames") or 0)
        if available:
            take_frames = max(8, min(take_frames, available))

        # 1. Find person: detection only, so a long clip can be trimmed first.
        started = time.monotonic()
        detected = flow_step(executable, "flow", "detect")
        job = (re.search(r"job=(\S+)", detected) or [None, None])[1]
        detect_ok = bool(job) and detected.startswith("detect ok")
        if detect_ok:
            state_name, waited = wait_job(job, 900)
            detect_ok = state_name == "finished"
            print(f"  find person: {state_name} in {waited:.0f}s (page: {detected}) -> "
                  f"{'OK' if detect_ok else 'FAIL'}")
        else:
            print(f"  find person: {detected} -> FAIL")
        ok.append(detect_ok)
        if not detect_ok:
            return 1

        # 2. Trim the working range through the same function the grips call.
        #    The trim is project state, so the project keeps its id.
        trimmed = flow_step(executable, "flow", "trim", f"&start=0&end={take_frames}")
        window = (re.search(r"window=(\S+)", trimmed) or [None, None])[1]
        trim_ok = trimmed.startswith("trim ok") and window == f"0-{take_frames}"
        ok.append(trim_ok)
        print(f"  trim: {trimmed} -> {'OK' if trim_ok else 'FAIL'}"
              f" (took {time.monotonic() - started:.0f}s)")
        if not trim_ok:
            return 1
        take = "flow"

        # 3. Reconstruct 3D over the trimmed range: the whole chain, from the page.
        rebuilt = flow_step(executable, take, "reconstruct")
        job = (re.search(r"job=(\S+)", rebuilt) or [None, None])[1]
        rebuild_ok = bool(job) and rebuilt.startswith("reconstruct ok")
        if rebuild_ok:
            state_name, waited = wait_job(job, 3600)
            rebuild_ok = state_name == "finished"
            print(f"  reconstruct: {state_name} in {waited:.0f}s -> "
                  f"{'OK' if rebuild_ok else 'FAIL'}")
        else:
            print(f"  reconstruct: {rebuilt} -> FAIL")
        ok.append(rebuild_ok)
        if not rebuild_ok:
            return 1

        folder = root / "projects" / take
        wanted = ("flow_prediction.npz", "flow_hand_boxes.npy", "flow_hamer_hands.npz",
                  "corrected_initial.npz", "motion.bvh", "motion.fbx", "motion_mesh.json")
        absent = [name for name in wanted if not (folder / name).is_file()]
        ok.append(not absent)
        print(f"  artifacts: {len(wanted) - len(absent)}/{len(wanted)}"
              + (f" missing={absent}" if absent else "") + f" -> {'OK' if not absent else 'FAIL'}")

        # 4. Play, export, preview: the controls a user reaches for next. The page
        # cannot advance its clock without animation frames, so playback is judged
        # by the transport starting/stopping and by the motion spanning the take.
        played = flow_step(executable, take, "play")
        play_ok = played.startswith("play ok") and f"frames={take_frames}" in played
        ok.append(play_ok)
        print(f"  playback: {played} -> {'OK' if play_ok else 'FAIL'}")

        exported = flow_step(executable, take, "export")
        export_ok = exported.startswith("export ok")
        ok.append(export_ok)
        print(f"  export dialog: {exported} -> {'OK' if export_ok else 'FAIL'}")

        previewed = flow_step(executable, take, "preview", budget=120000, limit=300)
        preview_ok = previewed.startswith("preview ok")
        ok.append(preview_ok)
        print(f"  export preview: {previewed} -> {'OK' if preview_ok else 'FAIL'}")

        quiet = not THREW
        ok.append(quiet)
        print(f"  no step threw in its handlers ({', '.join(THREW) or 'none'}) -> "
              f"{'OK' if quiet else 'FAIL'}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
        log.close()
        # A job that failed leaves its reason only in this log; keep it readable.
        if ok and not all(ok):
            print(f"  server log: {log_tail(server_log)}")
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
