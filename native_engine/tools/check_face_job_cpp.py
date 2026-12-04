"""The face stage as a job of its own.

`POST /api/jobs {from: "face"}` exists and nothing was watching it: the face stage reads the
project's tracking table and never touches the motion cache, which is what makes it re-runnable on
its own — and a project whose `face_params.npz` predates a fix had no way to get new ones without
redoing the whole reconstruction. The page now offers the action; this drives it the way the page
does and checks what it wrote.

  * a face-only job is accepted and finishes, without producing a motion (the delivered
    take is byte-identical afterwards, because the stage is not followed by the chain);
  * it writes `face_params.npz` with the 24 channels the sinks read;
  * a project with no tracking table is refused (409, naming the stage to run) rather than
    failing inside the stage;
  * the page's button really posts the job, driven in a headless browser (`?selftest=face`).

usage: check.cmd check_face_job_cpp.py
"""
from __future__ import annotations

import os
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from runtime_names import exe, link_tree

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = Path(os.environ.get("RGB_MOCAP_EXAMPLE_DATA", r"U:\toyxyz_RGBMocap\example_data"))

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_workspace_cpp import SERVER, browser, dump, fixture  # noqa: E402

CLOSE_UP = EXAMPLE / "halfbody" / "video.mp4"
PORT = 8905
CHANNELS = 24


def call(method: str, path: str, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                     method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=120) as reply:
            return reply.status, json.loads(reply.read() or b"{}")
    except urllib.error.HTTPError as failure:
        body = failure.read()
        return failure.code, json.loads(body or b"{}")


def main() -> int:
    # A route the page cannot reach is the defect this file exists to prevent, so the
    # wiring is asserted beside the behaviour: the button, the callback, the route name
    # and the label in every locale the page ships.
    web = ROOT / "web"
    read = lambda name: (web / name).read_text(encoding="utf-8")  # noqa: E731
    wired = ('id="action-face"' in read("index.html")
             and 'getElementById("action-face")' in read("sidebar.js")
             and 'startJob("face")' in read("workspace.js")
             and all('"sidebar.runFace"' in path.read_text(encoding="utf-8")
                     for path in sorted((web / "lang").glob("*.js"))))
    print(f"  the page offers it (button, sidebar, workspace, locales) -> "
          f"{'OK' if wired else 'FAIL'}")
    if not wired:
        print("FAIL")
        return 1

    if not SERVER.is_file():
        print("  skipped: the server is not built")
        return 0
    engine = ROOT / "dist" / "engine"
    if not (engine / exe("face_track")).is_file():
        print("  skipped: the installed engine has no face_track (run build.cmd)")
        return 0
    if not CLOSE_UP.is_file():
        print(f"  skipped: the close-up fixture is absent ({CLOSE_UP})")
        return 0

    room = Path(tempfile.mkdtemp(prefix="facejob_"))
    ok = []
    try:
        project = fixture(room)
        # The fixture's clip is whatever the export used; the face stage wants `input.mp4`.
        shutil.copyfile(CLOSE_UP, project / "input.mp4")
        (project / "face_params.npz").unlink(missing_ok=True)
        motion = project / "motion.bvh"
        before = motion.read_bytes()
        for name in ("engine", "models", "data"):
            link_tree(str(ROOT / "dist" / name), str(room / name))

        server = subprocess.Popen([str(SERVER), "--port", str(PORT), "--root", str(room)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(240):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=1)
                    break
                except OSError:
                    time.sleep(0.25)

            status, job = call("POST", "/api/jobs", {"project": "demo", "from": "face"})
            accepted = status == 202 and bool(job.get("id"))
            ok.append(accepted)
            print(f"  a face-only job is accepted ({status}) -> {'OK' if accepted else 'FAIL'}")
            if not accepted:
                return 1

            state = "running"
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                _, detail = call("GET", f"/api/jobs/{job['id']}")
                state = detail.get("state", "?")
                if state in ("finished", "failed", "cancelled"):
                    break
                time.sleep(1)
            finished = state == "finished"
            ok.append(finished)
            print(f"  and it finishes ({state}) -> {'OK' if finished else 'FAIL'}")

            written = project / "face_params.npz"
            plausibly = False
            if written.is_file():
                with np.load(written) as archive:
                    values = archive["values"] if "values" in archive.files else None
                    plausibly = values is not None and values.shape[1] == CHANNELS
            ok.append(plausibly)
            print(f"  it writes face_params.npz with {CHANNELS} channels "
                  f"({written.stat().st_size if written.is_file() else 0} bytes) -> "
                  f"{'OK' if plausibly else 'FAIL'}")

            # The motion cache is what makes this stage re-runnable: the delivered take
            # must be byte-identical afterwards, not merely still on disk.
            kept = motion.read_bytes() == before
            ok.append(kept)
            print(f"  the delivered motion is byte-identical -> {'OK' if kept else 'FAIL'}")

            # The page's own button: clicking it has to reach the route. The fixture cannot
            # run the stage — there is no engine under this root — so the selftest records the
            # request the click makes instead of watching a job.
            executable = browser()
            if executable is None:
                print("  no browser installed: the button was not clicked")
            else:
                page = dump(executable,
                            f"http://127.0.0.1:{PORT}/?project=demo&selftest=face")
                clicked = "face-selftest: ok" in page
                if "js-errors" in page:
                    print("  the page threw: see #js-errors -> FAIL")
                    clicked = False
                ok.append(clicked)
                print("  the sidebar button posts a face job -> "
                      f"{'OK' if clicked else 'FAIL'}")

            # A project with no tracking table is refused, not failed inside the stage.
            # The server's convention for "an earlier stage has not run" is 409, the same
            # answer `flowhmr` gives, and the reason names the stage to run.
            bare = room / "projects" / "bare"
            bare.mkdir(parents=True, exist_ok=True)
            (bare / "project.json").write_text(json.dumps({"frames": 4, "fps": 30.0}),
                                              encoding="utf-8")
            status, refusal = call("POST", "/api/jobs", {"project": "bare", "from": "face"})
            refused = status == 409 and "people" in str(refusal.get("error", ""))
            ok.append(refused)
            print(f"  a project with no tracking table is refused ({status}: "
                  f"{refusal.get('error', '')}) -> {'OK' if refused else 'FAIL'}")
        finally:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
    finally:
        shutil.rmtree(room, ignore_errors=True)

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
