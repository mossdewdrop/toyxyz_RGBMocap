"""Check that the viewport draws every ticked person, not only the active one.

The reference reconstructs all ticked people in one run and shows them together;
the active one is only the actor the timeline edits. This builds a two-person
project, serves it and drives a headless browser: the page must load the second
person's motion from their own folder and pose them beside the active one.

usage: check.cmd check_multi_actor_cpp.py
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_workspace_cpp import SERVER, browser, dump, fixture  # noqa: E402

PORT = 8884


def call(method: str, path: str, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                     method=method,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=20) as reply:
        return reply.status, json.loads(reply.read() or b"{}")


def main() -> int:
    executable = browser()
    if executable is None or not SERVER.is_file():
        print("  skipped: no browser or server")
        return 0
    root = Path(tempfile.mkdtemp(prefix="multi_actor_root_"))
    project = fixture(root)

    # A second person: results in their own folder, ticked, with their own colour.
    manifest = json.loads((project / "people.json").read_text(encoding="utf-8"))
    manifest["people"].append({"id": 2, "name": "Person 2", "checked": True,
                               "color": "#c78f5f", "preview": "people/person_0002",
                               "first": 0, "last": int(manifest["people"][0]["last"])})
    manifest["active"] = 1
    (project / "people.json").write_text(json.dumps(manifest), encoding="utf-8")
    # The reconstruction records which person owns the root motion.
    state = json.loads((project / "project.json").read_text(encoding="utf-8"))
    state["root_person"] = 1
    (project / "project.json").write_text(json.dumps(state), encoding="utf-8")
    other = project / "people" / "person_0002"
    (other / "motion").mkdir(parents=True)
    shutil.copy2(project / "motion.bvh", other / "motion" / "motion.bvh")

    server = subprocess.Popen([str(SERVER), "--port", str(PORT), "--root", str(root)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = []
    try:
        for _ in range(240):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health",
                                            timeout=1) as reply:
                    if Path(json.loads(reply.read())["root"]).resolve() == root.resolve():
                        break
            except OSError:
                time.sleep(0.25)

        # The per-person route is what the page loads; it must serve the second
        # person's motion and 404 cleanly when a slot has none.
        with urllib.request.urlopen(
                f"http://127.0.0.1:{PORT}/api/projects/demo/people/2/motion.bvh",
                timeout=10) as reply:
            served = (reply.status, len(reply.read()))
        route = served[0] == 200 and served[1] > 1000
        ok.append(route)
        print(f"  person route: status={served[0]} bytes={served[1]} -> "
              f"{'OK' if route else 'FAIL'}")

        url = f"http://127.0.0.1:{PORT}/?project=demo&selftest=actors"
        dom = dump(executable, url, 240)
        # `diag.js` records a handler that threw into the document this dump is read from.
        quiet = "js-errors" not in dom
        ok.append(quiet)
        print(f"  the page threw nothing -> {'OK' if quiet else 'FAIL'}")
        found = re.search(r"actors-selftest: (ok|fail) others=(\d+)/(\d+) bones=(\d+)-(?:&gt;|>)(\d+)",
                          dom)
        if found is None:
            ok.append(False)
            print("  actors selftest: no report")
        else:
            # Both actors keep their name badge above the body, and the root motion
            # belongs to person 1 while person 2 is drawn from their own folder.
            names = re.search(r"names=(\d+)", dom)
            slots = re.search(r"slots=([0-9-]+)", dom)
            labelled = (bool(names) and int(names.group(1)) == 2
                        and bool(slots) and slots.group(1) == "1-2")
            draw = found.group(1) == "ok" and labelled
            ok.append(draw)
            print(f"  actors selftest: others={found.group(2)}/{found.group(3)} "
                  f"bones={found.group(4)}->{found.group(5)} "
                  f"names={names.group(1) if names else '?'} "
                  f"slots={slots.group(1) if slots else '?'} -> "
                  f"{'OK' if draw else 'FAIL'}")

            # Making the other person active must not draw the root body twice: the
            # viewport keeps person 1 as the primary and adds person 2 beside them.
            call("POST", "/api/projects/demo/person", {"person": 2, "activate": True})
            again = dump(executable, url, 240)
            second = re.search(r"actors-selftest: (ok|fail) others=(\d+)/(\d+)", again)
            swapped = re.search(r"slots=([0-9-]+)", again)
            still = re.search(r"names=(\d+)", again)
            switched = (bool(second) and second.group(1) == "ok"
                        and bool(swapped) and swapped.group(1) == "1-2"
                        and bool(still) and int(still.group(1)) == 2)
            ok.append(switched)
            print(f"  active switched: others={second.group(2) if second else '?'} "
                  f"slots={swapped.group(1) if swapped else '?'} -> "
                  f"{'OK' if switched else 'FAIL'}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()
        shutil.rmtree(root, ignore_errors=True)
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
