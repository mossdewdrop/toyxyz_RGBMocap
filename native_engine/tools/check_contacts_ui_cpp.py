"""Check that a foot edit through the timeline leaves the hand locks alone.

`POST /contacts` replaces the saved edit, so an empty `hands` block would wipe the
automatic palm contacts. The page therefore sends `hands` only after a hand track
was touched. This drives the real page: a foot lock is dragged in, and the hand
locks saved beforehand must still be there.

usage: check.cmd check_contacts_ui_cpp.py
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

sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_workspace_cpp import SERVER, browser, dump, fixture  # noqa: E402

PORT = 8890


def call(method: str, path: str, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                     method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=20) as reply:
            return reply.status, json.loads(reply.read() or b"{}")
    except urllib.error.HTTPError as failure:
        return failure.code, json.loads(failure.read() or b"{}")


def hands_of(document: dict) -> dict:
    manual = document.get("manual") or {}
    hands = manual.get("hands") or {}
    return {"left": [list(run) for run in hands.get("left") or []],
            "right": [list(run) for run in hands.get("right") or []]}


def feet_of(document: dict) -> dict:
    manual = document.get("manual") or {}
    return {"left": [list(run) for run in manual.get("left") or []],
            "right": [list(run) for run in manual.get("right") or []]}


def main() -> int:
    executable = browser()
    if executable is None or not SERVER.is_file():
        print("  skipped: no browser or server")
        return 0
    root = Path(tempfile.mkdtemp(prefix="contacts_ui_"))
    fixture(root)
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

        # Hand locks exist first: without them the test could pass by accident.
        status, seeded = call("POST", "/api/projects/demo/contacts",
                              {"feet": {"left": [], "right": []},
                               "hands": {"left": [[0, 3]], "right": [[5, 8]]}})
        seeded_hands = hands_of(seeded)
        didnothing = (status == 200 and seeded_hands["left"] == [[0, 3]]
                      and seeded_hands["right"] == [[5, 8]])
        ok.append(didnothing)
        print(f"  hands seeded: status={status} hands={seeded_hands} -> "
              f"{'OK' if didnothing else 'FAIL'}")
        if not didnothing:
            return 1

        dom = dump(executable, f"http://127.0.0.1:{PORT}/?project=demo&selftest=footlock", 240)
        # `diag.js` records a handler that threw into the document this dump is read from.
        quiet = "js-errors" not in dom
        ok.append(quiet)
        print(f"  the page threw nothing -> {'OK' if quiet else 'FAIL'}")
        report = re.search(r"footlock-selftest: (ok|fail) feet=(true|false) "
                           r"handsDirty=(true|false)", dom)
        dragged = bool(report) and report.group(1) == "ok"
        ok.append(dragged)
        print(f"  foot lock dragged: {report.group(0) if report else 'no report'} -> "
              f"{'OK' if dragged else 'FAIL'}")

        _, document = call("GET", "/api/projects/demo/contacts")
        kept = hands_of(document) == seeded_hands
        feet = feet_of(document)
        changed = bool(feet["left"] or feet["right"])
        ok.append(kept and changed)
        print(f"  hands kept: {kept} hands={hands_of(document)} feet={feet} -> "
              f"{'OK' if kept and changed else 'FAIL'}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
        shutil.rmtree(root, ignore_errors=True)
    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
