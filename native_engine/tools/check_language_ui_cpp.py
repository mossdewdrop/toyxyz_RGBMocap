"""Check that switching the language at runtime re-renders the whole workspace.

The menu is the primary way an operator changes the language, so the switch has to
reach more than the static chrome: the People strip, its tooltips and the status
line are rebuilt by the `languagechange` hook. Each locale is compared against its
own dictionary, so a browser that starts in that language still proves the wiring.

usage: check.cmd check_language_ui_cpp.py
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

PORT = 8892


def main() -> int:
    executable = browser()
    if executable is None or not SERVER.is_file():
        print("  skipped: no browser or server")
        return 0
    root = Path(tempfile.mkdtemp(prefix="lang_ui_"))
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

        for code in ("ja", "zh", "ko", "it", "de", "fr", "es", "en"):
            dom = dump(executable,
                       f"http://127.0.0.1:{PORT}/?project=demo&selftest=lang&to={code}", 240)
            # `diag.js` records a handler that threw into the document this dump is read from.
            quiet = "js-errors" not in dom
            ok.append(quiet)
            print(f"  the page threw nothing -> {'OK' if quiet else 'FAIL'}")
            report = re.search(r"lang-selftest: (ok|fail) to=(\w+) lang=(\w+) "
                               r"missing=(\d+) menu=(\w+) heading=(\w+) help=(\w+)", dom)
            switched = (report is not None and report.group(1) == "ok"
                        and report.group(2) == code and report.group(3) == code
                        and report.group(4) == "0")
            ok.append(switched)
            print(f"  {code}: {report.group(0) if report else 'no report'} -> "
                  f"{'OK' if switched else 'FAIL'}")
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
