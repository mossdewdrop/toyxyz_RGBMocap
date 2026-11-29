"""Check the degraded model manager: what is there, and where it belongs.

The app never downloads models; it only needs them in the right folders. This
checks the listing (with sizes), that the folder is created on demand, and that a
`POST {"open": false}` does not try to launch anything.

usage: check.cmd check_models_cpp.py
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
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "native_engine" / "build_gpu" / "Release" / "mocap_server.exe"
PORT = 8869
YOLO = b"model-bytes" * 100


def call(method: str, path: str, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                     method=method,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as reply:
            return reply.status, json.loads(reply.read() or b"{}")
    except urllib.error.HTTPError as failure:
        return failure.code, json.loads(failure.read() or b"{}")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="models_root_"))
    shutil.copytree(ROOT / "web", root / "web")
    (root / "models" / "yolo").mkdir(parents=True)
    (root / "models" / "yolo" / "yolov8x.pt").write_bytes(YOLO)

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

        status, document = call("GET", "/api/models")
        assets = {entry["role"]: entry for entry in document.get("assets", [])}
        yolo = assets.get("yolo_model", {})
        listed = (status == 200
                  and Path(document.get("folder", "")).resolve() == (root / "models").resolve()
                  and yolo.get("ready") is True and yolo.get("size") == len(YOLO)
                  and assets.get("sam_graphs", {}).get("ready") is False)
        ok.append(listed)
        print(f"  listing: status={status} yolo={yolo.get('size')} "
              f"missing={[role for role, entry in assets.items() if not entry.get('ready')][:2]}"
              f" -> {'OK' if listed else 'FAIL'}")

        status, document = call("POST", "/api/models", {"open": False})
        repeated = (status == 200 and document.get("folder") == (root / "models").as_posix())
        ok.append(repeated)
        print(f"  prepare: status={status} -> {'OK' if repeated else 'FAIL'}")

        # Verify records the digest the file had, so a later replacement shows.
        import hashlib
        status, document = call("POST", "/api/models", {"action": "verify"})
        verified = {entry["role"]: entry for entry in document.get("assets", [])}
        yolo = verified.get("yolo_model", {})
        checked = (status == 200 and yolo.get("verified") is True
                   and yolo.get("sha256") == hashlib.sha256(YOLO).hexdigest())
        ok.append(checked)
        print(f"  verify: status={status} sha256={str(yolo.get('sha256'))[:12]} "
              f"verified={yolo.get('verified')} -> {'OK' if checked else 'FAIL'}")

        # Importing replaces the file and verifies the new bytes.
        staged = root / "staged.pt"
        staged.write_bytes(b"imported-bytes" * 64)
        status, document = call("POST", "/api/models",
                                {"action": "import", "role": "yolo_model",
                                 "path": str(staged)})
        imported = {entry["role"]: entry for entry in document.get("assets", [])}
        yolo = imported.get("yolo_model", {})
        digest = hashlib.sha256(staged.read_bytes()).hexdigest()
        replaced = (status == 200 and yolo.get("verified") is True
                    and yolo.get("sha256") == digest
                    and (root / "models" / "yolo" / "yolov8x.pt").read_bytes()
                    == staged.read_bytes())
        ok.append(replaced)
        print(f"  import: status={status} size={yolo.get('size')} -> "
              f"{'OK' if replaced else 'FAIL'}")

        status, _ = call("POST", "/api/models",
                         {"action": "import", "role": "yolo_model",
                          "path": str(root / "missing.pt")})
        status2, _ = call("POST", "/api/models",
                          {"action": "import", "role": "nope", "path": str(staged)})
        guards = status == 400 and status2 == 400
        ok.append(guards)
        print(f"  import guards: missing={status} role={status2} -> "
              f"{'OK' if guards else 'FAIL'}")

        # A download replaces the slot only after its digest verifies, so a wrong
        # digest leaves the working file untouched.
        import hashlib
        import http.server
        import threading
        payload = b"downloaded-model" * 512
        good = hashlib.sha256(payload).hexdigest()

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 - the base class names it
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        files = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=files.serve_forever, daemon=True).start()
        link_url = f"http://127.0.0.1:{files.server_address[1]}/model.pt"
        link = link_url

        def wait_for_download(limit: float = 60.0) -> dict:
            started = time.monotonic()
            while time.monotonic() - started < limit:
                _, document = call("GET", "/api/models")
                job = document.get("download") or {}
                if job.get("status") in ("done", "failed"):
                    return job
                time.sleep(0.3)
            return {"status": "timeout"}

        before = (root / "models" / "yolo" / "yolov8x.pt").read_bytes()
        status, _ = call("POST", "/api/models",
                         {"action": "download", "role": "yolo_model", "url": link,
                          "sha256": "0" * 64})
        rejected = wait_for_download()
        kept = (root / "models" / "yolo" / "yolov8x.pt").read_bytes() == before
        refused = status == 200 and rejected.get("status") == "failed" and kept
        ok.append(refused)
        print(f"  download guard: status={status} job={rejected.get('status')} "
              f"kept={kept} -> {'OK' if refused else 'FAIL'}")

        status, _ = call("POST", "/api/models",
                         {"action": "download", "role": "yolo_model", "url": link,
                          "sha256": good})
        finished = wait_for_download()
        fetched = finished.get("status") == "done" and             (root / "models" / "yolo" / "yolov8x.pt").read_bytes() == payload
        _, document = call("GET", "/api/models")
        entry = {asset["role"]: asset for asset in document.get("assets", [])}.get(
            "yolo_model", {})
        verified = fetched and entry.get("verified") is True and entry.get("sha256") == good
        ok.append(verified)
        print(f"  download: status={status} job={finished.get('status')} "
              f"verified={entry.get('verified')} -> {'OK' if verified else 'FAIL'}")

        # Bad requests are refused before anything is fetched.
        bad_url, _ = call("POST", "/api/models",
                          {"action": "download", "role": "yolo_model",
                           "url": "ftp://example.test/x", "sha256": good})
        bad_digest, _ = call("POST", "/api/models",
                             {"action": "download", "role": "yolo_model",
                              "url": link, "sha256": "abc"})
        bad_role, _ = call("POST", "/api/models",
                           {"action": "download", "role": "nope",
                            "url": link, "sha256": good})
        guards = bad_url == 400 and bad_digest == 400 and bad_role == 400
        ok.append(guards)
        print(f"  download guards: url={bad_url} sha={bad_digest} role={bad_role} -> "
              f"{'OK' if guards else 'FAIL'}")

        # Deleting the folder first shows the endpoint creates it.
        shutil.rmtree(root / "models")
        status, document = call("POST", "/api/models", {"open": False})
        created = status == 200 and (root / "models").is_dir()
        ok.append(created)
        print(f"  create on demand: status={status} exists={(root / 'models').is_dir()} -> "
              f"{'OK' if created else 'FAIL'}")

        status, _ = call("GET", "/api/assets")
        ok.append(status == 200)
        print(f"  assets still served: {status} -> {'OK' if status == 200 else 'FAIL'}")

        # A mirror is the working default on this network — direct Hugging Face access is not —
        # and `HF_ENDPOINT` overrides it. Both halves are asserted, because the default is one
        # line in the source and a download that goes to the wrong host fails slowly.
        mirrored = document.get("hf_endpoint") == "https://hf-mirror.com"
        ok.append(mirrored)
        print(f"  downloads resolve to {document.get('hf_endpoint')} -> "
              f"{'OK' if mirrored else 'FAIL'}")

        override_root = Path(tempfile.mkdtemp(prefix="models_env_"))
        (override_root / "models" / "yolo").mkdir(parents=True)
        (override_root / "models" / "yolo" / "yolov8x.pt").write_bytes(YOLO)
        override = subprocess.Popen(
            [str(SERVER), "--port", str(PORT + 1), "--root", str(override_root)],
            env=dict(os.environ, HF_ENDPOINT="https://huggingface.co/"),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        resolved = None
        try:
            for _ in range(240):
                try:
                    with urllib.request.urlopen(
                            f"http://127.0.0.1:{PORT + 1}/api/models", timeout=1) as reply:
                        resolved = json.loads(reply.read()).get("hf_endpoint")
                    break
                except OSError:
                    time.sleep(0.25)
        finally:
            override.terminate()
            try:
                override.wait(timeout=20)
            except subprocess.TimeoutExpired:
                override.kill()
        followed = resolved == "https://huggingface.co"
        ok.append(followed)
        print(f"  HF_ENDPOINT is followed, trailing slash and all ({resolved}) -> "
              f"{'OK' if followed else 'FAIL'}")

        # The dialog itself: the page has to list every slot the runtime needs.
        import re
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            from check_workspace_cpp import browser, dump
        except Exception:  # noqa: BLE001 - the browser step is optional
            browser = dump = None
        executable = browser() if browser else None
        if executable is None:
            print("  dialog: no browser installed: skipped")
        else:
            dom = dump(executable, f"http://127.0.0.1:{PORT}/?selftest=models", 240)
            # `diag.js` records a handler that threw into the document this dump is read from.
            quiet = "js-errors" not in dom
            ok.append(quiet)
            print(f"  the page threw nothing -> {'OK' if quiet else 'FAIL'}")
            found = re.search(r"models-selftest: (ok|fail) rows=(\d+) warn=(\d+) "
                              r"buttons=(\d+)", dom)
            shown = (found is not None and found.group(1) == "ok"
                     and int(found.group(2)) > 0 and int(found.group(4)) >= 3)
            ok.append(shown)
            # The whole label: `host=`, `import=` and `remote=` are what diagnose a failure here,
            # and the verdict regex stops at `buttons=`.
            whole = re.search(r"models-selftest: [^<\"]*", dom)
            print(f"  dialog: {(whole.group(0) if whole else None) or 'no report'} -> "
                  f"{'OK' if shown else 'FAIL'}")

            # The dialog's Import button, driven the way an operator would: select
            # the slot, paste a path, press Import.
            staged_file = root / "dialog-import.pt"
            staged_file.write_bytes(b"dialog-imported" * 40)
            link = (f"http://127.0.0.1:{PORT}/?selftest=models&import="
                    f"{urllib.parse.quote(str(staged_file))}")
            second = dump(executable, link, 240)
            used = re.search(r"import=ok", second)
            copied = ((root / "models" / "yolo" / "yolov8x.pt").read_bytes()
                      == staged_file.read_bytes())
            dialog_import = bool(used) and copied
            ok.append(dialog_import)
            print(f"  dialog import: report={'ok' if used else 'no'} copied={copied} -> "
                  f"{'OK' if dialog_import else 'FAIL'}")

            # And its Download button: the link and the digest it must match.
            link = (f"http://127.0.0.1:{PORT}/?selftest=models&download="
                    f"{urllib.parse.quote(link_url)}&sha={good}")
            third = dump(executable, link, 240)
            fetched = re.search(r"remote=done", third)
            stored = ((root / "models" / "yolo" / "yolov8x.pt").read_bytes() == payload)
            dialog_download = bool(fetched) and stored
            ok.append(dialog_download)
            print(f"  dialog download: report={'done' if fetched else 'no'} stored={stored} -> "
                  f"{'OK' if dialog_download else 'FAIL'}")
            files.shutdown()
    finally:
        server.terminate()
        server.wait(timeout=10)

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
