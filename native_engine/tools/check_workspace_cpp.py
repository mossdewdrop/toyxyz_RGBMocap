"""Check the workspace page: layout, translations and timeline editing.

Generates a small BVH with the normal export chain, serves it from a throwaway
root and drives a headless browser: the page must show the original panels, the
language menu must translate them, and the built-in `selftest=timeline` must be
able to add, undo and redo a contact lock through real pointer events.

usage: check.cmd check_workspace_cpp.py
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

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_correct_flow_cpp import synthetic_prediction  # noqa: E402

SERVER = ROOT / "native_engine" / "build_gpu" / "Release" / "mocap_server.exe"
EXPORT = ROOT / "native_engine" / "build_gpu" / "Release" / "export_flow.exe"
PORT = 8876
BROWSERS = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
)


def browser() -> Path | None:
    for candidate in BROWSERS:
        if candidate.is_file():
            return candidate
    return None


def fixture(root: Path) -> Path:
    from mocap.models import BY_KEY

    shutil.copytree(ROOT / "web", root / "web")
    project = root / "projects" / "demo"
    project.mkdir(parents=True)
    work = Path(tempfile.mkdtemp(prefix="workspace_"))
    frames = 16
    np.savez(work / "flow_prediction.npz", **synthetic_prediction(
        np.random.default_rng(915), frames))
    (project / "project.json").write_text(json.dumps(
        {"frames": frames, "fps": 30.0, "width": 640, "height": 360,
         "pipeline": {"model": "flowhmr"}}), encoding="utf-8")
    (project / "people.json").write_text(json.dumps({
        "version": 1, "active": 1,
        "people": [{"id": 1, "name": "Person 1", "checked": True, "color": "#56b6a7",
                    "preview": "people/person_0001", "first": 0, "last": frames - 1}],
    }), encoding="utf-8")
    person = project / "people" / "person_0001"
    person.mkdir(parents=True)
    (person / "thumbnail.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    np.savez(person / "tracking.npz",
             boxes=np.tile(np.array([[10.0, 20.0, 110.0, 220.0]], np.float32), (frames, 1)),
             observed=np.ones(frames, bool), K=np.eye(3, dtype=np.float32))
    (project / "corrected_initial_correction.json").write_text(json.dumps({
        "version": 1, "stage": "corrected_initial", "frames": frames,
        "automatic_ranges": [[[0, 5]], [[6, 12]]],
    }), encoding="utf-8")
    result = subprocess.run(
        [str(EXPORT), "--model", str(BY_KEY["smplh"].path), "--prediction",
         str(work / "flow_prediction.npz"), "--out", str(project / "motion.bvh")],
        capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"export_flow failed: {result.stderr}")
    # A real clip, so the page's own upload path can be exercised.
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi",
                        "-i", "testsrc2=size=320x180:rate=30:duration=2",
                        "-pix_fmt", "yuv420p", "-c:v", "libx264", "-y",
                        str(project / "input.mp4")], capture_output=True, text=True)
    return project


def dump(executable: Path, url: str, limit: float = 120, budget: int = 14000) -> str:
    # A page that keeps painting under virtual time can leave Chrome waiting; the
    # wall clock is the only thing that ends it.
    #
    # `budget` is virtual milliseconds, and a polling wait spends it 150 ms at a time while the
    # page is idle, so a selftest that waits on a slow server stage needs more of it than a page
    # that draws once does — the assembly selftest bakes takes and adds a character, and its
    # 14 s of polling ran out while Blender was still importing.
    try:
        result = subprocess.run([str(executable), "--headless=new",
                                 "--enable-unsafe-swiftshader", "--disable-gpu",
                                 "--window-size=1440,900",
                                 f"--virtual-time-budget={budget}", "--dump-dom", url],
                                capture_output=True, text=True, timeout=limit)
    except subprocess.TimeoutExpired:
        return ""
    return result.stdout or ""


def main() -> int:
    executable = browser()
    if executable is None:
        print("  no browser installed: skipping")
        return 0
    root = Path(tempfile.mkdtemp(prefix="workspace_root_"))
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

        # A first headless launch on a cold profile can miss the budget; warm it.
        dump(executable, f"http://127.0.0.1:{PORT}/api/health")
        page = dump(executable, f"http://127.0.0.1:{PORT}/?project=demo&lang=en")
        layout = all(marker in page for marker in (
            'id="menubar"', 'id="panel-clip"', 'id="panel-viewport"', 'id="panel-timeline"',
            'id="sidebar"', 'id="timeline"', 'id="status"', 'id="people-list"'))
        ok.append(layout)
        print(f"  layout markers: {'OK' if layout else 'FAIL'}")

        # A handler that threw is recorded in the document by `diag.js`; the element exists only
        # when something failed.
        no_errors = "js-errors" not in page
        ok.append(no_errors)
        print(f"  the page threw nothing ({'clean' if no_errors else 'see #js-errors'}) -> "
              f"{'OK' if no_errors else 'FAIL'}")

        # The page swallows its own failed requests, so the server's log is the only place a
        # resource that stopped answering is visible. This fixture has no camera and no surface,
        # so exactly those two are expected; anything else is a request the page cannot survive.
        logs = sorted((root / "log").glob("mocap-*.log"))
        written = logs[-1].read_text(encoding="utf-8", errors="replace") if logs else ""
        refused = [line.split("] ", 1)[-1] for line in written.splitlines() if "-> 4" in line]
        unexpected = [line for line in refused
                      if "cameras.json" not in line and "motion_mesh.json" not in line]
        quiet = not unexpected
        ok.append(quiet)
        print(f"  every request the page made was answered ({len(refused)} expected 404s, "
              f"{len(unexpected)} unknown) -> {'OK' if quiet else 'FAIL'}")
        for line in unexpected[:5]:
            print(f"    {line}")

        disabled = page.count("disabled")
        notes = page.count("C++ engine") + page.count("not ported")
        honest = disabled > 0 and notes > 0
        ok.append(honest)
        print(f"  disabled controls: {disabled} · notes: {notes} -> "
              f"{'OK' if honest else 'FAIL'}")

        japanese = dump(executable, f"http://127.0.0.1:{PORT}/?lang=ja")
        chinese = dump(executable, f"http://127.0.0.1:{PORT}/?lang=zh")
        translated = ("ファイル" in japanese and "動画を開く" in japanese
                      and "文件" in chinese and "打开视频" in chinese
                      and "File" not in japanese.split("<body")[1][:2000])
        ok.append(translated)
        print(f"  translations: ja={'ファイル' in japanese} zh={'文件' in chinese} -> "
              f"{'OK' if translated else 'FAIL'}")

        edited = dump(executable, f"http://127.0.0.1:{PORT}/?project=demo&selftest=timeline")
        selftest_ok = "timeline-selftest: ok" in edited
        ok.append(selftest_ok)
        print(f"  timeline editing: {'OK' if selftest_ok else 'FAIL'}")

        uploaded = dump(executable, f"http://127.0.0.1:{PORT}/?project=demo&selftest=upload")
        upload_ok = "upload-selftest: ok" in uploaded
        ok.append(upload_ok)
        print(f"  uploading a dropped clip: {'OK' if upload_ok else 'FAIL'}")

        rendered = dump(executable, f"http://127.0.0.1:{PORT}/?project=demo&selftest=render")
        match = re.search(r"render-selftest: (\d+) lit pixels of (\d+)", rendered)
        render_ok = bool(match) and int(match.group(1)) > 0
        ok.append(render_ok)
        print(f"  viewport draws: {match.group(0) if match else 'no report'} -> "
              f"{'OK' if render_ok else 'FAIL'}")
        # Each viewport layer has to produce geometry: the floor overlays, the
        # octahedral bones and the soft shadows are easy to break silently.
        layers = re.search(r"flat=(\d+) bones=(\d+) shadow=(\d+) mesh=(\d+)", rendered)
        layers_ok = bool(layers) and int(layers.group(1)) > 0 and int(layers.group(2)) > 0             and int(layers.group(3)) > 0
        # This fixture has no exported surface, so the box avatar must stand in.
        avatar = re.search(r"avatar=(\d+)", rendered)
        avatar_ok = bool(avatar) and int(avatar.group(1)) >= 9
        layers_ok = layers_ok and avatar_ok
        ok.append(layers_ok)
        print(f"  viewport layers: {layers.group(0) if layers else 'no report'} "
              f"avatar={avatar.group(1) if avatar else '?'} -> "
              f"{'OK' if layers_ok else 'FAIL'}")

        # The export dialog retargets its file name, greys out the BVH-only profile
        # and opens the two Blender-only options for the project format.
        exported = dump(executable, f"http://127.0.0.1:{PORT}/?project=demo&selftest=export")
        export_report = re.search(r"export-selftest: (ok|fail) bvh=(\w+) fbx=(\w+) "
                                  r"blend=(\w+) blenderOff=(\w+) profileOff=(\w+) back=(\w+) "
                                  r"vmd=(\w+)/(\w+)",
                                  exported)
        export_ok = export_report is not None and export_report.group(1) == "ok"
        ok.append(export_ok)
        print(f"  export dialog: "
              f"{export_report.group(0) if export_report else 'no report'} -> "
              f"{'OK' if export_ok else 'FAIL'}")

        # Both panels have to be laid out on screen: the timeline once sat below
        # the fold because the page body was not a flex column.
        layout = re.search(r"timeline=(\d+)x(\d+) viewport=(\d+)x(\d+)", rendered)
        laid_out = bool(layout) and int(layout.group(1)) >= 100 and int(layout.group(2)) >= 300 \
            and int(layout.group(3)) >= 100 and int(layout.group(4)) >= 200
        ok.append(laid_out)
        print(f"  panels on screen: {layout.group(0) if layout else 'no report'} -> "
              f"{'OK' if laid_out else 'FAIL'}")

        # The viewport and transport controls have to survive being used: a
        # handler that throws leaves the panel dead without any visible error.
        used = dump(executable, f"http://127.0.0.1:{PORT}/?project=demo&selftest=interactions")
        interaction = re.search(r'interaction-selftest: (\w+) lit=(\d+) problems=([^<"]*)', used)
        interaction_ok = (bool(interaction) and interaction.group(1) == "ok"
                          and int(interaction.group(2)) > 0)
        ok.append(interaction_ok)
        print(f"  controls usable: "
              + (f"lit={interaction.group(2)} problems={interaction.group(3).strip()[:80]}"
                 if interaction else "no report")
              + f" -> {'OK' if interaction_ok else 'FAIL'}")

        standalone = dump(
            executable, f"http://127.0.0.1:{PORT}/viewer.html?project=demo&selftest=1")
        separate = re.search(r"selftest: (\d+) lit pixels of (\d+)", standalone)
        standalone_ok = bool(separate) and int(separate.group(1)) > 0
        ok.append(standalone_ok)
        print(f"  standalone preview: {separate.group(0) if separate else 'no report'} -> "
              f"{'OK' if standalone_ok else 'FAIL'}")

        record = root / "projects" / "demo" / "footlock_initial_state.json"
        saved = record.is_file() and json.loads(
            record.read_text(encoding="utf-8")).get("manual") is True
        ok.append(saved)
        print(f"  contact record written: {saved} -> {'OK' if saved else 'FAIL'}")

        # Every page this check drove, together: the fixture has no camera, no surface and no VMD
        # receipt, and the upload selftest makes a project that has neither tracking nor motion
        # yet. Those are the fixture; a fifth kind of refusal is a request the page cannot survive,
        # and the page will not say so itself.
        expected = ("cameras.json", "motion_mesh.json", "/vmd",
                    "selftest-upload/tracking.json", "selftest-upload/motion.bvh")
        logged = sorted((root / "log").glob("mocap-*.log"))
        written = logged[-1].read_text(encoding="utf-8", errors="replace") if logged else ""
        refused = [line.split("] ", 1)[-1] for line in written.splitlines() if "-> 4" in line]
        unknown = [line for line in refused if not any(mark in line for mark in expected)]
        quiet = not unknown
        ok.append(quiet)
        print(f"  every request every page made was answered ({len(refused)} are the fixture, "
              f"{len(unknown)} unknown) -> {'OK' if quiet else 'FAIL'}")

        # And the same question for the handlers: every page this check drove, not just the first.
        threw = [name for name, text in (("upload", uploaded), ("render", rendered),
                                         ("export", exported), ("interactions", used),
                                         ("viewer", standalone))
                 if "js-errors" in text]
        ok.append(not threw)
        print(f"  no page threw in its handlers ({', '.join(threw) or 'none'}) -> "
              f"{'OK' if not threw else 'FAIL'}")
        for line in unknown[:5]:
            print(f"    {line}")
    finally:
        server.terminate()
        server.wait(timeout=10)

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
