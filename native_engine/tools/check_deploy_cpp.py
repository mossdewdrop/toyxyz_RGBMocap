"""Check the install lists against what the server actually launches.

The job chain spawns its stages by name from the application's `engine/` folder,
so a target missing from `ENGINE_TARGETS` only shows up as a runtime failure on a
clean install. This compares the three lists: the CMake targets, the targets the
install step lays out, and the executables the server references.

usage: python native_engine/tools/check_deploy_cpp.py
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from runtime_names import exe

ROOT = Path(__file__).resolve().parents[2]
CMAKE = ROOT / "native_engine" / "CMakeLists.txt"
SERVER = ROOT / "native_engine" / "src" / "server.cpp"
DIST = ROOT / "dist" / "engine"


def block(text: str, name: str) -> set[str]:
    """The bare names inside `set(<name> ... )`."""
    match = re.search(rf"^set\({name}\b(.*?)\)", text, re.S | re.M)
    if match is None:
        raise SystemExit(f"CMakeLists.txt has no set({name} ...)")
    return {word for word in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", match.group(1))}


def targets() -> set[str]:
    text = CMAKE.read_text(encoding="utf-8")
    names = set(re.findall(r"add_executable\(([A-Za-z0-9_]+)", text))
    names |= set(re.findall(r"add_ort_target\(([A-Za-z0-9_]+)", text))
    return names


def installed() -> set[str]:
    text = CMAKE.read_text(encoding="utf-8")
    return block(text, "ENGINE_TARGETS") | block(text, "DEV_TARGETS")


def launched() -> set[str]:
    text = SERVER.read_text(encoding="utf-8")
    # The server names its stages through `platform::exe("name")`, which adds the
    # extension for the platform; matching only a literal `"name.exe"` found nothing and
    # left both comparisons below vacuous (`launched=0`, and "none" either way).
    names = set(re.findall(r'platform::exe\("([A-Za-z0-9_]+)"\)', text))
    names |= set(re.findall(r'"([A-Za-z0-9_]+)\.exe"', text))
    return names


def main() -> int:
    built, laid_out, spawned = targets(), installed(), launched()
    print(f"  targets={len(built)} installed={len(laid_out)} launched={len(spawned)}")

    missing_install = sorted(spawned - laid_out)
    print(f"  launched but not installed: {missing_install or 'none'}")

    unknown = sorted(laid_out - built)
    print(f"  installed without a build target: {unknown or 'none'}")

    absent: list[str] = []
    if DIST.is_dir():
        absent = sorted(name for name in laid_out
                        if not (DIST / exe(name)).is_file())
        print(f"  installed but absent from dist/engine: {absent or 'none'}")
    else:
        print("  dist/ not built yet: skipping the install check")

    # The page is served straight from `dist/web`, so a source change that was not
    # reinstalled ships an old UI with new binaries. Compare the trees instead of
    # trusting the install step to have run.
    web_source = ROOT / "web"
    web_installed = ROOT / "dist" / "web"
    web_ok = True
    if web_installed.is_dir():
        stale: list[str] = []
        for path in sorted(web_source.rglob("*")):
            if not path.is_file():
                continue
            target = web_installed / path.relative_to(web_source)
            if not target.is_file() or target.read_bytes() != path.read_bytes():
                stale.append(str(path.relative_to(web_source)))
        extra = sorted(str(path.relative_to(web_installed))
                       for path in web_installed.rglob("*")
                       if path.is_file() and
                       not (web_source / path.relative_to(web_installed)).is_file())
        web_ok = not stale and not extra
        detail = f"stale={stale[:3]}" if stale else (f"extra={extra[:3]}" if extra else "in sync")
        print(f"  installed web: {detail} -> {'OK' if web_ok else 'FAIL'}")
    else:
        print("  dist/web not installed yet: skipping")

    launcher_ok = True
    launcher = ROOT / "dist" / ("RGBMoCap.cmd" if os.name == "nt" else "RGBMoCap.sh")
    server = ROOT / "dist" / "bin" / exe("mocap_server")
    if launcher.is_file() and server.is_file():
        # The launcher has to resolve bin/ from its own folder and pass arguments
        # through; `--correction-args` prints them and exits.
        project = Path(tempfile.mkdtemp(prefix="launch_")) / "demo"
        project.mkdir(parents=True)
        (project / "project.json").write_text('{"frames": 12, "fps": 30.0}', encoding="utf-8")
        command = ([str(launcher)] if os.name != "nt"
                   else ["cmd", "/c", str(launcher)])
        result = subprocess.run(command + ["--correction-args", str(project)],
                                capture_output=True, text=True)
        launcher_ok = result.returncode == 0 and "--preset normal" in (result.stdout or "")
        print(f"  launcher: rc={result.returncode} -> {'OK' if launcher_ok else 'FAIL'}")
    elif launcher.exists() or server.exists():
        launcher_ok = False
        print("  launcher: incomplete install -> FAIL")
    else:
        print("  launcher not installed yet: skipping")

    # The handover claims every shipped binary is byte-identical to `build_gpu/Release`. A copy
    # that stopped matching is a rebuild that was never reinstalled: the suite would then test the
    # fresh build while a user runs the old one, which is the worst of both.
    build = ROOT / "native_engine" / "build_gpu" / "Release"
    binaries_ok = True
    if (ROOT / "dist").is_dir() and build.is_dir():
        stale_binaries: list[str] = []
        for folder in (ROOT / "dist" / "engine", ROOT / "dist" / "bin"):
            if not folder.is_dir():
                stale_binaries.append(f"{folder.name} is missing")
                continue
            for name in sorted(laid_out | {"mocap_server"}):
                shipped = folder / exe(name)
                if not shipped.is_file():
                    continue
                built = build / exe(name)
                if not built.is_file():
                    stale_binaries.append(f"{folder.name}/{shipped.name}: not in the build")
                # `cmake --install` rewrites the RPATH into the installed copy on Linux, which
                # changes the bytes and not the size; Windows has no RPATH, so there the copy
                # really is byte-identical.
                elif (shipped.read_bytes() != built.read_bytes() if os.name == "nt"
                      else shipped.stat().st_size != built.stat().st_size):
                    stale_binaries.append(f"{folder.name}/{shipped.name}: differs")
        binaries_ok = not stale_binaries
        detail = "; ".join(stale_binaries[:3]) if stale_binaries else "identical"
        print(f"  shipped binaries match the build: {detail} -> "
              f"{'OK' if binaries_ok else 'FAIL'}")
    else:
        print("  dist/ or the build is absent: skipping the binary comparison")

    ok = (not missing_install and not unknown and not absent and launcher_ok and web_ok
          and binaries_ok)
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
