"""Names a check has to give things the server looks up by name.

Three of these are platform-shaped and would otherwise make a check read as a failure on Linux:

  * stage executables. The server spawns them through `platform::exe()`, which appends `.exe` on
    Windows and nothing elsewhere, so a check that builds a temporary `native_engine/gpu_run` or
    `engine` directory has to put its stub under that name — a stub called `people_stage.exe` is
    simply not found on Linux and the job fails before it starts.
  * the trees the server expects beside its root (`models`, `data`, `web`, `engine`). The checks
    point a fresh root at the repository's own copies: a junction on Windows (which, unlike a
    symlink, needs no privilege) and a directory symlink elsewhere.
  * the browser the page checks drive. Its candidate list was Windows-only, so every check that
    reads the DOM reported "no browser installed" on Linux; the family is also narrower than
    "a browser", because the dumps need Chromium's `--dump-dom`.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
from pathlib import Path


def pick_port(preferred: int) -> int:
    """`preferred` when it can be bound, else a free port.

    Windows reserves whole ranges of TCP ports for Hyper-V/WSL and moves them at
    reboot (8823-8922 on the development machine on 2026-12-03), and a server asked
    to listen inside one says "cannot listen" and exits — the check then reports a
    connection refused that reads as a server defect. Binding port 0 asks the stack
    for a port nothing else holds.
    """
    for candidate in (preferred, 0):
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", candidate))
            except OSError:
                continue
            return int(probe.getsockname()[1])
    raise SystemExit("no port to listen on")


def exe(name: str) -> str:
    """The file name the server looks for when it runs the stage `name`."""
    return name + ".exe" if os.name == "nt" else name


def link_tree(target: Path | str, link: Path | str) -> bool:
    """Points the directory `link` at `target`; False when it could not be made."""
    target, link = Path(target), Path(link)
    if os.name == "nt":
        result = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                                capture_output=True, text=True)
        return result.returncode == 0
    try:
        link.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(target, link, target_is_directory=True)
    except OSError:
        return False
    return True


# Chromium only: the DOM dumps ask for `--headless --dump-dom`, which Firefox does not have.
WINDOWS_BROWSERS = (
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
)
POSIX_BROWSERS = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser",
                  "chrome-headless-shell")


def browser() -> Path | None:
    """A Chromium-family executable the page can be dumped from, or None.

    `RGB_MOCAP_BROWSER` wins, so a machine that keeps one somewhere else — a Chrome-for-Testing
    download, a per-user install — can run the page checks without editing them.
    """
    override = os.environ.get("RGB_MOCAP_BROWSER")
    if override:
        path = Path(override)
        return path if path.is_file() else None
    for candidate in WINDOWS_BROWSERS:
        if candidate.is_file():
            return candidate
    for name in POSIX_BROWSERS:
        found = shutil.which(name)
        if found:
            return Path(found)
    return None

