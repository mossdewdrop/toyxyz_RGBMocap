"""Check the translation tables: every locale covers the English dictionary.

Static check: no browser needed. It compares the key set of each
`web/lang/<code>.js` with `web/lang/en.js`, and verifies that every
`data-i18n*` key used by the pages exists in the English dictionary.

usage: check.cmd check_i18n_cpp.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LANG = ROOT / "web" / "lang"
PAGES = [ROOT / "web" / "index.html", ROOT / "web" / "viewer.html"]
EXPECTED = ["en", "zh", "ja", "ko", "it", "de", "fr", "es"]


def keys_of(path: Path) -> set[str]:
    text = path.read_text(encoding="utf-8")
    return set(re.findall(r'"([a-zA-Z0-9_.]+)"\s*:', text))


def page_keys() -> set[str]:
    used: set[str] = set()
    for page in PAGES:
        if not page.is_file():
            continue
        text = page.read_text(encoding="utf-8")
        used |= set(re.findall(r'data-i18n(?:-title|-placeholder|-note)?="([^"]+)"', text))
    return used


def main() -> int:
    base = keys_of(LANG / "en.js")
    ok = []
    print(f"  english keys: {len(base)}")

    missing_files = [code for code in EXPECTED if not (LANG / f"{code}.js").is_file()]
    ok.append(not missing_files)
    print(f"  locale files: {'missing ' + str(missing_files) if missing_files else 'all present'}")

    for code in EXPECTED:
        path = LANG / f"{code}.js"
        if not path.is_file():
            continue
        keys = keys_of(path)
        missing = sorted(base - keys)
        extra = sorted(keys - base)
        good = not missing and not extra
        ok.append(good)
        note = ""
        if missing:
            note += f" missing={missing[:4]}{'…' if len(missing) > 4 else ''}"
        if extra:
            note += f" extra={extra[:4]}{'…' if len(extra) > 4 else ''}"
        print(f"  {code}: {len(keys)} keys{note} -> {'OK' if good else 'FAIL'}")

    used = page_keys()
    unknown = sorted(used - base)
    ok.append(not unknown)
    print(f"  page keys: {len(used)} used, unknown={unknown or 'none'} -> "
          f"{'OK' if not unknown else 'FAIL'}")

    # The dynamic keys the JavaScript asks for must exist too.
    dynamic: set[str] = set()
    for script in (ROOT / "web").glob("*.js"):
        text = script.read_text(encoding="utf-8")
        dynamic |= set(re.findall(r't\("([a-zA-Z0-9_.]+)"', text))
        dynamic |= set(re.findall(r'"([a-z]+\.[a-zA-Z0-9_.]+)"', text))
    dynamic = {key for key in dynamic if key.split(".")[0] in {
        "menu", "header", "movie", "people", "viewport", "timeline", "sidebar", "footer",
        "dialog", "note", "message"}}
    unknown_dynamic = sorted(dynamic - base)
    ok.append(not unknown_dynamic)
    print(f"  script keys: {len(dynamic)} used, unknown={unknown_dynamic or 'none'} -> "
          f"{'OK' if not unknown_dynamic else 'FAIL'}")

    print("OK" if all(ok) else "FAIL")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
