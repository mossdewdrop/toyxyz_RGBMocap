"""Consolidate a torch-exported ONNX model into one file plus one external data file.

Layout: native_engine/onnx/<name>/<name>.onnx (split weights may sit beside it).
"""
import sys
from pathlib import Path

import onnx

OUT = Path(__file__).resolve().parents[1] / "onnx"


def consolidate(name: str) -> None:
    # `name` may name a subfolder, e.g. "hamer/hand_pose".
    folder = OUT / name
    if "/" in name:
        parent, name = name.rsplit("/", 1)
        folder = OUT / parent
    path = folder / (name + ".onnx")
    if not path.exists():
        path = OUT / (name + ".onnx")
        folder = OUT
    model = onnx.load(str(path))
    data_name = name + ".data"
    # save_model appends to an existing data file, which would keep the previous
    # export and double the file size.
    (folder / data_name).unlink(missing_ok=True)
    onnx.save_model(model, str(path), save_as_external_data=True,
                    all_tensors_to_one_file=True, location=data_name, size_threshold=1024,
                    convert_attribute=False)
    keep = {path.name, data_name}
    for item in folder.iterdir():
        if item.is_file() and item.name not in keep:
            item.unlink()
    size = (folder / data_name).stat().st_size / 1e6 if (folder / data_name).exists() else 0
    print("%s -> %s.onnx %.1f MB + %s %.1f MB" % (name, name, path.stat().st_size / 1e6, data_name, size))


if __name__ == "__main__":
    for model_name in sys.argv[1:]:
        consolidate(model_name)
