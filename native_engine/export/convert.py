"""Drive the model conversion chain: reference PyTorch -> ONNX -> installed graphs.

The exports themselves live in the reference tree (`torchref/native_engine/export`)
because they import the reference model code through `ROOT = parents[2]`. This
package owns the part that was missing: the order they run in, the flags the C++
engine needs, the native graph rewrites, the install layout and a contract check
of what the engine will actually load.

`torch/` here is a byte-identical snapshot of those export scripts plus
`sam_export_body_pieces.py`, which restores the one exporter the reference tree
lost (the body head pieces). `native_engine/proto/` holds the module wrappers
those exporters import (`mhr_torch`, `mhr_head_torch`, `sam_head_post`,
`sam_kp_update`, `sam_token_init`). `convert.py torch` copies both into the
reference tree first, so the two never drift.

    python3 native_engine/export/convert.py list
    python3 native_engine/export/convert.py torch      --tree ../torchref
    python3 native_engine/export/convert.py install    --tree ../torchref
    python3 native_engine/export/convert.py optimize
    python3 native_engine/export/convert.py verify

`all` runs every step in order. See docs/model-conversion.md for the guide.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[1]
SNAPSHOT = HERE / "torch"
PROTO = TREE / "native_engine" / "proto"
SAM_WEIGHT = "mhr/onnx::MatMul_3654"


@dataclass
class Stage:
    name: str
    script: str
    outputs: list[str]
    arguments: list[str] = field(default_factory=list)
    note: str = ""
    # Extra files the stage renames or derives once the script has run.
    post: str = ""


# Order matters: the hand front and token-init overrides come after the bulk hand
# export, fp16 comes before the merge, and the merge before the native rewrites.
STAGES: list[Stage] = [
    Stage("yolo", "export_yolo.py", ["onnx/yolov8x.onnx"],
          note="YOLOv8x detector, static batch 1"),
    Stage("osnet", "export_osnet.py", ["onnx/osnet_x0_25.onnx"],
          note="OSNet x0.25 person encoder, dynamic batch"),
    Stage("hamer", "hamer_export.py", ["onnx/hamer/hand_pose.onnx"],
          note="HaMeR hand-pose network"),
    Stage("vggt", "flow_export_vggt.py", ["onnx/flow/vggt_pose_enc.onnx"],
          ["--frames", "4"], "VGGT camera pose encoder"),
    Stage("vggt-mha", "flow_export_vggt_mha.py", ["onnx/flow/vggt_pose_enc_mha.onnx"],
          note="rewrites the inter-frame attention to fused MHA"),
    Stage("dit", "flow_export_dit.py", ["onnx/flow/denoise_step.onnx"],
          note="one FlowHMR denoiser step"),
    Stage("stats", "flow_export_stats.py", ["data/flow/decode_stats.npz"],
          note="decode statistics the C++ decoder needs"),
    Stage("sam-backbone", "sam_export_spike.py", ["onnx/sam/backbone.onnx"],
          note="SAM 3D Body ViT backbone, batch 1"),
    Stage("sam-mhr", "sam_export_mhr.py", ["onnx/sam/mhr_plain.onnx"],
          note="MHR body model",
          post="rename:mhr_plain_new.onnx:mhr_plain.onnx"),
    Stage("sam-layers", "sam_export_layers.py",
          ["onnx/sam/decoder_layer%d.onnx" % index for index in range(6)]
          + ["onnx/sam/decoder_norm.onnx"],
          note="body decoder stack"),
    Stage("sam-body-pieces", "sam_export_body_pieces.py",
          ["onnx/sam/head_front.onnx", "onnx/sam/head_tail.onnx",
           "onnx/sam/camera_project.onnx", "onnx/sam/keypoint_update.onnx",
           "onnx/sam/token_init.onnx", "onnx/sam/hand_box_head.onnx"],
          note="body head pieces + hand-box head (restored exporter)"),
    Stage("sam-hand", "sam_export_hand_dynamic.py",
          ["onnx/sam/hand_decoder_layer%d.onnx" % index for index in range(6)]
          + ["onnx/sam/hand_decoder_norm.onnx", "onnx/sam/hand_head_tail.onnx",
             "onnx/sam/hand_camera_project.onnx", "onnx/sam/hand_keypoint_update.onnx"],
          note="hand decoder stack, dynamic batch"),
    Stage("sam-hand-front", "sam_export_hand_front_pair.py", ["onnx/sam/hand_head_front.onnx"],
          ["--batch", "2"], "both hands in one head pass"),
    Stage("sam-hand-token", "sam_export_hand_token_init.py", ["onnx/sam/hand_token_init.onnx"],
          note="hand token initialisation"),
    Stage("sam-fp16", "sam_export_fp16.py",
          ["onnx/sam/backbone.onnx"] + ["onnx/sam/decoder_layer%d.onnx" % index for index in range(6)]
          + ["onnx/sam/hand_decoder_layer%d.onnx" % index for index in range(6)],
          ["--apply"], "fp16 backbone and decoder layers, io stays fp32"),
    Stage("sam-hand-backbone", "", ["onnx/sam/hand_backbone.onnx"],
          note="fp16 backbone pinned to the two-hand batch"),
    Stage("sam-merge", "", ["onnx/sam/body_loop.onnx", "onnx/sam/hand_loop.onnx"],
          note="unroll the 6-iteration decoder loop"),
    Stage("sam-constants", "sam_export_constants.py", ["data/sam/constants.bin"],
          note="initial poses, positional embeddings, hand token blocks"),
    Stage("sam-manifest", "sam_manifest.py", ["onnx/sam/manifest.json"],
          note="I/O contract of the SAM graphs"),
]

STAGE_BY_NAME = {stage.name: stage for stage in STAGES}

# Native rewrites applied after the merge, keyed by the installed graph.
TRIG_GRAPHS = ["sam/body_loop.onnx", "sam/hand_loop.onnx",
               "sam/head_front.onnx", "sam/hand_head_front.onnx"]
IF_GRAPHS = [("sam/backbone.onnx", None), ("sam/hand_backbone.onnx", None),
             ("hamer/hand_pose.onnx", "then")]
FP16_WEIGHT_GRAPHS = ["sam/body_loop.onnx", "sam/hand_loop.onnx"]

# What the engine binds, checked by `verify`. Names only: shapes carry symbolic
# batches in several graphs, so the contract is the interface, not the numbers.
CONTRACT = {
    "sam/backbone.onnx": (["images"], ["features"]),
    "sam/hand_backbone.onnx": (["images"], ["features"]),
    "sam/token_init.onnx": (["image_embeddings", "ray_cond", "keypoints", "condition_info"],
                            ["tokens", "augment", "image_features", "pose"]),
    "sam/hand_token_init.onnx": (["image_embeddings", "ray_cond", "condition_info"],
                                 ["tokens", "augment", "image_features", "pose"]),
    "sam/head_front.onnx": (["token", "init"], ["identity", "model_params", "expr"]),
    "sam/hand_head_front.onnx": (["token", "init"], ["identity", "model_params", "expr"]),
    "sam/mhr_plain.onnx": (["identity", "params", "expr"], ["verts", "skel"]),
    "sam/hand_head_tail.onnx": (["verts", "skel"], ["keypoints"]),
    "sam/hand_camera_project.onnx": (["pose_token", "prev_camera", "points_3d", "bbox_center",
                                      "bbox_size", "cam_int", "affine_trans", "crop_size"],
                                     ["cam_t", "kps2d", "depth", "kps2d_cropped"]),
    "sam/hand_keypoint_update.onnx": (["tokens", "augment", "image_feature", "kps2d_cropped",
                                       "kps2d_depth", "kps3d"],
                                      ["tokens_out", "augment_out"]),
    "sam/hand_box_head.onnx": (["tokens"], ["boxes"]),
    # The merged loops carry the iteration prefix merge_sam_graphs.py gives them;
    # the service reads them by index, so the names are only an audit trail.
    "sam/body_loop.onnx": (["tokens", "augment", "image_feature", "image_augment_feature", "init",
                            "prev_camera", "bbox_center", "bbox_size", "cam_int",
                            "affine_trans", "crop_size"],
                           ["it5/norm/token_out", "it5/tail/keypoints", "it5/camera/cam_t"]),
    "sam/hand_loop.onnx": (["tokens", "augment", "image_feature", "image_augment_feature", "init",
                            "prev_camera", "bbox_center", "bbox_size", "cam_int",
                            "affine_trans", "crop_size"],
                           ["it5/pose_token"]),
    "flow/vggt_pose_enc_mha.onnx": (["images"], ["pose_enc"]),
    "flow/denoise_step.onnx": (["x", "feature", "camera_R", "vtxt", "timesteps", "x_mask",
                                "ctxt_mask"], ["velocity"]),
    "hamer/hand_pose.onnx": (["image"], ["hand_pose"]),
    "yolov8x.onnx": (["images"], ["output0"]),
    "osnet_x0_25.onnx": (["input"], ["embedding"]),
}


def log(message: str) -> None:
    print(message, flush=True)


def python_for(tree: Path, explicit: str | None) -> str:
    """The interpreter that has torch and onnx.

    It is normally `<tree>/.venv`, but a tree that only holds the reference
    sources often keeps the venv one level up, so both are searched before
    falling back to the one on PATH.
    """
    if explicit:
        return explicit
    for root in (tree, tree.parent):
        for candidate in ("bin/python3", "bin/python", "Scripts/python.exe"):
            path = root / ".venv" / candidate
            if path.exists():
                return str(path)
    return "python3" if os.name != "nt" else "python"


def reference_export_dir(tree: Path) -> Path:
    return tree / "native_engine" / "export"


def reference_code_missing(tree: Path) -> bool:
    """Is there nowhere for the exporters to import `mocap` from?

    They do `sys.path.insert(0, ROOT)` and then `from mocap...`, so the reference
    implementation has to sit at `<tree>/mocap` or be on `PYTHONPATH`. Without it
    the run would die much later with an ImportError, after files had already
    been copied; this tree is the common mistake (it keeps `mocap/` under
    `_legacy_python/`, which is validation-only).
    """
    if (tree / "mocap").is_dir():
        return False
    for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep):
        if entry and (Path(entry) / "mocap").is_dir():
            return False
    return True


def sync_snapshot(tree: Path) -> int:
    """Copy the versioned export scripts and proto wrappers into the tree.

    Both `native_engine/export` and `native_engine/proto` are created when the
    reference tree does not have them yet. The exporters resolve
    `ROOT = parents[2]`, so they have to run from `<tree>/native_engine/export/`
    and this copy is what puts them there.
    """
    if reference_code_missing(tree):
        raise SystemExit(
            "%s has no mocap/ and no PYTHONPATH entry provides one, so the "
            "exporters have nothing to import. Point --tree at the checkout "
            "that holds the Python reference implementation (this repository "
            "keeps its copy under _legacy_python/, which is validation-only)."
            % tree)
    copied = 0
    for source, name in ((SNAPSHOT, "export"), (PROTO, "proto")):
        target = tree / "native_engine" / name
        target.mkdir(parents=True, exist_ok=True)
        fresh = 0
        for script in sorted(source.glob("*.py")):
            destination = target / script.name
            if destination.exists() and destination.read_bytes() == script.read_bytes():
                continue
            shutil.copy2(script, destination)
            fresh += 1
        copied += fresh
        log("synced %d file(s) into %s" % (fresh, target))
    return copied


def stage_environment() -> dict[str, str]:
    """The exports run in the project venv, not the pinned Windows runtime.

    `mocap.runtime_registry` validates an interpreter path and an exact patch
    version for each profile; the exports say so explicitly and skip that check.
    """
    environment = dict(os.environ)
    environment.setdefault("RGB_MOCAP_SKIP_RUNTIME_CHECK", "1")
    return environment


def run_script(tree: Path, python: str, script: str, arguments: list[str], dry_run: bool) -> int:
    command = [python, str(reference_export_dir(tree) / script)] + arguments
    log("  $ " + " ".join(command[1:]))
    if dry_run:
        return 0
    finished = subprocess.run(command, cwd=str(reference_export_dir(tree)),
                              env=stage_environment())
    return finished.returncode


def rename_after(tree: Path, stage: Stage) -> None:
    if not stage.post.startswith("rename:"):
        return
    _, source, target = stage.post.split(":")
    folder = tree / "native_engine" / "onnx"
    for root in {folder, folder / Path(stage.outputs[0]).parent}:
        candidate = root / source
        if candidate.exists():
            candidate.replace(root / target)
            log("  renamed %s -> %s" % (source, target))
            return


def command_torch(arguments: argparse.Namespace) -> int:
    tree = Path(arguments.tree).resolve()
    python = python_for(tree, arguments.python)
    sync_snapshot(tree)
    selected = select(arguments, [stage.name for stage in STAGES])
    # Several stages overwrite a file an earlier stage wrote (the fp16 conversion,
    # the two-hand front and token-init overrides), so progress is tracked with a
    # stamp per stage instead of by looking at the outputs.
    stamps = tree / "native_engine" / "onnx" / ".stages"
    for name in selected:
        stage = STAGE_BY_NAME[name]
        stamp = stamps / name
        if not arguments.force and stamp.exists():
            log("%-18s up to date" % name)
            continue
        log("%-18s %s" % (name, stage.note or stage.script))
        # A stage with no script is a derived artifact, handled below.
        if stage.script:
            code = run_script(tree, python, stage.script, stage.arguments, arguments.dry_run)
        else:
            code = run_derived(tree, python, name, arguments.dry_run)
        if code:
            log("stage %s failed with exit %d" % (name, code))
            return code
        if stage.script:
            rename_after(tree, stage)
        if arguments.dry_run:
            continue
        missing = [str(item) for item in
                   (artifact_path(tree, relative) for relative in stage.outputs)
                   if not item.exists()]
        if missing:
            log("stage %s did not write %s" % (name, ", ".join(missing)))
            return 1
        stamps.mkdir(parents=True, exist_ok=True)
        stamp.touch()
    return 0


def artifact_path(tree: Path, relative: str) -> Path:
    """Stage outputs are all relative to the reference tree's native_engine/."""
    return tree / "native_engine" / relative


def run_derived(tree: Path, python: str, name: str, dry_run: bool) -> int:
    """The two artifacts no reference script writes."""
    if dry_run:
        log("  (derive) %s" % name)
        return 0
    if name == "sam-hand-backbone":
        return derive_hand_backbone(tree)
    if name == "sam-merge":
        return merge_loops(tree, python)
    log("no handler for %s" % name)
    return 1


def derive_hand_backbone(tree: Path) -> int:
    """Pin the fp16 backbone to two images: the hand crops run as a pair.

    The ViT is batch-agnostic, so the two-hand backbone is the one-hand graph with
    the batch dimension fixed. `onnx.load` inlines any external weights, and the
    save keeps the result self-contained (one .onnx, no .data) like the original.
    """
    import onnx

    sam = tree / "native_engine" / "onnx" / "sam"
    model = onnx.load(str(sam / "backbone.onnx"))
    graph = model.graph

    def pin(dimension) -> None:
        if dimension.dim_param:
            dimension.ClearField("dim_param")
            dimension.dim_value = 2
        elif dimension.dim_value in (0, 1):
            dimension.dim_value = 2
        elif dimension.dim_value != 2:
            raise SystemExit("hand_backbone: unexpected batch %d" % dimension.dim_value)

    dimensions = graph.input[0].type.tensor_type.shape.dim
    if not dimensions:
        raise SystemExit("hand_backbone: backbone input has no shape")
    pin(dimensions[0])
    for value in graph.output:
        shape = value.type.tensor_type.shape.dim
        if len(shape):
            pin(shape[0])
    onnx.save_model(model, str(sam / "hand_backbone.onnx"))
    log("  wrote hand_backbone.onnx (batch 2)")
    return 0


def merge_loops(tree: Path, python: str) -> int:
    sam = tree / "native_engine" / "onnx" / "sam"
    tool = TREE / "native_engine" / "tools" / "merge_sam_graphs.py"
    for arguments in (["--out", "body_loop.onnx"],
                      ["--hand", "--out", "hand_loop.onnx", "--iterations", "6"]):
        code = subprocess.run([python, str(tool), str(sam)] + arguments).returncode
        if code:
            return code
    return 0


def select(arguments: argparse.Namespace, names: list[str]) -> list[str]:
    chosen = list(names)
    if arguments.only:
        wanted = {name.strip() for name in arguments.only.split(",") if name.strip()}
        unknown = wanted - set(names)
        if unknown:
            raise SystemExit("unknown stage(s): %s" % ", ".join(sorted(unknown)))
        chosen = [name for name in chosen if name in wanted]
    if arguments.skip:
        unwanted = {name.strip() for name in arguments.skip.split(",") if name.strip()}
        chosen = [name for name in chosen if name not in unwanted]
    return chosen


def command_install(arguments: argparse.Namespace) -> int:
    """Copy the reference tree's exports into the installation's models/ tree."""
    tree = Path(arguments.tree).resolve()
    source = tree / "native_engine" / "onnx"
    if not source.is_dir():
        raise SystemExit("nothing to install: %s does not exist" % source)
    models = Path(arguments.models).resolve()
    data = Path(arguments.data).resolve()
    mapping = [
        (source / "yolov8x.onnx", models / "graphs" / "yolov8x.onnx"),
        (source / "osnet_x0_25.onnx", models / "graphs" / "osnet_x0_25.onnx"),
        (source / "hamer", models / "graphs" / "hamer"),
        (source / "flow", models / "graphs" / "flow"),
        (source / "sam", models / "graphs" / "sam"),
        (tree / "native_engine" / "data" / "sam", data / "sam"),
        (tree / "native_engine" / "data" / "flow", data / "flow"),
    ]
    copied = 0
    for origin, destination in mapping:
        if not origin.exists():
            log("skip (missing): %s" % origin)
            continue
        if origin.is_dir():
            for item in sorted(origin.iterdir()):
                if item.name.endswith(".json") or item.suffix in (".onnx", ".data", ".npz",
                                                                  ".bin"):
                    destination.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, destination / item.name)
                    copied += 1
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origin, destination)
            copied += 1
        log("installed %s -> %s" % (origin.name, destination))
    if arguments.dry_run:
        return 0
    log("copied %d file(s)" % copied)
    return 0


def command_optimize(arguments: argparse.Namespace) -> int:
    """Apply the native graph rewrites to the installed models."""
    import onnx

    from onnx import TensorProto

    models = Path(arguments.models).resolve()
    tools = TREE / "native_engine" / "tools"
    # The rewrites need the `onnx` package, which lives in the reference venv.
    python = (python_for(Path(arguments.tree).resolve(), arguments.python)
              if arguments.tree else sys.executable)

    def run(script: str, paths: list[str], extra: list[str] | None = None) -> int:
        command = [python, str(tools / script)] + (extra or []) + paths
        log("  $ %s %s" % (script, " ".join((extra or []) + paths)))
        if arguments.dry_run:
            return 0
        return subprocess.run(command).returncode

    graphs = models / "graphs"
    for relative in TRIG_GRAPHS:
        path = graphs / relative
        if not path.exists():
            log("skip (missing): %s" % relative)
            continue
        if count_ops(path, "Atan") == 0:
            log("%-28s already free of Atan" % relative)
            continue
        if run("rewrite_trig.py", [str(path)]):
            return 1

    for relative, assume in IF_GRAPHS:
        path = graphs / relative
        if not path.exists():
            log("skip (missing): %s" % relative)
            continue
        if count_ops(path, "If") == 0:
            log("%-28s already free of If" % relative)
            continue
        extra = ["--assume", assume] if assume else []
        if run("resolve_if.py", [str(path)], extra):
            return 1

    for relative in FP16_WEIGHT_GRAPHS:
        path = graphs / relative
        if not path.exists():
            log("skip (missing): %s" % relative)
            continue
        model = onnx.load(str(path), load_external_data=False)
        weight = next((item for item in model.graph.initializer if item.name == SAM_WEIGHT), None)
        if weight is None:
            log("%-28s has no %s; nothing to halve" % (relative, SAM_WEIGHT))
            continue
        if weight.data_type == TensorProto.FLOAT16:
            log("%-28s big weight already fp16" % relative)
            continue
        if run("half_matmul.py", [str(path), SAM_WEIGHT]):
            return 1
    return 0


def count_ops(path: Path, op: str) -> int:
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    return sum(1 for node in model.graph.node if node.op_type == op)


def command_verify(arguments: argparse.Namespace) -> int:
    """Check every graph the engine loads against the interface it binds."""
    import onnx

    models = Path(arguments.models).resolve()
    graphs = models / "graphs"
    failures = []
    rows = []
    for relative, (expected_inputs, expected_outputs) in sorted(CONTRACT.items()):
        path = graphs / relative
        if not path.exists():
            failures.append("%s: missing" % relative)
            continue
        model = onnx.load(str(path), load_external_data=False)
        graph = model.graph
        names_in = [item.name for item in graph.input]
        names_out = [item.name for item in graph.output]
        issues = []
        if names_in != expected_inputs:
            issues.append("inputs %s != %s" % (names_in, expected_inputs))
        if names_out != expected_outputs:
            issues.append("outputs %s != %s" % (names_out, expected_outputs))
        atan = sum(1 for node in graph.node if node.op_type == "Atan")
        branches = sum(1 for node in graph.node if node.op_type == "If")
        half = sum(1 for item in graph.initializer
                   if item.data_type == onnx.TensorProto.FLOAT16)
        rows.append((relative, len(graph.node), atan, branches, half, issues))
        if issues:
            failures.append("%s: %s" % (relative, "; ".join(issues)))
    log("%-32s %7s %5s %4s %6s" % ("graph", "nodes", "atan", "if", "fp16"))
    for relative, nodes, atan, branches, half, issues in rows:
        log("%-32s %7d %5d %4d %6d%s" % (relative, nodes, atan, branches, half,
                                         "  <-- " + "; ".join(issues) if issues else ""))
    # The graphs below must be free of the control flow and CPU-only ops the
    # native rewrites remove; anything left means a rewrite did not run.
    for relative in ("sam/body_loop.onnx", "sam/hand_loop.onnx", "sam/head_front.onnx",
                     "sam/hand_head_front.onnx", "sam/backbone.onnx", "sam/hand_backbone.onnx",
                     "hamer/hand_pose.onnx"):
        path = graphs / relative
        if not path.exists():
            continue
        if count_ops(path, "Atan"):
            failures.append("%s: still has Atan nodes (rewrite_trig not applied)" % relative)
        if count_ops(path, "If"):
            failures.append("%s: still has If nodes (resolve_if not applied)" % relative)
    log("")
    if failures:
        for failure in failures:
            log("FAIL " + failure)
        return 1
    log("all %d graphs match the engine's contract" % len(rows))
    return 0


def command_list(arguments: argparse.Namespace) -> int:
    log("%-18s %-34s %s" % ("stage", "script", "writes"))
    for stage in STAGES:
        log("%-18s %-34s %s" % (stage.name, stage.script or "(derived)",
                                ", ".join(stage.outputs)))
    log("")
    log("native rewrites: rewrite_trig on %d graphs, resolve_if on %d, half_matmul on %d"
        % (len(TRIG_GRAPHS), len(IF_GRAPHS), len(FP16_WEIGHT_GRAPHS)))
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command",
                        choices=["list", "torch", "install", "optimize", "verify", "all"])
    parser.add_argument("--tree", default=os.environ.get("RGB_MOCAP_TORCHREF", ""),
                        help="reference (torch) tree; default ../torchref or RGB_MOCAP_TORCHREF")
    parser.add_argument("--python", default=None, help="interpreter inside the reference tree")
    parser.add_argument("--models", default=str(TREE / "models"), help="installation models/")
    parser.add_argument("--data", default=str(TREE / "data"), help="installation data/")
    parser.add_argument("--only", default="", help="comma-separated stages to run")
    parser.add_argument("--skip", default="", help="comma-separated stages to skip")
    parser.add_argument("--force", action="store_true", help="re-run stages whose outputs exist")
    parser.add_argument("--dry-run", action="store_true", help="print the plan only")
    arguments = parser.parse_args(argv)

    if not arguments.tree:
        for candidate in (TREE.parent / "torchref", TREE / "torchref"):
            if candidate.is_dir():
                arguments.tree = str(candidate)
                break
    if arguments.command in ("all", "torch", "install") and not arguments.tree:
        raise SystemExit("no reference tree: pass --tree or set RGB_MOCAP_TORCHREF")

    handlers = {
        "list": command_list,
        "torch": command_torch,
        "install": command_install,
        "optimize": command_optimize,
        "verify": command_verify,
    }
    if arguments.command == "all":
        for name in ("torch", "install", "optimize", "verify"):
            log("== " + name)
            code = handlers[name](arguments)
            if code:
                return code
        return 0
    return handlers[arguments.command](arguments)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
