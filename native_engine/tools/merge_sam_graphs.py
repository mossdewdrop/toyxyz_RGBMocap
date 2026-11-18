"""Unroll the SAM 3D Body decoder loop into one ONNX graph.

The service runs the body decoder as a Python-side loop: six iterations of
(layer, norm, head_front, mhr, head_tail, camera_project) plus a keypoint_update
between them. That is 41 separate `session.Run` calls per frame, each with its own
launch and host/device copies, and the image embedding is re-uploaded every time.

The loop has a feedback edge, so it cannot be expressed as a plain chain of the
exported graphs; ONNX `Loop`/`If` is what the abandoned `body_decoder.onnx` tried
and it does not load. Unrolling instead copies each iteration's nodes with their
own tensor names — straight-line, no control flow — and shares every initializer
by name, so the 676 MB body model is still stored once.

usage: merge_sam_graphs.py <sam model dir> [--out body_loop.onnx]
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def load(folder: Path, name: str) -> onnx.ModelProto:
    return onnx.load(str(folder / name), load_external_data=True)


class Builder:
    """Collects nodes and initializers for the merged graph."""

    def __init__(self) -> None:
        self.nodes: list[onnx.NodeProto] = []
        self.initializers: dict[str, onnx.TensorProto] = {}
        self.inputs: list[onnx.ValueInfoProto] = []
        self.outputs: list[onnx.ValueInfoProto] = []

    def add_model(self, weights: str, prefix: str, model: onnx.ModelProto,
                  external: dict[str, str]) -> None:
        """Copy one model's nodes under `prefix`, its weights under `weights`.

        `external` maps the model's graph inputs to tensors that already exist in
        the merged graph. Weights are namespaced per *model*, not per iteration:
        every decoder layer exports the same initializer names (`module.ln_pe_1.
        weight`, ...), so sharing by bare name would quietly give all six layers
        the first layer's weights, while the same model reused across iterations
        must still be stored once.
        """
        initializer_names = {initializer.name for initializer in model.graph.initializer}
        for initializer in model.graph.initializer:
            renamed = copy.deepcopy(initializer)
            renamed.name = weights + "/" + initializer.name
            self.initializers.setdefault(renamed.name, renamed)

        def mapped(name: str) -> str:
            if not name:
                return ""
            if name in external:
                return external[name]
            if name in initializer_names:
                return weights + "/" + name
            return prefix + "/" + name

        for node in model.graph.node:
            copy_node = copy.deepcopy(node)
            copy_node.input[:] = [mapped(name) for name in node.input]
            copy_node.output[:] = [prefix + "/" + name for name in node.output]
            if node.name:
                copy_node.name = prefix + "/" + node.name
            self.nodes.append(copy_node)

    def add_node(self, op: str, inputs: list[str], outputs: list[str], **attributes) -> None:
        self.nodes.append(helper.make_node(op, inputs, outputs, **attributes))

    def constant(self, name: str, array) -> str:
        self.initializers[name] = numpy_helper.from_array(array, name)
        return name

    def _value_info(self, name: str, shape: list[int]) -> onnx.ValueInfoProto:
        # The first dimension is symbolic: the loops are batch-flat on this card, so
        # one graph serves one frame or a batch of them.
        value = helper.make_tensor_value_info(name, TensorProto.FLOAT, None)
        for index, dim in enumerate(shape):
            entry = value.type.tensor_type.shape.dim.add()
            if index == 0:
                entry.dim_param = "batch"
            else:
                entry.dim_value = dim
        return value

    def input(self, name: str, shape: list[int]) -> None:
        self.inputs.append(self._value_info(name, shape))

    def output(self, name: str, shape: list[int]) -> None:
        self.outputs.append(self._value_info(name, shape))

    def save(self, path: Path) -> None:
        graph = helper.make_graph(self.nodes, "sam_body_loop", self.inputs, self.outputs,
                                  list(self.initializers.values()))
        model = helper.make_model(graph, producer_name="mocap-merge",
                                  opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 8
        onnx.checker.check_model(model, full_check=False)
        # The weights travel next to the graph, like every other model here.
        onnx.save_model(model, str(path), save_as_external_data=True,
                        all_tensors_to_one_file=True, location=path.stem + ".data",
                        size_threshold=1024)
        print(f"wrote {path} ({path.stat().st_size / 1048576:.1f} MB) and "
              f"{path.stem}.data")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", default="body_loop.onnx")
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--hand", action="store_true",
                        help="merge the two-hand loop instead of the body loop")
    arguments = parser.parse_args()
    folder: Path = arguments.folder

    rows = 2 if arguments.hand else 1
    token_shape = [rows, 145, 1024]
    image_shape = [1, 1024, 1280]
    feature_shape = [1, 1280, 32, 32]
    pose_token_shape = [1, 1024]
    joints_shape = [1, 70, 3]

    prefix = "hand_" if arguments.hand else ""
    layer = [load(folder, f"{prefix}decoder_layer{index}.onnx") for index in range(6)]
    norm = load(folder, f"{prefix}decoder_norm.onnx")
    head_front = load(folder, f"{prefix}head_front.onnx")
    mhr = load(folder, "mhr_plain.onnx")  # shared by both loops
    head_tail = load(folder, f"{prefix}head_tail.onnx")
    camera = load(folder, f"{prefix}camera_project.onnx")
    update = load(folder, f"{prefix}keypoint_update.onnx")

    builder = Builder()
    builder.input("tokens", token_shape)
    builder.input("augment", token_shape)
    builder.input("image_feature", [rows, 1280, 32, 32])
    # The hand loop broadcasts one augment plane over both hands; the body loop
    # has a single row, so there it is already the right shape.
    builder.input("image_augment_feature", [1, 1280, 32, 32])
    builder.input("init", [rows, 519])
    builder.input("prev_camera", [rows, 3])
    builder.input("bbox_center", [rows, 2])
    builder.input("bbox_size", [rows])
    builder.input("cam_int", [rows, 3, 3])
    builder.input("affine_trans", [rows, 2, 3])
    builder.input("crop_size", [rows, 2])

    # The service transposed these on the CPU every frame; the graph does it once.
    for source, target in (("image_feature", "image"), ("image_augment_feature", "image_augment")):
        builder.add_node("Transpose", [source], [target + "_hwc"], perm=[0, 2, 3, 1])
        builder.add_node("Reshape", [target + "_hwc", builder.constant(
            target + "_shape", np.array([-1, 1024, 1280], dtype="int64"))], [target + "_flat"])
    builder.add_node("Identity", ["image_flat"], ["image"])
    # The augment plane is shared by every row (every frame, both hands), so it is
    # broadcast to whatever batch the caller sends instead of being repeated by
    # hand: the batch size is read from the image input at run time.
    builder.add_node("Shape", ["image"], ["image_dims"])
    builder.add_node("Slice", ["image_dims",
                               builder.constant("batch_start", np.array([0], dtype="int64")),
                               builder.constant("batch_end", np.array([1], dtype="int64")),
                               builder.constant("batch_axes", np.array([0], dtype="int64"))],
                     ["batch_dim"])
    builder.add_node("Constant", [], ["plane_shape"],
                     value=numpy_helper.from_array(np.array([1024, 1280], dtype="int64")))
    builder.add_node("Concat", ["batch_dim", "plane_shape"], ["augment_shape"], axis=0)
    builder.add_node("Expand", ["image_augment_flat", "augment_shape"], ["image_augment"])

    tokens, augment = "tokens", "augment"
    final_normed = final_joints = final_camera = ""
    for index in range(arguments.iterations):
        prefix = f"it{index}"
        builder.add_model(f"{arguments.hand and 'hand_' or ''}layer{index}", prefix + "/layer",
                          layer[index],
                          {"token": tokens, "image": "image", "token_augment": augment,
                           "image_augment": "image_augment"})
        tokens = f"{prefix}/layer/token_out"

        builder.add_model(f"{arguments.hand and 'hand_' or ''}norm", prefix + "/norm", norm,
                          {"token": tokens})
        normed = f"{prefix}/norm/token_out"

        # pose_token is the first of the 145 tokens of every row, exactly what the
        # service copies out of the normed sequence.
        builder.add_node("Slice", [normed,
                                   builder.constant(f"{prefix}/slice_start",
                                                    np.array([0], dtype="int64")),
                                   builder.constant(f"{prefix}/slice_end",
                                                    np.array([1], dtype="int64")),
                                   builder.constant(f"{prefix}/slice_axes",
                                                    np.array([1], dtype="int64"))],
                         [f"{prefix}/pose_token_3d"])
        builder.add_node("Reshape", [f"{prefix}/pose_token_3d",
                                     builder.constant(f"{prefix}/pose_token_shape",
                                                      np.array([-1, 1024], dtype="int64"))],
                         [f"{prefix}/pose_token"])

        builder.add_model(f"{arguments.hand and 'hand_' or ''}front", prefix + "/front",
                          head_front, {"token": f"{prefix}/pose_token", "init": "init"})
        builder.add_model("mhr", prefix + "/mhr", mhr,
                          {"identity": f"{prefix}/front/identity",
                           "params": f"{prefix}/front/model_params",
                           "expr": f"{prefix}/front/expr"})
        builder.add_model(f"{arguments.hand and 'hand_' or ''}tail", prefix + "/tail", head_tail,
                          {"verts": f"{prefix}/mhr/verts", "skel": f"{prefix}/mhr/skel"})
        joints = f"{prefix}/tail/keypoints"

        builder.add_model(f"{arguments.hand and 'hand_' or ''}camera", prefix + "/camera", camera,
                          {"pose_token": f"{prefix}/pose_token", "prev_camera": "prev_camera",
                           "points_3d": joints, "bbox_center": "bbox_center",
                           "bbox_size": "bbox_size", "cam_int": "cam_int",
                           "affine_trans": "affine_trans", "crop_size": "crop_size"})

        final_normed, final_joints, final_camera = normed, joints, f"{prefix}/camera/cam_t"
        final_pose_token = f"{prefix}/pose_token"
        if index + 1 == arguments.iterations:
            break
        builder.add_model(f"{arguments.hand and 'hand_' or ''}update", prefix + "/update", update,
                          {"tokens": tokens, "augment": augment, "image_feature": "image_feature",
                           "kps2d_cropped": f"{prefix}/camera/kps2d_cropped",
                           "kps2d_depth": f"{prefix}/camera/depth", "kps3d": joints})
        tokens = f"{prefix}/update/tokens_out"
        augment = f"{prefix}/update/augment_out"

    if arguments.hand:
        builder.output(final_pose_token, [rows, 1024])
    else:
        builder.output(final_normed, token_shape)
        builder.output(final_joints, [rows, 70, 3])
        builder.output(final_camera, [rows, 3])
    builder.save(folder / arguments.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
