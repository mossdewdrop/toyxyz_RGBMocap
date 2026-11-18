"""Convert an ONNX graph to float16, keeping its inputs and outputs float32.

onnxconverter-common's cleanup pass crashes on these graphs (it walks a node list
that contains subgraph lists), so it is disabled; the casts it removes are only
cosmetic. usage: to_fp16.py <src.onnx> <dst.onnx>
"""
import sys

import onnx
from onnxconverter_common import float16

float16.remove_unnecessary_cast_node = lambda graph: None

source, target = sys.argv[1], sys.argv[2]
model = onnx.load(source, load_external_data=True)
converted = float16.convert_float_to_float16(model, keep_io_types=True,
                                             check_fp16_ready=False)
# The converter rewrites tensors but leaves the original value_info behind, so a
# Constant whose data is now fp16 is still declared float32 and ORT refuses it.
# The graph does not need that metadata: ORT infers shapes itself.
converted.graph.ClearField("value_info")

onnx.save_model(converted, target, save_as_external_data=True, all_tensors_to_one_file=True,
                location=target.split("/")[-1].replace(".onnx", ".data"), size_threshold=1024)
print("wrote", target)
