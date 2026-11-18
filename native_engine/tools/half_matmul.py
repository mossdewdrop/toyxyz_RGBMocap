# -*- coding: utf-8 -*-
"""Half-precision only for the big projection inside a SAM graph.

mhr_plain carries one [3000, 55317] weight (664 MB) that feeds a GEMV running at
~300 GB/s against a ~800 GB/s card: the cost is the read, so half the bytes is
half the time. In the merged loop the same weight is shared by every unrolled
iteration, so the weight is converted once and each consumer is wrapped in casts
to keep the rest of the graph in fp32.

usage: half_matmul.py <in.onnx> <out.onnx> [weight-name]
"""

import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

DEFAULT_TARGET = "onnx::MatMul_3654"


def main(source, target, name=DEFAULT_TARGET):
    model = onnx.load(source, load_external_data=True)
    graph = model.graph

    weight = next(t for t in graph.initializer if t.name == name)
    values = numpy_helper.to_array(weight).astype(np.float16)
    print("weight", list(values.shape), "->", values.nbytes // (1024 * 1024), "MB")

    consumers = [n for n in graph.node if n.op_type == "MatMul" and name in n.input]
    print("consumers", len(consumers))

    graph.initializer.remove(weight)
    graph.initializer.append(numpy_helper.from_array(values, name))

    nodes = []
    for existing in graph.node:
        if existing not in consumers:
            nodes.append(existing)
            continue
        activation = existing.input[0] if existing.input[1] == name else existing.input[1]
        half = existing.output[0] + "_fp32_half_out"
        nodes.append(helper.make_node("Cast", [activation], [activation + "_fp16"],
                                      name=existing.name + "_cast_in", to=TensorProto.FLOAT16))
        nodes.append(helper.make_node("MatMul", [activation + "_fp16", name], [half],
                                      name=existing.name + "_fp16"))
        nodes.append(helper.make_node("Cast", [half], [existing.output[0]],
                                      name=existing.name + "_cast_out", to=TensorProto.FLOAT))
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.save(model, target)
    print("saved", target)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else DEFAULT_TARGET)
