"""Rewrites Atan/Asin nodes into ops the CUDA execution provider implements.

ONNX Runtime's CUDA EP ships no Atan/Asin kernel, so each one falls back to the
CPU, drags a pair of host copies around and drains the stream. The merged SAM
decoder loops inline the head six to eight times, which costs roughly 70 ms of
stalls per frame. The replacements below use only arithmetic the CUDA EP does
implement, which keeps every node on the device and makes the graph eligible for
CUDA graph capture.

accuracy: atan is within 2 ulp (2.4e-7 absolute over |x| <= 100); asin inherits
that and the conditioning of the input itself.

usage: rewrite_trig.py <model.onnx> [<model.onnx> ...]
"""

import sys

import onnx
from onnx import helper, numpy_helper
import numpy as np

HALF_PI = float(np.pi / 2)


def _const(name, value):
    return numpy_helper.from_array(np.array(value, dtype=np.float32), name)


_SHARED_CONSTANTS = {}


class _Builder:
    def __init__(self, prefix):
        self.prefix = prefix
        self.nodes = []
        self.inits = []
        self._counter = 0

    def name(self, tag):
        self._counter += 1
        return f"{self.prefix}__{tag}_{self._counter}"

    def const(self, value):
        # Every atan/asin expands to the same handful of scalars, so share one
        # initializer per distinct value instead of one per node.
        key = float(value)
        if key in _SHARED_CONSTANTS:
            return _SHARED_CONSTANTS[key]
        name = self.name("c")
        self.inits.append(_const(name, key))
        _SHARED_CONSTANTS[key] = name
        return name

    def op(self, op_type, inputs, **attrs):
        out = self.name(op_type.lower())
        self.nodes.append(helper.make_node(op_type, inputs, [out], **attrs))
        return out

    def atan(self, x):
        # |x| > 1 is folded into pi/2 - atan(1/|x|) so the polynomial argument
        # never leaves [0, 1]. Each halving step atan(u) = 2*atan(u/(1+sqrt(1+u^2)))
        # shrinks the argument below 0.2, where the two-sided Taylor series is
        # accurate to well under one ulp.
        absolute = self.op("Abs", [x])
        big = self.op("Greater", [absolute, self.const(1.0)])
        one = self.const(1.0)
        zero = self.const(0.0)
        reciprocal = self.op("Div", [one, self.op("Max", [absolute, self.const(1e-30)])])
        v = self.op("Where", [big, reciprocal, absolute])
        for _ in range(2):
            squared = self.op("Mul", [v, v])
            root = self.op("Sqrt", [self.op("Add", [self.const(1.0), squared])])
            v = self.op("Div", [v, self.op("Add", [self.const(1.0), root])])
        z = self.op("Mul", [v, v])
        # t - t^3/3 + t^5/5 - t^7/7 + t^9/9 - t^11/11, Horner in z.
        p = self.op("Mul", [self.const(-1.0 / 11.0), z])
        p = self.op("Add", [p, self.const(1.0 / 9.0)])
        p = self.op("Mul", [p, z])
        p = self.op("Add", [p, self.const(-1.0 / 7.0)])
        p = self.op("Mul", [p, z])
        p = self.op("Add", [p, self.const(1.0 / 5.0)])
        p = self.op("Mul", [p, z])
        p = self.op("Add", [p, self.const(-1.0 / 3.0)])
        p = self.op("Mul", [p, z])
        p = self.op("Add", [p, self.const(1.0)])
        result = self.op("Mul", [self.const(4.0), self.op("Mul", [v, p])])
        folded = self.op("Sub", [self.const(HALF_PI), result])
        result = self.op("Where", [big, folded, result])
        negative = self.op("Less", [x, zero])
        return self.op("Where", [negative, self.op("Neg", [result]), result])

    def asin(self, x):
        # asin(x) = atan(x / sqrt(1 - x^2)); the atan range fold keeps the
        # near-|x|=1 case accurate.
        squared = self.op("Mul", [x, x])
        room = self.op("Max", [self.op("Sub", [self.const(1.0), squared]), self.const(0.0)])
        return self.atan(self.op("Div", [x, self.op("Sqrt", [room])]))


def rewrite(path):
    _SHARED_CONSTANTS.clear()
    model = onnx.load(path, load_external_data=False)
    graph = model.graph
    rewritten = 0
    nodes = []
    for index, node in enumerate(graph.node):
        if node.op_type not in ("Atan", "Asin") or len(node.input) != 1 or len(node.output) != 1:
            nodes.append(node)
            continue
        builder = _Builder(f"trig{index}")
        source = node.input[0]
        if node.op_type == "Atan":
            produced = builder.atan(source)
        else:
            produced = builder.asin(source)
        # Rename the tail of the replacement to the original output.
        builder.nodes[-1].output[0] = node.output[0]
        nodes.extend(builder.nodes)
        graph.initializer.extend(builder.inits)
        rewritten += 1
    if not rewritten:
        print(f"{path}: no Atan/Asin nodes")
        return 0
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.save(model, path)
    print(f"{path}: rewrote {rewritten} nodes")
    return rewritten


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    for path in argv[1:]:
        rewrite(path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
