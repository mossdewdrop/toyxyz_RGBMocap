"""Resolves If nodes whose condition is a static shape fact.

The exported backbone carries If nodes that pick a reshape branch based on
"rank - 1 > 0". The condition never depends on the data, so the branch is known
at export time: resolve it, inline only that branch and let the dead shape
arithmetic fall away. ONNX Runtime refuses CUDA graph capture for any model with
control flow, and every If costs a host round trip.

Only conditions built from Size(Shape(x)) arithmetic and Constant are resolved;
anything data-dependent is left untouched and reported.

usage: resolve_if.py [--assume then|else] <model.onnx> [...]

`--assume` is for conditions that are constant but not derivable from shapes
alone (for example `shape[1] == 1` on an intermediate with symbolic dimensions):
it takes the named branch instead of leaving the If in place. Verify the result
against the original graph with a real input before using it.
"""

import sys

import onnx
from onnx import helper, numpy_helper, shape_inference

COMPARE = {"Greater", "Less", "GreaterOrEqual", "LessOrEqual", "Equal", "And", "Or"}
ARITHMETIC = {"Sub", "Add", "Mul", "Div"}


class _Unresolved(Exception):
    pass


class _Evaluator:
    def __init__(self, graph, inferred):
        self.producer = {out: node for node in graph.node for out in node.output}
        self.ranks = {}
        for info in list(inferred.value_info) + list(inferred.input) + list(inferred.output):
            self.ranks[info.name] = len(info.type.tensor_type.shape.dim)
        self.cache = {}

    def value(self, name):
        if name in self.cache:
            return self.cache[name]
        node = self.producer.get(name)
        if node is None:
            raise _Unresolved(f"{name} has no producer")
        result = self._evaluate(node)
        self.cache[name] = result
        return result

    def _evaluate(self, node):
        if node.op_type == "Constant":
            return numpy_helper.to_array([a for a in node.attribute if a.name == "value"][0].t)
        if node.op_type == "Size":
            source = self.producer.get(node.input[0])
            if source is None or source.op_type != "Shape":
                raise _Unresolved("Size over something other than Shape")
            rank = self.ranks.get(source.input[0])
            if rank is None:
                raise _Unresolved(f"unknown rank of {source.input[0]}")
            return rank
        if node.op_type in ARITHMETIC:
            left, right = self.value(node.input[0]), self.value(node.input[1])
            if node.op_type == "Sub":
                return left - right
            if node.op_type == "Add":
                return left + right
            if node.op_type == "Mul":
                return left * right
            return left // right
        if node.op_type in COMPARE:
            left, right = self.value(node.input[0]), self.value(node.input[1])
            if node.op_type == "Greater":
                return bool(left > right)
            if node.op_type == "Less":
                return bool(left < right)
            if node.op_type == "GreaterOrEqual":
                return bool(left >= right)
            if node.op_type == "LessOrEqual":
                return bool(left <= right)
            if node.op_type == "Equal":
                return bool(left == right)
            return bool(left) and bool(right)
        raise _Unresolved(f"{node.op_type} is not a shape fact")


def _prefix_names(graph, prefix):
    """Renames the names the branch itself defines, leaving captured ones alone."""
    defined = {out for node in graph.node for out in node.output if out}
    defined |= {init.name for init in graph.initializer}

    def rename(name):
        return prefix + name if name in defined else name

    nodes = []
    for node in graph.node:
        copy = helper.make_node(node.op_type, [rename(i) for i in node.input],
                                [rename(o) for o in node.output], name=rename(node.name))
        copy.attribute.extend(node.attribute)
        nodes.append(copy)
    inits = []
    for init in graph.initializer:
        copy = onnx.TensorProto()
        copy.CopyFrom(init)
        copy.name = rename(init.name)
        inits.append(copy)
    return nodes, inits, [rename(o.name) for o in graph.output]


def _topological(nodes, available):
    """Kahn sort: a captured value may be defined after the If it feeds."""
    producer = {}
    for index, node in enumerate(nodes):
        for out in node.output:
            if out:
                producer[out] = index
    dependents = [[] for _ in nodes]
    degree = [0] * len(nodes)
    for index, node in enumerate(nodes):
        seen = set()
        for name in node.input:
            source = producer.get(name)
            if source is None or source == index or source in seen:
                continue
            seen.add(source)
            dependents[source].append(index)
            degree[index] += 1
    queue = [index for index, value in enumerate(degree) if value == 0]
    ordered = []
    while queue:
        index = queue.pop()
        ordered.append(nodes[index])
        for target in dependents[index]:
            degree[target] -= 1
            if degree[target] == 0:
                queue.append(target)
    if len(ordered) != len(nodes):
        raise _Unresolved("graph has a cycle after inlining")
    return ordered


def flatten(path, assume=None):
    model = onnx.load(path, load_external_data=False)
    inferred = shape_inference.infer_shapes(model, strict_mode=False).graph
    evaluator = _Evaluator(model.graph, inferred)
    graph = model.graph
    result = []
    resolved = 0
    unresolved = 0
    for node in graph.node:
        if node.op_type != "If" or len(node.input) != 1 or len(node.output) != 1:
            result.append(node)
            continue
        attributes = {attribute.name: attribute for attribute in node.attribute}
        if "then_branch" not in attributes or "else_branch" not in attributes:
            result.append(node)
            continue
        try:
            condition = bool(evaluator.value(node.input[0]))
        except _Unresolved:
            if assume is None:
                unresolved += 1
                result.append(node)
                continue
            condition = assume == "then"
        branch = attributes["then_branch"].g if condition else attributes["else_branch"].g
        if len(branch.input):
            unresolved += 1
            result.append(node)
            continue
        nodes, inits, outputs = _prefix_names(branch, f"if{resolved}_")
        if len(outputs) != 1:
            unresolved += 1
            result.append(node)
            continue
        result.extend(nodes)
        graph.initializer.extend(inits)
        if outputs[0] != node.output[0]:
            result.append(helper.make_node("Identity", [outputs[0]], [node.output[0]]))
        resolved += 1
    if not resolved:
        print(f"{path}: no If nodes resolved ({unresolved} left)")
        return 0
    available = {init.name for init in graph.initializer} | {i.name for i in graph.input}
    del graph.node[:]
    graph.node.extend(_topological(result, available))
    onnx.checker.check_model(model, full_check=False)
    onnx.save(model, path)
    print(f"{path}: resolved {resolved} If nodes, {unresolved} left alone")
    return resolved


def main(argv):
    arguments = list(argv[1:])
    assume = None
    if arguments[:1] == ["--assume"] and len(arguments) > 1:
        assume = arguments[1]
        if assume not in ("then", "else"):
            print(__doc__)
            return 2
        arguments = arguments[2:]
    if not arguments:
        print(__doc__)
        return 2
    for path in arguments:
        flatten(path, assume)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
