"""Minimal ONNX protobuf reader: just enough to list a graph's inputs, outputs and
node ops. No schema, no onnx package — only the fields this needs."""
import sys


def varint(buf, at):
    value = 0
    shift = 0
    while True:
        byte = buf[at]
        at += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, at
        shift += 7


def fields(buf):
    """Yields (field_number, wire_type, payload) for one message."""
    at = 0
    while at < len(buf):
        key, at = varint(buf, at)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, at = varint(buf, at)
            yield number, wire, value
        elif wire == 1:
            yield number, wire, buf[at:at + 8]
            at += 8
        elif wire == 2:
            size, at = varint(buf, at)
            yield number, wire, buf[at:at + size]
            at += size
        elif wire == 5:
            yield number, wire, buf[at:at + 4]
            at += 4
        else:
            raise ValueError("wire type %d at %d" % (wire, at))


def value_info_name(buf):
    for number, wire, payload in fields(buf):
        if number == 1 and wire == 2:
            return payload.decode("utf-8", "replace")
    return ""


def graph_of(path):
    with open(path, "rb") as handle:
        model = handle.read()
    for number, wire, payload in fields(model):
        if number == 7 and wire == 2:
            return payload
    raise ValueError("no graph in " + path)


def main():
    path = sys.argv[1]
    graph = graph_of(path)
    inputs, outputs, ops = [], [], []
    initializers = 0
    for number, wire, payload in fields(graph):
        if number == 11:
            inputs.append(value_info_name(payload))
        elif number == 12:
            outputs.append(value_info_name(payload))
        elif number == 5:
            initializers += 1
        elif number == 1:
            for inner_number, inner_wire, inner in fields(payload):
                if inner_number == 4 and inner_wire == 2:
                    ops.append(inner.decode("utf-8", "replace"))
    print("file:", path)
    print("inputs:", inputs)
    print("outputs:", outputs)
    print("initializers:", initializers, "nodes:", len(ops))
    print("ops:", sorted(set(ops)))


if __name__ == "__main__":
    main()
