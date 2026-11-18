"""Write a one-node com.microsoft.MultiHeadAttention model for the memory probe."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    import onnx
    from onnx import TensorProto, helper

    tokens = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
    heads, dim = 16, 64
    shape = [1, tokens, heads * dim]
    node = helper.make_node("MultiHeadAttention", ["q", "k", "v"], ["out"],
                            domain="com.microsoft", num_heads=heads)
    graph = helper.make_graph(
        [node], "attn",
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape) for name in ("q", "k", "v")],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, shape)])
    model = helper.make_model(graph, opset_imports=[
        helper.make_opsetid("com.microsoft", 1), helper.make_opsetid("", 17)])
    model.ir_version = 8
    target = ROOT / "native_engine" / "data" / ("attn_%d.onnx" % tokens)
    target.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(target))
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
