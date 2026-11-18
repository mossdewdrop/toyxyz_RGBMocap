# -*- coding: utf-8 -*-
"""Whole-graph fp16 for the SAM loops, with the shape inference the converter needs.

The per-node surgery (half_matmul.py) took the 664 MB projection to fp16 and left
everything else float32. This tries the rest of the graph as well; keep_io_types
keeps the service interface unchanged. Run with a long timeout: shape inference
over tens of thousands of nodes is slow.

usage: full_fp16.py <in.onnx> <out.onnx>
"""

import sys

import onnx
from onnxconverter_common import float16


def main(source, target):
    model = onnx.load(source, load_external_data=True)
    # The per-node surgery already left fp16 pieces in the graph, so the
    # converter's "already converted" guard has to be told to proceed.
    converted = float16.convert_float_to_float16(model, keep_io_types=True,
                                                 disable_shape_infer=False,
                                                 check_fp16_ready=False)
    onnx.save(converted, target)
    print("saved", target)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
