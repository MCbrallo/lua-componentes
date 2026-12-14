# Shrinks a model exported by export_aligner.py.
#   python shrink_onnx.py <input.onnx> <output.onnx> [fp16|q8|q4|d8]
# q4 and q8 store the large matrices in 4 or 8 bit blocks (MatMulNBits) and everything else in 16 bits. d8 quantizes the matrices to
# int8 with dynamic activations and leaves the rest in 32 bits. Needs onnx, onnxslim and onnxruntime.
import sys, os
import onnx
from onnxruntime.transformers.float16 import convert_float_to_float16

source, output, mode = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "q4")
import onnxslim
m = onnxslim.slim(onnx.load(source))
if mode in ("q4", "q8"):
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    q = MatMulNBitsQuantizer(m, bits=int(mode[1]), block_size=32, is_symmetric=True, accuracy_level=4); q.process(); m = q.model.model
if mode == "d8":
    from onnxruntime.quantization import quantize_dynamic, QuantType
    onnx.save(m, output + ".tmp"); quantize_dynamic(output + ".tmp", output, op_types_to_quantize=["MatMul"], per_channel=True, weight_type=QuantType.QInt8, extra_options=dict(MatMulConstBOnly=True)); os.remove(output + ".tmp")
    print(os.path.getsize(output) >> 20, "MB"); sys.exit()
m = convert_float_to_float16(m, keep_io_types=True, op_block_list=["MatMulNBits"] if os.environ.get("LUA_NBITS32") else None, disable_shape_infer=mode != "fp16")
onnx.save(m, output)
from collections import Counter
print(os.path.getsize(output) >> 20, "MB", Counter(n.op_type for n in m.graph.node).most_common(14), flush=True)
