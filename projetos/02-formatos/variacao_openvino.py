# variacao_openvino.py — ONNX -> OpenVINO IR (.xml + .bin)
import os, numpy as np, openvino as ov, onnxruntime as ort

m = ov.convert_model("saida/modelo.onnx")
ov.save_model(m, "saida/ov_fp16.xml")                          # padrão: pesos em FP16
ov.save_model(m, "saida/ov_fp32.xml", compress_to_fp16=False)  # pesos em FP32

x = np.random.randn(1, 20).astype(np.float32)
ref = ort.InferenceSession("saida/modelo.onnx").run(None, {"entrada": x})[0]
core = ov.Core()
for nome in ["ov_fp32", "ov_fp16"]:
    saida = core.compile_model(f"saida/{nome}.xml", "CPU", {"INFERENCE_PRECISION_HINT": "f32"})(x)[0]
    kb = os.path.getsize(f"saida/{nome}.bin") / 1024
    print(f"{nome}: .bin {kb:6.1f} KB | maior diferença p/ ONNX: {np.abs(saida - ref).max():.6f}")
