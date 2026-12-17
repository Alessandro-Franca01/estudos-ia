import json, onnxruntime as ort
s = ort.InferenceSession("pt_BR-faber-medium.onnx", providers=["CPUExecutionProvider"])
for i in s.get_inputs():  print("entrada:", i.name, i.shape, i.type)
for o in s.get_outputs(): print("saída  :", o.name, o.shape, o.type)
cfg = json.load(open("pt_BR-faber-medium.onnx.json", encoding="utf-8"))
print("taxa de amostragem:", cfg["audio"]["sample_rate"])
print("voz espeak:", cfg["espeak"]["voice"])
print("escalas padrão:", cfg["inference"])
