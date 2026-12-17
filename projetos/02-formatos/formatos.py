# formatos.py — Projeto prático: um mesmo modelo em 4 formatos
import json, os, pickle, struct, time
import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import save_file, load_file

torch.manual_seed(42)
os.makedirs("saida", exist_ok=True)

# 1) Arquitetura (o "molde")
class MiniRede(nn.Module):
    def __init__(self):
        super().__init__()
        self.camadas = nn.Sequential(
            nn.Linear(20, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 2),
        )
    def forward(self, x):
        return self.camadas(x)

# 2) Treino rápido em dados sintéticos (classe = soma das 5 primeiras colunas > 0)
X = torch.randn(4000, 20)
y = (X[:, :5].sum(dim=1) > 0).long()
modelo = MiniRede()
otim = torch.optim.Adam(modelo.parameters(), lr=1e-3)
for epoca in range(15):
    otim.zero_grad()
    perda = nn.functional.cross_entropy(modelo(X), y)
    perda.backward()
    otim.step()
modelo.eval()
acc = (modelo(X).argmax(1) == y).float().mean().item()
print(f"Treino ok. Perda final {perda.item():.3f} | acurácia {acc:.1%}")

# 3) Salvar em 3 formatos "de treino"
torch.save({"model": modelo.state_dict(), "optim": otim.state_dict(), "epoca": 15},
           "saida/checkpoint.ckpt")                      # checkpoint completo (pickle)
torch.save(modelo.state_dict(), "saida/pesos.pt")       # só os pesos (pickle)
save_file(modelo.state_dict(), "saida/pesos.safetensors")  # só os pesos (seguro)

# 4) Exportar para ONNX (formato de "entrega")
exemplo = torch.randn(1, 20)
torch.onnx.export(modelo, (exemplo,), "saida/modelo.onnx", dynamo=True,
                  input_names=["entrada"], output_names=["saida"])

# 5) Comparar tamanhos
print("\nArquivo                     Tamanho")
for nome in sorted(os.listdir("saida")):
    kb = os.path.getsize(f"saida/{nome}") / 1024
    print(f"{nome:<27} {kb:8.1f} KB")

# 6) Espiar o cabeçalho do safetensors (8 bytes de tamanho + JSON)
with open("saida/pesos.safetensors", "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    cabecalho = json.loads(f.read(n))
print("\nCabeçalho safetensors (1ª entrada):")
primeira = next(k for k in cabecalho if k != "__metadata__")
print(" ", primeira, cabecalho[primeira])

# 7) Recarregar e conferir que todos dão o mesmo resultado
teste = torch.randn(8, 20)
with torch.no_grad():
    ref = modelo(teste).numpy()

m_pt = MiniRede(); m_pt.load_state_dict(torch.load("saida/pesos.pt", weights_only=True)); m_pt.eval()
m_st = MiniRede(); m_st.load_state_dict(load_file("saida/pesos.safetensors")); m_st.eval()
import onnxruntime as ort
sessao = ort.InferenceSession("saida/modelo.onnx", providers=["CPUExecutionProvider"])
with torch.no_grad():
    out_pt = m_pt(teste).numpy()
    out_st = m_st(teste).numpy()
out_onnx = np.concatenate([sessao.run(None, {"entrada": teste[i:i+1].numpy()})[0] for i in range(8)])

print("\nMesma saída?")
print("  .pt          :", np.allclose(ref, out_pt, atol=1e-5))
print("  .safetensors :", np.allclose(ref, out_st, atol=1e-5))
print("  .onnx        :", np.allclose(ref, out_onnx, atol=1e-4))

# 8) Velocidade (1000 previsões de 1 exemplo cada)
x1 = exemplo.numpy()
t = time.perf_counter()
with torch.no_grad():
    for _ in range(1000): modelo(exemplo)
t_pt = time.perf_counter() - t
t = time.perf_counter()
for _ in range(1000): sessao.run(None, {"entrada": x1})
t_onnx = time.perf_counter() - t
print(f"\n1000 previsões  PyTorch: {t_pt*1000:.0f} ms | ONNX Runtime: {t_onnx*1000:.0f} ms")
