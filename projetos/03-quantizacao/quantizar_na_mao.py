# quantizar_na_mao.py — quantização feita "na mão" num tensor de verdade do Qwen2.5 0.5B
# Usa o model.safetensors baixado na página 1 (se não tiver, baixa 988 MB).
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

caminho = hf_hub_download("Qwen/Qwen2.5-0.5B-Instruct", "model.safetensors")
NOME = "model.layers.0.mlp.down_proj.weight"
with safe_open(caminho, framework="pt") as f:          # lê só este tensor (página 2!)
    w = f.get_tensor(NOME).float()
print(f"Tensor {NOME}: forma {tuple(w.shape)} =", f"{w.numel():,} pesos".replace(",", "."))
print(f"Menor {w.min().item():.4f} | maior {w.max().item():.4f} | média do |peso| {w.abs().mean().item():.4f}")


def quantizar(w, bits, bloco=32):
    """Igual à ideia do Q8_0/Q4_0 do GGUF: cada bloco de 32 pesos ganha uma escala própria."""
    v = w.reshape(-1, bloco)
    maxq = 2 ** (bits - 1) - 1                          # 127 (8 bits), 7 (4 bits), 1 (2 bits)
    escala = v.abs().amax(dim=1, keepdim=True) / maxq   # o maior peso do bloco vira o maior inteiro
    q = torch.round(v / escala).clamp(-maxq - 1, maxq)  # agora são inteiros pequenos
    return q, escala


def erro(w, w2):
    return ((w - w2).norm() / w.norm()).item()          # erro relativo: 0 = idêntico


# 1) Um bloco por dentro
q, escala = quantizar(w, 4)
print("\nPrimeiro bloco, 6 pesos, em 4 bits:")
print("  original    :", [round(x, 4) for x in w.flatten()[:6].tolist()])
print("  inteiros    :", [int(x) for x in q[0, :6].tolist()], f"(escala do bloco = {escala[0].item():.5f})")
print("  recuperado  :", [round(x, 4) for x in (q[0, :6] * escala[0]).tolist()])

# 2) Comparar precisões: bits por peso, tamanho e erro
print("\nFormato          bits/peso   tamanho deste tensor   erro relativo")
for nome, dtype in [("float32", torch.float32), ("float16", torch.float16), ("bfloat16", torch.bfloat16)]:
    w2 = w.to(dtype).float()
    bits = torch.finfo(dtype).bits
    print(f"{nome:<16} {bits:>9}   {w.numel() * bits / 8 / 2**20:>17.2f} MB   {erro(w, w2):>13.5f}")
for bits in (8, 4, 3, 2):
    q, escala = quantizar(w, bits)
    w2 = (q * escala).reshape(w.shape)
    bpp = bits + 16 / 32                                # + uma escala de 16 bits a cada 32 pesos
    print(f"int{bits} em blocos de 32 {bpp:>4.1f}   {w.numel() * bpp / 8 / 2**20:>17.2f} MB   {erro(w, w2):>13.5f}")

# 3) Por que blocos? Uma escala só para o tensor inteiro
q, escala = quantizar(w, 4, bloco=w.numel())
print(f"\nint4 com UMA escala para tudo: erro {erro(w, (q * escala).reshape(w.shape)):.5f}"
      "  (um peso gigante estraga a escala de todos)")
