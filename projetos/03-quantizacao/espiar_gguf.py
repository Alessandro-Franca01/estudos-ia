# espiar_gguf.py — o que tem DE VERDADE dentro de cada GGUF (tipo de cada tensor)
# Usa os arquivos baixados pelo comparar_gguf.py.
from collections import Counter
from huggingface_hub import hf_hub_download
from gguf import GGUFReader

for arquivo in ["qwen2.5-0.5b-instruct-q8_0.gguf",
                "qwen2.5-0.5b-instruct-q4_k_m.gguf",
                "qwen2.5-0.5b-instruct-q2_k.gguf"]:
    r = GGUFReader(hf_hub_download("Qwen/Qwen2.5-0.5B-Instruct-GGUF", arquivo))
    pesos, bytes_ = Counter(), Counter()
    for t in r.tensors:
        pesos[t.tensor_type.name] += int(t.n_elements)
        bytes_[t.tensor_type.name] += int(t.n_bytes)
    total = sum(pesos.values())
    print(f"\n{arquivo}  ->  média de {sum(bytes_.values()) * 8 / total:.2f} bits por peso")
    for tipo, n in pesos.most_common():
        if n / total >= 0.01:
            print(f"  {tipo:<7} {n / total:4.0%} dos pesos  {bytes_[tipo] / 1e6:5.0f} MB")

# Por que não há Q2_K nem Q4_K quase nenhum? Os K-quants usam super-blocos de 256 pesos por linha.
t = next(t for t in r.tensors if t.name == "blk.0.attn_q.weight")
print(f"\nblk.0.attn_q.weight: linhas de {t.shape[0]} pesos -> {t.shape[0]} / 256 = {t.shape[0] / 256}")
