# velocidade.py — Passo 2: ler o prompt x gerar tokens, com 1 a 12 threads de CPU
# Usa o Qwen2.5-0.5B-Instruct da página 1 (988 MB, já no cache). RAM: ~3 GB. Tempo: uns 5 minutos.
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

NOME = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(NOME)
modelo = AutoModelForCausalLM.from_pretrained(NOME, dtype=torch.float32).eval()
gb = sum(p.numel() * p.element_size() for p in modelo.parameters()) / 1e9

texto = "O Brasil é um país de dimensões continentais, com grande diversidade cultural. " * 40
prompt = tok(texto, return_tensors="pt").input_ids[:, :512]           # 512 tokens de entrada
curto = tok("Era uma vez", return_tensors="pt")

print(f"Pesos: {gb:.2f} GB em float32\n")
print("threads | ler o prompt (512 tokens) | gerar 64 tokens")
for n in [1, 2, 4, 6, 12]:
    torch.set_num_threads(n)
    with torch.no_grad():
        modelo(prompt[:, :32])                                          # aquece
        t = time.perf_counter()
        modelo(prompt)                                                  # "prefill": tudo de uma vez
        leitura = 512 / (time.perf_counter() - t)
        t = time.perf_counter()
        modelo.generate(**curto, max_new_tokens=64, min_new_tokens=64, do_sample=False,
                        pad_token_id=tok.eos_token_id)                  # um token por vez
        geracao = 64 / (time.perf_counter() - t)
    print(f"{n:>7} | {leitura:>14.0f} tokens/s      | {geracao:>6.1f} tokens/s"
          f"  (lendo {geracao * gb:4.1f} GB/s de pesos)")
