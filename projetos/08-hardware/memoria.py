# memoria.py — Passo 1: medir a velocidade da RAM e prever o teto de tokens por segundo
# Sem download. Usa ~2 GB de RAM por alguns segundos.
import time
import torch

N = 256 * 1024 * 1024                        # 256 M números float32 = 1 GiB por bloco
a = torch.ones(N)
b = torch.empty(N)
b.copy_(a)                                   # aquece (o Windows só entrega a memória no 1º uso)

melhor = 0.0
for _ in range(5):
    t = time.perf_counter()
    b.copy_(a)                               # lê 1 GiB e escreve 1 GiB
    melhor = max(melhor, 2 * a.numel() * 4 / (time.perf_counter() - t) / 1e9)
print(f"Banda de memória medida (cópia, {torch.get_num_threads()} threads): {melhor:.1f} GB/s")
del a, b

# Para gerar 1 token, o modelo inteiro passa da RAM para a CPU uma vez.
# Então: tokens por segundo <= banda / tamanho dos pesos. É um teto; o real fica abaixo.
MODELOS = [("Qwen2.5 0.5B float32", 1.98), ("Qwen2.5 0.5B bf16", 0.99),
           ("Qwen2.5 7B Q4_K_M", 4.68), ("Qwen2.5 7B Q8_0", 8.10),
           ("Qwen2.5 14B Q4_K_M", 8.99), ("Qwen2.5 7B f16", 15.2)]
print("\nTeto de velocidade de geração neste PC:")
for nome, gb in MODELOS:
    print(f"  {nome:<22} {gb:5.2f} GB -> no máximo {melhor / gb:5.1f} tokens/s")
