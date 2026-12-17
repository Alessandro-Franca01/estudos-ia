# kv_cache.py — Passo 3: por que o KV cache existe e quanto ele ocupa
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

NOME = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(NOME)
modelo = AutoModelForCausalLM.from_pretrained(NOME, dtype=torch.float32).eval()
c = modelo.config
entrada = tok("Era uma vez", return_tensors="pt")

# 1) Gerar 150 tokens com e sem o cache (mesma resposta, tempos diferentes)
for cache in (True, False):
    t = time.perf_counter()
    with torch.no_grad():
        saida = modelo.generate(**entrada, max_new_tokens=150, min_new_tokens=150, do_sample=False,
                                use_cache=cache, pad_token_id=tok.eos_token_id)
    s = time.perf_counter() - t
    print(f"use_cache={cache!s:<5}: 150 tokens em {s:5.1f} s ({150 / s:4.1f} tokens/s) | "
          f"começo: {tok.decode(saida[0, entrada.input_ids.shape[1]:][:12])!r}")

# 2) Tamanho do cache: para cada token guardamos K e V de cada camada
D = c.hidden_size // c.num_attention_heads
por_token = 2 * c.num_hidden_layers * c.num_key_value_heads * D * 2      # K e V, em bf16 (2 bytes)
sem_gqa = 2 * c.num_hidden_layers * c.num_attention_heads * D * 2
print(f"\nKV cache em bf16: {por_token / 1024:.0f} KB por token "
      f"-> {por_token * c.max_position_embeddings / 1e6:.0f} MB com o contexto cheio ({c.max_position_embeddings:,} tokens)".replace(",", "."))
print(f"Sem GQA (14 cabeças de K/V em vez de 2): {sem_gqa / 1024:.0f} KB por token "
      f"-> {sem_gqa * c.max_position_embeddings / 1e6:.0f} MB")
