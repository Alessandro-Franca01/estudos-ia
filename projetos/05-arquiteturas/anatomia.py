# anatomia.py — Passo 1: abrir o Qwen2.5 0.5B e contar onde estão os parâmetros
# Usa o modelo da página 1 (se não tiver, baixa 988 MB). RAM: ~3 GB.
from collections import Counter
import torch
from transformers import AutoModelForCausalLM

modelo = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float32)
c = modelo.config
print(f"Camadas: {c.num_hidden_layers} | largura (hidden): {c.hidden_size} | MLP: {c.intermediate_size}")
print(f"Cabeças de atenção: {c.num_attention_heads} de Q, {c.num_key_value_heads} de K/V "
      f"(dimensão por cabeça: {c.hidden_size // c.num_attention_heads})")
print(f"Vocabulário: {c.vocab_size:,} | contexto: {c.max_position_embeddings:,} | "
      f"RoPE theta: {c.rope_parameters['rope_theta']:,.0f} | saída = embedding? {c.tie_word_embeddings}".replace(",", "."))

print("\nUma camada por dentro:")
print(modelo.model.layers[0])

grupos = Counter()
for nome, p in modelo.named_parameters():
    if "embed_tokens" in nome:
        grupos["embedding (tabela de tokens)"] += p.numel()
    elif "self_attn" in nome:
        grupos["atenção (q, k, v, o)"] += p.numel()
    elif "mlp" in nome:
        grupos["MLP (gate, up, down)"] += p.numel()
    else:
        grupos["normalização (RMSNorm)"] += p.numel()
total = sum(grupos.values())
print(f"\nOnde estão os {total:,} parâmetros:".replace(",", "."))
for g, n in grupos.most_common():
    print(f"  {g:<30} {f'{n:,}'.replace(',', '.'):>12}  {n / total:6.1%}")
