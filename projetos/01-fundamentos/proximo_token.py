# proximo_token.py — um LLM real (Qwen2.5 0.5B) prevendo o próximo token, na CPU
# Download na 1ª vez: ~1 GB (model.safetensors). RAM: ~2,5 a 3 GB em float32.
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

NOME = "Qwen/Qwen2.5-0.5B-Instruct"
DTYPE = torch.float32          # pouca RAM? troque por torch.bfloat16 (metade da memória)

t = time.perf_counter()
tok = AutoTokenizer.from_pretrained(NOME)
modelo = AutoModelForCausalLM.from_pretrained(NOME, dtype=DTYPE)
modelo.eval()
print(f"Carregado em {time.perf_counter() - t:.0f} s")

# 1) Arquitetura + pesos
cfg = modelo.config
n = sum(p.numel() for p in modelo.parameters())
print(f"Parâmetros: {n / 1e6:.0f} milhões")
print(f"Camadas: {cfg.num_hidden_layers} | tamanho do vetor de cada token: {cfg.hidden_size} "
      f"| vocabulário: {cfg.vocab_size:,} | contexto máximo: {cfg.max_position_embeddings:,} tokens".replace(",", "."))
print(f"Memória dos pesos: {n * 4 / 1e9:.1f} GB em float32 | {n * 2 / 1e9:.1f} GB em bfloat16")

# 2) Próximo token: as 10 apostas mais prováveis
frase = "A capital do Brasil é"
ids = tok(frase, return_tensors="pt").input_ids
with torch.no_grad():
    logits = modelo(ids).logits[0, -1]          # uma nota para cada um dos ~151 mil tokens
probs = torch.softmax(logits.float(), dim=-1)
top = torch.topk(probs, 10)
print(f"\nDepois de {frase!r}, os 10 tokens mais prováveis:")
for p, i in zip(top.values, top.indices):
    print(f"  {tok.decode([int(i)])!r:<14} {p.item():6.1%}")

# 3) Gerar = repetir "prevê o próximo, cola no fim" (autorregressivo), escolhendo sempre o maior
ids_atual = ids
with torch.no_grad():
    for _ in range(8):
        prox = modelo(ids_atual).logits[0, -1].argmax()
        ids_atual = torch.cat([ids_atual, prox.view(1, 1)], dim=1)
print("\nGerando 8 tokens, um por vez:", repr(tok.decode(ids_atual[0])))

# 3b) Mesmo assunto, frase sem ambiguidade ("capital" também pode ser dinheiro!)
frase2 = "A capital do Brasil é a cidade de"
with torch.no_grad():
    probs2 = torch.softmax(modelo(tok(frase2, return_tensors="pt").input_ids).logits[0, -1].float(), dim=-1)
top2 = torch.topk(probs2, 5)
print(f"\nDepois de {frase2!r}, os 5 mais prováveis:")
for p, i in zip(top2.values, top2.indices):
    print(f"  {tok.decode([int(i)])!r:<14} {p.item():6.1%}")

# 4) Modelo de chat + temperatura
mensagens = [{"role": "user", "content": "Escreva uma frase curta sobre o mar."}]
texto = tok.apply_chat_template(mensagens, tokenize=False, add_generation_prompt=True)
entrada = tok(texto, return_tensors="pt")
for temp in (0, 0.7, 1.5):
    torch.manual_seed(0)
    opcoes = {"do_sample": False} if temp == 0 else {"do_sample": True, "temperature": temp, "top_p": 1.0, "top_k": 0}
    t = time.perf_counter()
    with torch.no_grad():
        saida = modelo.generate(**entrada, max_new_tokens=40, pad_token_id=tok.eos_token_id, **opcoes)
    novos = saida[0, entrada.input_ids.shape[1]:]
    seg = time.perf_counter() - t
    print(f"\nTemperatura {temp} ({len(novos)} tokens em {seg:.1f} s):")
    print(" ", tok.decode(novos, skip_special_tokens=True).strip())
