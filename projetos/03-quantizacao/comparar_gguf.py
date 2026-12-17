# comparar_gguf.py — o mesmo Qwen2.5 0.5B em 4 precisões: tamanho e qualidade
# Downloads na 1ª vez: Q8_0 (644 MB), Q4_K_M (469 MB), Q2_K (396 MB). RAM: ~3 GB.
# Obs.: a transformers "desquantiza" o GGUF para float32 ao carregar. Então aqui medimos a
# QUALIDADE (o arredondamento continua nos pesos), não a velocidade nem a RAM do GGUF.
import gc, math, os, time
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, AutoModelForCausalLM

ORIGINAL = "Qwen/Qwen2.5-0.5B-Instruct"
GGUF = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
VERSOES = [
    ("bf16 (original)", None),
    ("Q8_0", "qwen2.5-0.5b-instruct-q8_0.gguf"),
    ("Q4_K_M", "qwen2.5-0.5b-instruct-q4_k_m.gguf"),
    ("Q2_K", "qwen2.5-0.5b-instruct-q2_k.gguf"),
]
TEXTO = ("O Brasil é o maior país da América do Sul. A capital é Brasília, inaugurada em 1960, "
         "e a cidade mais populosa é São Paulo. O país tem 26 estados e um Distrito Federal. "
         "A língua oficial é o português. O rio Amazonas, que corta o norte do país, é um dos "
         "maiores rios do mundo. A economia brasileira é diversificada: agricultura, indústria e "
         "serviços têm papel importante. Café, soja e minério de ferro estão entre os principais "
         "produtos de exportação.")
PERGUNTA = "Explique em uma frase o que é fotossíntese."

tok = AutoTokenizer.from_pretrained(ORIGINAL)
ids_texto = tok(TEXTO, return_tensors="pt").input_ids
ids_capital = tok("A capital do Brasil é a cidade de", return_tensors="pt").input_ids
chat = tok.apply_chat_template([{"role": "user", "content": PERGUNTA}], tokenize=False, add_generation_prompt=True)
entrada = tok(chat, return_tensors="pt")

tabela = []
for nome, arquivo in VERSOES:
    t = time.perf_counter()
    if arquivo is None:
        caminho = hf_hub_download(ORIGINAL, "model.safetensors")
        modelo = AutoModelForCausalLM.from_pretrained(ORIGINAL, dtype=torch.float32)
    else:
        caminho = hf_hub_download(GGUF, arquivo)
        modelo = AutoModelForCausalLM.from_pretrained(GGUF, gguf_file=arquivo, dtype=torch.float32)
    modelo.eval()
    mb = os.path.getsize(caminho) / 1e6
    print(f"\n=== {nome}: arquivo de {mb:.0f} MB (carregado em {time.perf_counter() - t:.0f} s)")

    with torch.no_grad():
        # Perplexidade: exp(perda média) num texto que o modelo não escolheu. Menor = melhor.
        ppl = math.exp(modelo(ids_texto, labels=ids_texto).loss.item())
        probs = torch.softmax(modelo(ids_capital).logits[0, -1], dim=-1)
        top = torch.topk(probs, 3)
        saida = modelo.generate(**entrada, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id)
    resposta = tok.decode(saida[0, entrada.input_ids.shape[1]:], skip_special_tokens=True).strip()
    apostas = ", ".join(f"{tok.decode([int(i)])!r} {p.item():.0%}" for p, i in zip(top.values, top.indices))
    print(f"Perplexidade no texto: {ppl:.2f}")
    print(f"'...a cidade de' ->  {apostas}")
    print(f"Resposta: {resposta}")
    tabela.append((nome, mb, ppl))
    del modelo
    gc.collect()

print("\nResumo           Arquivo   Perplexidade")
for nome, mb, ppl in tabela:
    print(f"{nome:<16} {mb:>5.0f} MB   {ppl:>8.2f}")
