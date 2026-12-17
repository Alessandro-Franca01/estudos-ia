# atencao_na_mao.py — Passo 2: refazer a atenção da camada 0 do Qwen "na mão" e conferir
# Mesma conta do modelo: projeções Q/K/V -> RoPE -> softmax com máscara causal -> mistura -> o_proj.
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

NOME = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(NOME)
modelo = AutoModelForCausalLM.from_pretrained(NOME, dtype=torch.float32,
                                              attn_implementation="eager").eval()  # "eager" devolve os pesos
c = modelo.config
camada = modelo.model.layers[0]
attn = camada.self_attn
H, HKV, D = c.num_attention_heads, c.num_key_value_heads, c.hidden_size // c.num_attention_heads

frase = "O gato subiu no telhado porque ele estava com medo do cachorro"
ids = tok(frase, return_tensors="pt").input_ids
pecas = [tok.decode([i]) for i in ids[0]]
T = ids.shape[1]

# Captura a entrada e a saída verdadeiras da atenção da camada 0
guardado = {}
camada.input_layernorm.register_forward_hook(lambda m, e, s: guardado.update(x=s))
attn.register_forward_hook(lambda m, e, s: guardado.update(saida=s[0]))
with torch.no_grad():
    todas = modelo(ids, output_attentions=True).attentions   # pesos de atenção das 24 camadas
x = guardado["x"][0]                                       # (T, 896): os tokens já normalizados

with torch.no_grad():
    # 1) Projeções: cada token vira uma pergunta (Q), uma etiqueta (K) e um conteúdo (V)
    q = attn.q_proj(x).view(T, H, D).transpose(0, 1)       # (14 cabeças, T, 64)
    k = attn.k_proj(x).view(T, HKV, D).transpose(0, 1)     # (2 cabeças, T, 64): GQA
    v = attn.v_proj(x).view(T, HKV, D).transpose(0, 1)

    # 2) RoPE: gira pares de números de Q e K por um ângulo que depende da posição
    theta = c.rope_parameters["rope_theta"]
    freq = 1.0 / theta ** (torch.arange(0, D, 2).float() / D)        # (32,)
    ang = torch.outer(torch.arange(T).float(), freq)                 # (T, 32)
    cos, sin = torch.cat([ang, ang], -1).cos(), torch.cat([ang, ang], -1).sin()

    def girar(t):
        a, b = t[..., :D // 2], t[..., D // 2:]
        return t * cos + torch.cat([-b, a], -1) * sin

    q, k = girar(q), girar(k)

    # 3) GQA: as 2 cabeças de K/V são compartilhadas por grupos de 7 cabeças de Q
    k, v = k.repeat_interleave(H // HKV, 0), v.repeat_interleave(H // HKV, 0)

    # 4) Notas de atenção: Q·K / raiz(64), sem olhar para o futuro (máscara causal), softmax
    notas = q @ k.transpose(-1, -2) / D ** 0.5                       # (14, T, T)
    notas = notas.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
    pesos = notas.softmax(-1)

    # 5) Cada token vira a média dos V, pesada pelas notas; junta as cabeças; o_proj
    mistura = (pesos @ v).transpose(0, 1).reshape(T, H * D)
    minha = attn.o_proj(mistura)

dif = (minha - guardado["saida"][0]).abs().max().item()
print(f"Frase: {T} tokens -> {pecas}")
print(f"Diferença máxima entre a minha atenção e a do modelo: {dif:.2e}")

# Para onde o token " ele" olha? (média das 14 cabeças)
pos = pecas.index(" ele")
media = pesos[:, pos, :pos + 1].mean(0)
print(f"\nNa camada 0, o token ' ele' (posição {pos}) presta atenção em:")
for i in media.argsort(descending=True)[:5].tolist():
    print(f"  {pecas[i]!r:<12} {media[i].item():5.1%}  " + "#" * int(media[i].item() * 60))

# E nas camadas mais fundas? Procura a cabeça em que ' ele' mais olha para ' g' + 'ato' (o gato)
gato = [pecas.index(" g"), pecas.index("ato")]
melhor = max(((L, h) for L in range(len(todas)) for h in range(H)),
             key=lambda Lh: todas[Lh[0]][0, Lh[1], pos, gato].sum().item())
L, h = melhor
w = todas[L][0, h, pos, :pos + 1]
print(f"\nCamada {L}, cabeça {h}: ' ele' presta atenção em:")
for i in w.argsort(descending=True)[:3].tolist():
    print(f"  {pecas[i]!r:<12} {w[i].item():5.1%}  " + "#" * int(w[i].item() * 60))

# Quanto de atenção vai para o 1º token ('O'), em média, em cada camada
primeiro = [f"{a[0, :, :, 0].mean().item():.0%}" for a in todas]
print("\nAtenção média no 1º token, camada 0 a 23:", " ".join(primeiro))
