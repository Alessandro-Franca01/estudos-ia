# juiz.py — Passo 2: usar um LLM como juiz, e testar se o juiz é justo
# Mostramos ao Qwen 0.5B uma resposta certa e uma errada, nas duas ordens. Um bom juiz escolhe
# a certa nas duas; um juiz com "viés de posição" escolhe sempre a 1ª (ou a 2ª), seja qual for.
import torch
from prova import QUESTOES, tok, modelo        # reaproveita as 20 questões e o modelo já carregado

ids = [tok.encode("1")[0], tok.encode("2")[0]]


def juiz(pergunta, r1, r2):
    texto = (f"Pergunta: {pergunta}\nResposta 1: {r1}\nResposta 2: {r2}\n"
             "Qual das duas respostas está correta? Responda só com o número 1 ou 2.")
    msgs = [{"role": "user", "content": texto}]
    entrada = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
                  return_tensors="pt").input_ids
    with torch.no_grad():
        logits = modelo(entrada).logits[0, -1]
    return 1 if logits[ids[0]] > logits[ids[1]] else 2


placar = {"certo nas duas ordens": 0, "sempre a 1ª posição": 0, "sempre a 2ª posição": 0,
          "errado nas duas ordens": 0}
for pergunta, opcoes in QUESTOES:
    certa, errada = opcoes[0], opcoes[1]
    a = juiz(pergunta, certa, errada) == 1           # certa na posição 1: acertou se disse 1
    b = juiz(pergunta, errada, certa) == 2           # certa na posição 2: acertou se disse 2
    if a and b:
        placar["certo nas duas ordens"] += 1
    elif a and not b:
        placar["sempre a 1ª posição"] += 1
    elif b and not a:
        placar["sempre a 2ª posição"] += 1
    else:
        placar["errado nas duas ordens"] += 1

print("\nO juiz (Qwen 0.5B) em 20 pares de resposta certa x errada:")
for k, v in placar.items():
    print(f"  {k:<24} {v:>2}  " + "#" * v)
