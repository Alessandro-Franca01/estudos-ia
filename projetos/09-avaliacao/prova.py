# prova.py — Passo 1: uma "prova" de múltipla escolha para o Qwen2.5 0.5B, do jeito dos benchmarks
# Usa o modelo da página 1 (já no cache). RAM: ~3 GB. Tempo: uns 3 minutos.
import math, random
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# 20 perguntas escritas para este projeto. A resposta certa é sempre a 1ª da lista (embaralhamos depois).
QUESTOES = [
    ("Qual é a capital do Brasil?", ["Brasília", "Rio de Janeiro", "São Paulo", "Salvador"]),
    ("Quantos estados tem o Brasil?", ["26", "24", "27", "25"]),
    ("Qual é o maior planeta do Sistema Solar?", ["Júpiter", "Saturno", "Terra", "Netuno"]),
    ("Quanto é 7 vezes 8?", ["56", "54", "58", "64"]),
    ("Qual gás as plantas absorvem na fotossíntese?", ["Gás carbônico", "Oxigênio", "Nitrogênio", "Hélio"]),
    ("Em que continente fica o Egito?", ["África", "Ásia", "Europa", "Oceania"]),
    ("Qual é o maior oceano do mundo?", ["Pacífico", "Atlântico", "Índico", "Ártico"]),
    ("Quem escreveu Dom Casmurro?", ["Machado de Assis", "José de Alencar", "Jorge Amado", "Clarice Lispector"]),
    ("Qual é a fórmula química da água?", ["H2O", "CO2", "O2", "NaCl"]),
    ("Quantos minutos tem uma hora?", ["60", "100", "30", "90"]),
    ("Qual é o idioma oficial do Brasil?", ["Português", "Espanhol", "Inglês", "Tupi"]),
    ("Qual é o maior rio do Brasil em volume de água?", ["Amazonas", "São Francisco", "Paraná", "Tietê"]),
    ("Qual animal é um mamífero?", ["Baleia", "Tubarão", "Sardinha", "Polvo"]),
    ("Quanto é a raiz quadrada de 81?", ["9", "8", "7", "18"]),
    ("Em que ano o Brasil ficou independente de Portugal?", ["1822", "1500", "1889", "1922"]),
    ("Qual linguagem de programação usamos nesta trilha?", ["Python", "Java", "C", "Ruby"]),
    ("Qual é o ponto de ebulição da água ao nível do mar?", ["100 °C", "50 °C", "0 °C", "212 °C"]),
    ("Quantos lados tem um hexágono?", ["6", "5", "8", "7"]),
    ("Qual destes é um número primo?", ["13", "15", "21", "27"]),
    ("Qual órgão bombeia o sangue pelo corpo?", ["Coração", "Pulmão", "Fígado", "Rim"]),
]
LETRAS = "ABCD"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
modelo = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float32).eval()
ids_letras = [tok.encode(l)[0] for l in LETRAS]          # o token de "A", "B", "C" e "D"


def montar(pergunta, opcoes):
    linhas = "\n".join(f"{l}) {o}" for l, o in zip(LETRAS, opcoes))
    msgs = [{"role": "user", "content": f"{pergunta}\n{linhas}\nResponda só com a letra."}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def prova(embaralhar_com):
    """Devolve a nota (acertos) e quantas vezes o modelo escolheu cada letra."""
    rng, acertos, escolhas = random.Random(embaralhar_com), 0, {l: 0 for l in LETRAS}
    for pergunta, opcoes in QUESTOES:
        ordem = opcoes[:]
        rng.shuffle(ordem)
        certa = LETRAS[ordem.index(opcoes[0])]
        with torch.no_grad():
            logits = modelo(tok(montar(pergunta, ordem), return_tensors="pt").input_ids).logits[0, -1]
        escolha = LETRAS[int(logits[ids_letras].argmax())]   # a letra mais provável (como no MMLU)
        acertos += escolha == certa
        escolhas[escolha] += 1
    return acertos, escolhas


def intervalo(k, n, z=1.96):
    """Intervalo de confiança de 95% (Wilson) para k acertos em n questões."""
    p = k / n
    centro = (p + z * z / (2 * n)) / (1 + z * z / n)
    margem = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centro - margem, centro + margem


# Outro jeito de corrigir (usado em vários benchmarks): sem letras. Para cada alternativa escrita,
# mede a probabilidade média que o modelo dá a ela como continuação da pergunta. Vence a mais provável.
def prob_media(pergunta, resposta):
    msgs = [{"role": "user", "content": pergunta}]
    inicio = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)).input_ids
    fim = tok(resposta).input_ids
    ids = torch.tensor([inicio + fim])
    with torch.no_grad():
        logp = modelo(ids).logits[0, :-1].log_softmax(-1)
    alvo = ids[0, len(inicio):]
    return logp[len(inicio) - 1:].gather(1, alvo[:, None]).mean().item()   # média por token


if __name__ == "__main__":
    notas = []
    for semente in range(5):                                   # a MESMA prova, 5 ordens de alternativas
        k, escolhas = prova(semente)
        notas.append(k)
        print(f"Ordem {semente}: {k}/20 = {k / 20:.0%} | letras escolhidas: {escolhas}")

    k = notas[0]
    baixo, alto = intervalo(k, 20)
    print(f"\nSó mudando a ordem das alternativas, a nota variou de {min(notas) / 20:.0%} a {max(notas) / 20:.0%}")
    print(f"Com 20 questões, {k / 20:.0%} tem intervalo de confiança de 95% de {baixo:.0%} a {alto:.0%}")
    b2, a2 = intervalo(k * 25, 500)
    print(f"Com 500 questões e a mesma taxa, seria de {b2:.0%} a {a2:.0%}")

    k = sum(max(opcoes, key=lambda o: prob_media(p, o)) == opcoes[0] for p, opcoes in QUESTOES)
    print(f"\nSem letras (probabilidade de cada resposta): {k}/20 = {k / 20:.0%}  (não depende da ordem)")
