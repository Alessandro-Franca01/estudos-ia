# rag.py — Passo 2: RAG mínimo. Busca o trecho certo num documento e põe no prompt.
# O documento é inventado: o modelo NUNCA viu essas regras no treino. Sem download novo.
import math, re, unicodedata
from collections import Counter
from prompt import carregar, responder

DOCUMENTO = """
Horário: a Biblioteca Comunitária Vila Esperança abre de terça a sábado, das 9h às 18h. Fecha aos domingos, segundas e feriados.
Empréstimo: cada pessoa pode levar até 3 livros por vez, pelo prazo de 14 dias. Dá para renovar uma vez no balcão.
Multa: o atraso custa R$ 0,50 por livro por dia. Com multa em aberto, não se faz novo empréstimo.
Cadastro: para fazer a carteirinha, traga documento com foto e comprovante de endereço. A carteirinha é gratuita.
Doações: aceitamos livros em bom estado às quartas-feiras. Não aceitamos enciclopédias nem livros didáticos vencidos.
Computadores: há 4 computadores para uso livre, com limite de 1 hora por pessoa por dia.
Eventos: toda primeira sexta-feira do mês tem clube de leitura às 19h, aberto ao público.
"""
TRECHOS = [t.strip() for t in DOCUMENTO.strip().split("\n")]          # 1 trecho por linha
PALAVRAS_VAZIAS = set("a o as os de da do das dos e é em no na um uma por para pelo pela "
                      "com que se ao à qual quanto quantos quantas como posso pode eu".split())


def palavras(texto):
    sem_acento = unicodedata.normalize("NFKD", texto.lower()).encode("ascii", "ignore").decode()
    return [p for p in re.findall(r"[a-z0-9]+", sem_acento) if p not in PALAVRAS_VAZIAS]


# Busca por palavras com peso (ideia do TF-IDF): palavra rara no documento vale mais.
docs = [Counter(palavras(t)) for t in TRECHOS]
idf = {p: math.log(len(docs) / sum(p in d for d in docs)) + 1 for d in docs for p in d}


def buscar(pergunta, k=1):
    pontos = [sum(idf.get(p, 0) * min(d[p], 1) for p in set(palavras(pergunta))) for d in docs]
    melhores = sorted(range(len(TRECHOS)), key=lambda i: -pontos[i])[:k]
    return [TRECHOS[i] for i in melhores]


PERGUNTAS = ["Quantos livros posso levar emprestados e por quanto tempo?",
             "Quanto custa a multa por atraso?",
             "A biblioteca abre no domingo?",
             "A biblioteca tem estacionamento?"]                               # não está no texto

if __name__ == "__main__":
    tok, modelo = carregar()
    for pergunta in PERGUNTAS:
        print(f"PERGUNTA: {pergunta}")
        sem = responder(tok, modelo, [{"role": "user", "content":
                        f"Na Biblioteca Comunitária Vila Esperança: {pergunta}"}], max_tokens=50)
        print(f"  SEM RAG: {sem}")
        contexto = "\n".join(buscar(pergunta))
        print(f"  trecho achado: {contexto[:70]}...")
        sistema = ("Você responde dúvidas sobre a biblioteca usando SÓ o texto abaixo. Responda em "
                   "uma frase curta, copiando os números do texto. Se o texto não disser, "
                   "responda: Não sei.\n\n" + contexto)
        com = responder(tok, modelo, [{"role": "system", "content": sistema},
                                      {"role": "user", "content": pergunta}], max_tokens=50)
        print(f"  COM RAG: {com}\n")
