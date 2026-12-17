# dados_compras.py — a tarefa dos Passos 1 e 3: "frase de compra -> JSON"
# Exemplos inventados e gerados por código (sem dados de ninguém).
import json, random, re

INSTRUCAO = ("Extraia da frase o produto, a quantidade, a unidade e o preço total em reais. "
             "Responda só com JSON.")

# unidade "oficial" no JSON  ->  como ela aparece escrita na frase (plural)
UNIDADES = {"kg": "quilos", "l": "litros", "dúzia": "dúzias", "pacote": "pacotes",
            "caixa": "caixas", "lata": "latas", "garrafa": "garrafas"}
TREINO_PRODUTOS = [("arroz", "kg"), ("feijão", "kg"), ("leite", "l"), ("ovos", "dúzia"),
                   ("café", "pacote"), ("tomate", "kg"), ("banana", "dúzia"), ("sabão em pó", "caixa"),
                   ("açúcar", "kg"), ("suco de uva", "l"), ("milho", "lata"), ("água", "garrafa")]
TESTE_PRODUTOS = [("farinha", "kg"), ("azeite", "garrafa"), ("biscoito", "pacote"),
                  ("ervilha", "lata"), ("detergente", "caixa"), ("vinagre", "garrafa"),
                  ("batata", "kg"), ("iogurte", "l"), ("macarrão", "pacote"), ("laranja", "dúzia")]
TREINO_MODELOS = ["Comprei {q} {u} de {p} por {r} reais.",
                  "Paguei R$ {r} em {q} {u} de {p}.",
                  "Levei {q} {u} de {p} no mercado e gastei {r} reais.",
                  "{q} {u} de {p} saíram por R$ {r}."]
TESTE_MODELOS = ["Hoje gastei R$ {r} comprando {q} {u} de {p}.",       # jeitos de escrever que o
                 "Na feira: {p}, {q} {u}, total de {r} reais."]        # treino nunca viu


def exemplo(produto, unidade, modelo, rng):
    q = rng.randint(2, 9)
    preco = round(q * rng.uniform(2, 15), 1)
    r = f"{preco:.2f}".replace(".", ",")                            # 12,50 (jeito brasileiro)
    frase = modelo.format(q=q, u=UNIDADES[unidade], p=produto, r=r)
    resposta = {"produto": produto, "quantidade": q, "unidade": unidade, "preco": preco}
    return frase, json.dumps(resposta, ensure_ascii=False)


def gerar(produtos, modelos, n, semente):
    rng = random.Random(semente)
    return [exemplo(*rng.choice(produtos), rng.choice(modelos), rng) for _ in range(n)]


TREINO = gerar(TREINO_PRODUTOS, TREINO_MODELOS, 80, semente=1)
TESTE = gerar(TESTE_PRODUTOS, TESTE_MODELOS, 12, semente=2)


def mensagens(frase, exemplos=()):
    """Monta o chat: instrução + (opcional) exemplos resolvidos + a frase nova."""
    msgs = [{"role": "system", "content": INSTRUCAO}]
    for f, r in exemplos:
        msgs += [{"role": "user", "content": f}, {"role": "assistant", "content": r}]
    return msgs + [{"role": "user", "content": frase}]


def nota(resposta, esperado):
    """Devolve (leu_json, tudo_certo). Aceita o JSON mesmo com texto ou ``` em volta."""
    achou = re.search(r"\{.*?\}", resposta, re.S)
    try:
        obtido = json.loads(achou.group()) if achou else None
    except json.JSONDecodeError:
        obtido = None
    if not isinstance(obtido, dict):
        return False, False
    esperado = json.loads(esperado)
    try:
        certo = (str(obtido.get("produto", "")).lower() == esperado["produto"]
                 and float(obtido.get("quantidade", -1)) == esperado["quantidade"]
                 and obtido.get("unidade") == esperado["unidade"]
                 and abs(float(obtido.get("preco", -1)) - esperado["preco"]) < 0.01)
    except (TypeError, ValueError):
        certo = False
    return True, certo


if __name__ == "__main__":
    for f, r in TREINO[:3] + TESTE[:3]:
        print(f, "->", r)
