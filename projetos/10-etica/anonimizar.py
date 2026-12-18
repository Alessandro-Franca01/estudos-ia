# anonimizar.py — Passo 1: tirar dados pessoais de um texto ANTES de mandar para uma API
# Só regras (regex) e a conta do dígito do CPF. Sem modelo, sem download.
# O texto é inventado; o CPF 111.444.777-35 é o exemplo clássico usado em tutoriais.
import re

TEXTO = """Olá, sou Mariana Souza, CPF 111.444.777-35, moro na Rua das Flores, 120, CEP 01000-000.
Meu e-mail é mariana.souza@exemplo.com e o celular é (00) 90000-0000.
O pedido 123.456.789-00 chegou quebrado. A empresa (CNPJ 11.222.333/0001-81) não respondeu."""


def cpf_valido(numero):
    """Confere os 2 dígitos verificadores: separa CPF de verdade de um número qualquer no formato."""
    d = [int(c) for c in re.sub(r"\D", "", numero)]
    if len(d) != 11 or len(set(d)) == 1:
        return False
    for pos in (9, 10):
        soma = sum(d[i] * (pos + 1 - i) for i in range(pos))
        if (soma * 10 % 11) % 10 != d[pos]:
            return False
    return True


REGRAS = [
    ("EMAIL", r"[\w.+-]+@[\w-]+\.[\w.]+"),
    ("CNPJ", r"\b\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}\b"),
    ("CPF", r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b"),
    ("TELEFONE", r"\(?\b\d{2}\)?\s?9?\d{4}-\d{4}\b"),
    ("CEP", r"\b\d{5}-\d{3}\b"),
]


def anonimizar(texto):
    achados = []
    for rotulo, padrao in REGRAS:
        def trocar(m):
            if rotulo == "CPF" and not cpf_valido(m.group()):
                return m.group()                  # formato de CPF, mas dígito errado: não é CPF
            achados.append((rotulo, m.group()))
            return f"[{rotulo}]"
        texto = re.sub(padrao, trocar, texto)
    return texto, achados


limpo, achados = anonimizar(TEXTO)
print("ANTES:\n" + TEXTO)
print("\nDEPOIS:\n" + limpo)
print("\nTrocados:", ", ".join(f"{r} ({len(v)} caracteres)" for r, v in achados))
print("Ficaram no texto: o nome e o endereço. Regex não entende o que é nome de pessoa.")
