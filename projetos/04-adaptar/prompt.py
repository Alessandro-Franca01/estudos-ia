# prompt.py — Passo 1: adaptar só com o prompt (zero-shot x few-shot)
# Usa o Qwen2.5-0.5B-Instruct da página 1 (se não tiver, baixa 988 MB). RAM: ~3 GB.
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from dados_compras import TREINO, TESTE, mensagens, nota

MODELO = "Qwen/Qwen2.5-0.5B-Instruct"


def carregar():
    tok = AutoTokenizer.from_pretrained(MODELO)
    modelo = AutoModelForCausalLM.from_pretrained(MODELO, dtype=torch.float32)
    return tok, modelo.eval()


def responder(tok, modelo, msgs, max_tokens=60):
    texto = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    entrada = tok(texto, return_tensors="pt")
    with torch.no_grad():
        saida = modelo.generate(**entrada, max_new_tokens=max_tokens, do_sample=False,
                                pad_token_id=tok.eos_token_id)
    return tok.decode(saida[0, entrada.input_ids.shape[1]:], skip_special_tokens=True).strip()


def avaliar(tok, modelo, nome, exemplos=(), mostrar=2, erros=False):
    t, leu, certos = time.perf_counter(), 0, 0
    for i, (frase, esperado) in enumerate(TESTE):
        resposta = responder(tok, modelo, mensagens(frase, exemplos))
        j, c = nota(resposta, esperado)
        leu, certos = leu + j, certos + c
        if i < mostrar or (erros and not c):
            print(f"  {frase}\n    -> {resposta!r}  {'OK' if c else 'ERRO'}")
    n = len(TESTE)
    print(f"{nome}: JSON lido {leu}/{n} | tudo certo {certos}/{n} | {time.perf_counter() - t:.0f} s\n")
    return certos


if __name__ == "__main__":
    tok, modelo = carregar()
    print("Esperado no 1º teste:", TESTE[0][1], "\n")
    print("== Zero-shot: só a instrução")
    avaliar(tok, modelo, "Zero-shot")
    print("== Few-shot: instrução + 3 exemplos resolvidos")
    avaliar(tok, modelo, "Few-shot (3 exemplos)", exemplos=TREINO[:3], erros=True)
    def tamanho(msgs):
        return len(tok(tok.apply_chat_template(msgs, tokenize=False)).input_ids)
    curto, longo = tamanho(mensagens(TESTE[0][0])), tamanho(mensagens(TESTE[0][0], TREINO[:3]))
    print(f"Tamanho do prompt: {curto} tokens (zero-shot) x {longo} tokens (few-shot)")
