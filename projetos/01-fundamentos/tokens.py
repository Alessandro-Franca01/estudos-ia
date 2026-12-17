# tokens.py — como um LLM de verdade "lê" o texto (baixa só o tokenizador, ~11 MB)
from transformers import AutoTokenizer

NOME = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(NOME)
print(f"Tokenizador de {NOME}: vocabulário de {len(tok):,} tokens\n".replace(",", "."))

frases = {
    "português": "A inteligência artificial está mudando o desenvolvimento de software.",
    "inglês": "Artificial intelligence is changing software development.",
    "código": "def soma(a, b):\n    return a + b",
}
for idioma, frase in frases.items():
    ids = tok.encode(frase)
    pedacos = [tok.decode([i]) for i in ids]
    print(f"[{idioma}] {len(frase)} caracteres -> {len(ids)} tokens")
    print("  IDs    :", ids)
    print("  pedaços:", pedacos, "\n")

# O "modelo de chat" recebe um texto com marcações especiais (chat template)
mensagens = [
    {"role": "system", "content": "Você é um assistente útil."},
    {"role": "user", "content": "Oi!"},
]
texto = tok.apply_chat_template(mensagens, tokenize=False, add_generation_prompt=True)
print("O que o modelo de chat realmente recebe:")
print(texto)
