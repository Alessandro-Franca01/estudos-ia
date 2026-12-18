# Projeto 07: escolher um modelo pelo Python
Página: [docs/paginas/07-ecossistema.html](../../docs/paginas/07-ecossistema.html)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python explorar_hub.py   # mais baixados, GGUF de um modelo e a "bula" (licença, gated, tamanho)
python cabe_na_ram.py    # quais GGUF do Qwen2.5 7B cabem na RAM deste PC (com KV cache)
```

Sem download de modelo: só consultas à API pública do Hugging Face e um `config.json` de ~1 KB. Sem conta nem token.
