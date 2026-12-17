# Projeto 01: um LLM por dentro
Página: [docs/paginas/01-fundamentos.html](../../docs/paginas/01-fundamentos.html)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python mini_treino.py      # mini-modelo de letras treinado do zero (sem download)
python tokens.py           # tokenizador do Qwen2.5 (~11 MB)
python proximo_token.py    # Qwen2.5-0.5B-Instruct na CPU (~1 GB de download, ~3 GB de RAM)
```

Pouca RAM? Em `proximo_token.py`, troque `DTYPE = torch.float32` por `torch.bfloat16`.
O modelo fica no cache do Hugging Face (`%USERPROFILE%\.cache\huggingface`), fora do repositório.
