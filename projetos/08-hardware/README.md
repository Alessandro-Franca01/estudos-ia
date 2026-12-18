# Projeto 08: medir o seu PC
Página: [docs/paginas/08-hardware.html](../../docs/paginas/08-hardware.html)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python memoria.py      # banda da RAM e teto de tokens/s para vários modelos (sem download)
python velocidade.py   # Qwen2.5 0.5B: ler o prompt x gerar, com 1 a 12 threads
```

Usa o Qwen2.5-0.5B-Instruct da página 1 (988 MB, já no cache). RAM: ~3 GB. Feche programas para medir melhor.
