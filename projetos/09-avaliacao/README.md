# Projeto 09: aplicar uma prova e testar o juiz
Página: [docs/paginas/09-avaliacao.html](../../docs/paginas/09-avaliacao.html)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python prova.py   # 20 questões de múltipla escolha: viés de posição, intervalo de confiança, 2 jeitos de corrigir
python juiz.py    # o Qwen como juiz, com as respostas nas duas ordens
```

Usa o Qwen2.5-0.5B-Instruct da página 1 (988 MB, já no cache). RAM: ~3 GB. As 20 questões foram escritas para este projeto.
