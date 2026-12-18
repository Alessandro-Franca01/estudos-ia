# Projeto 10: anonimizar e medir um viés
Página: [docs/paginas/10-etica.html](../../docs/paginas/10-etica.html)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python anonimizar.py   # troca CPF, CNPJ, e-mail, telefone e CEP por etiquetas (sem modelo)
python vies.py         # "ele" x "ela" no Qwen2.5 0.5B para 10 atividades, em 2 frases
```

Dados inventados (CPF e CNPJ de exemplo de tutoriais, DDD 00, domínio exemplo.com). O Passo 2 usa o Qwen2.5-0.5B-Instruct da página 1 (já no cache). RAM: ~3 GB.
