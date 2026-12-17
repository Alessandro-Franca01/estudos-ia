# Projeto 04: adaptar o Qwen sem trocar de modelo
Página: [docs/paginas/04-adaptar.html](../../docs/paginas/04-adaptar.html)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python prompt.py   # zero-shot x few-shot na tarefa "frase de compra -> JSON"
python rag.py      # RAG mínimo: busca o trecho de um regulamento inventado e põe no prompt
python lora.py     # treina um adaptador LoRA na CPU (~3 min) e testa sem exemplos no prompt
```

Usa o Qwen2.5-0.5B-Instruct da página 1 (988 MB, já no cache do Hugging Face). Nenhum download novo.
`dados_compras.py` gera as frases de treino e de teste (inventadas). O adaptador vai para `saida/` (fora do git).
RAM: ~3 GB (prompt e RAG) e pico de ~7,5 GB (LoRA; com pouca RAM, baixe TAM_LOTE para 4).
