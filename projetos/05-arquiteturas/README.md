# Projeto 05: o Transformer do Qwen por dentro
Página: [docs/paginas/05-arquiteturas.html](../../docs/paginas/05-arquiteturas.html)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python anatomia.py         # peças do Qwen2.5 0.5B e onde estão os parâmetros
python atencao_na_mao.py   # refaz a atenção da camada 0 na mão e acha a cabeça que liga "ele" a "gato"
python kv_cache.py         # geração com e sem KV cache, e o tamanho do cache
```

Usa o Qwen2.5-0.5B-Instruct da página 1 (988 MB, já no cache do Hugging Face). Nenhum download novo. RAM: ~3 GB.
