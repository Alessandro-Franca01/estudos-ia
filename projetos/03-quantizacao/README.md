# Projeto 03: o Qwen em 4 precisões
Página: [docs/paginas/03-quantizacao.html](../../docs/paginas/03-quantizacao.html)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python quantizar_na_mao.py   # quantiza um tensor do Qwen2.5 em 8/4/3/2 bits (usa o modelo da página 1)
python comparar_gguf.py      # bf16 x Q8_0 x Q4_K_M x Q2_K: tamanho, perplexidade e respostas
python espiar_gguf.py        # o tipo real de cada tensor dentro dos GGUF
```

Downloads do `comparar_gguf.py`: GGUF Q8_0 (644 MB), Q4_K_M (469 MB) e Q2_K (396 MB), no cache do Hugging Face.
Sem compilador C++ no Windows, o `llama-cpp-python` não instala; para medir velocidade use os executáveis prontos do llama.cpp (variação na página).
