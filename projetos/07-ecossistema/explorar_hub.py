# explorar_hub.py — Passo 1: procurar modelos no Hugging Face Hub pelo Python (sem baixar pesos)
# Só consultas à API pública. Não precisa de conta nem de token.
from huggingface_hub import HfApi

api = HfApi()

# 1) Os modelos de geração de texto mais baixados no último mês
print("Mais baixados (text-generation):")
for m in api.list_models(pipeline_tag="text-generation", sort="downloads", limit=8):
    print(f"  {m.id:<45} {m.downloads:>12,} downloads".replace(",", "."))

# 2) Repositórios GGUF (para llama.cpp, Ollama, LM Studio) do Qwen2.5 de 7B
print("\nGGUF do Qwen2.5 7B Instruct, mais baixados:")
for m in api.list_models(search="Qwen2.5-7B-Instruct", filter="gguf", sort="downloads", limit=5):
    print(f"  {m.id:<50} {m.downloads:>10,}".replace(",", "."))

# 3) A "bula" de um modelo: licença, tarefa, se exige aceite (gated) e os arquivos
for repo in ["Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct", "google/gemma-3-4b-it"]:
    info = api.model_info(repo, files_metadata=True)
    dados = info.card_data or {}
    pesos = [s for s in info.siblings if s.rfilename.endswith((".safetensors", ".bin", ".gguf"))]
    total = sum(s.size or 0 for s in pesos) / 1e9
    print(f"\n{repo}")
    print(f"  licença: {dados.get('license')} | tarefa: {info.pipeline_tag} | gated (pede aceite): {info.gated}")
    print(f"  {len(pesos)} arquivos de pesos, {total:.1f} GB | formatos: "
          f"{sorted({s.rfilename.rsplit('.', 1)[1] for s in pesos})}")
