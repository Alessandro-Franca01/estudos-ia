# cabe_na_ram.py — Passo 2: qual GGUF de um modelo cabe no meu PC?
# Lê os tamanhos pela API e baixa só o config.json (~1 KB) para calcular o KV cache (página 5).
import ctypes, json
from huggingface_hub import HfApi, hf_hub_download

REPO_GGUF = "bartowski/Qwen2.5-7B-Instruct-GGUF"
REPO_ORIGINAL = "Qwen/Qwen2.5-7B-Instruct"
CONTEXTO = 8192          # tokens de conversa que você quer usar
FOLGA_GB = 4             # Windows, navegador e o próprio programa


class Memoria(ctypes.Structure):          # GlobalMemoryStatusEx: RAM total e livre no Windows
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("total", ctypes.c_ulonglong), ("livre", ctypes.c_ulonglong)] + \
               [(f"x{i}", ctypes.c_ulonglong) for i in range(5)]


m = Memoria(dwLength=ctypes.sizeof(Memoria))
ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
ram_total, ram_livre = m.total / 1e9, m.livre / 1e9
print(f"Seu PC: {ram_total:.1f} GB de RAM, {ram_livre:.1f} GB livres agora")

c = json.load(open(hf_hub_download(REPO_ORIGINAL, "config.json")))
d = c["hidden_size"] // c["num_attention_heads"]
kv_gb = 2 * c["num_hidden_layers"] * c["num_key_value_heads"] * d * 2 * CONTEXTO / 1e9   # K e V em 16 bits
print(f"KV cache com {CONTEXTO} tokens: {kv_gb:.2f} GB "
      f"({c['num_hidden_layers']} camadas, {c['num_key_value_heads']} cabeças K/V de {d})")

limite = ram_total - FOLGA_GB
print(f"\nCabe se arquivo + KV cache <= {limite:.1f} GB (RAM total - {FOLGA_GB} GB de folga)\n")
info = HfApi().model_info(REPO_GGUF, files_metadata=True)
arquivos = sorted((s.size / 1e9, s.rfilename) for s in info.siblings if s.rfilename.endswith(".gguf"))
for gb, nome in arquivos:
    total = gb + kv_gb
    marca = ("cabe agora" if total <= ram_livre - 1 else          # 1 GB de margem sobre a RAM livre
             "cabe se fechar programas" if total <= limite else "NÃO cabe")
    print(f"  {nome:<45} {gb:5.1f} GB + KV = {total:5.1f} GB  {marca}")
