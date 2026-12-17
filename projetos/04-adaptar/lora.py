# lora.py — Passo 3: ensinar o formato com LoRA, sem exemplos no prompt
# Treina só os adaptadores (~1% dos pesos) na CPU. RAM: pico de ~7,5 GB. Tempo: uns 4 minutos.
import os, random, time
import torch
from peft import LoraConfig, get_peft_model
from prompt import carregar, avaliar, responder
from dados_compras import TREINO, mensagens

torch.manual_seed(0)
tok, modelo = carregar()

# 1) Pendura matrizes pequenas (A e B, posto 8) ao lado das camadas lineares do modelo
config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, task_type="CAUSAL_LM",
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                    "gate_proj", "up_proj", "down_proj"])
modelo = get_peft_model(modelo, config)
treina = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
total = sum(p.numel() for p in modelo.parameters())
print(f"Pesos treináveis: {treina:,} de {total:,} ({treina / total:.2%})".replace(",", "."))


# 2) Cada exemplo vira tokens. A perda só conta na RESPOSTA (o prompt fica com -100)
def preparar(frase, resposta):
    prompt = tok.apply_chat_template(mensagens(frase), tokenize=False, add_generation_prompt=True)
    ids_p = tok(prompt).input_ids
    ids_r = tok(resposta + "<|im_end|>").input_ids
    return ids_p + ids_r, [-100] * len(ids_p) + ids_r


def lote(exemplos):
    maior = max(len(ids) for ids, _ in exemplos)
    ids = [x + [tok.pad_token_id] * (maior - len(x)) for x, _ in exemplos]
    rot = [y + [-100] * (maior - len(y)) for _, y in exemplos]
    mask = [[1] * len(x) + [0] * (maior - len(x)) for x, _ in exemplos]
    return torch.tensor(ids), torch.tensor(rot), torch.tensor(mask)


dados = [preparar(f, r) for f, r in TREINO]
otimizador = torch.optim.AdamW([p for p in modelo.parameters() if p.requires_grad], lr=5e-4)
EPOCAS, TAM_LOTE = 2, 8

# 3) O mesmo laço de treino da página 1: perda -> backward -> passo
modelo.train()
t, passo = time.perf_counter(), 0
for epoca in range(EPOCAS):
    random.Random(epoca).shuffle(dados)
    for i in range(0, len(dados), TAM_LOTE):
        ids, rot, mask = lote(dados[i:i + TAM_LOTE])
        perda = modelo(input_ids=ids, attention_mask=mask, labels=rot).loss
        perda.backward()
        otimizador.step()
        otimizador.zero_grad()
        passo += 1
        if passo % 2 == 1 or passo == EPOCAS * len(dados) // TAM_LOTE:
            print(f"passo {passo:2d}  perda {perda.item():.3f}  ({time.perf_counter() - t:.0f} s)")
modelo.eval()

# 4) Teste nas frases que o treino nunca viu, SEM exemplos no prompt
print("\n== Depois do LoRA (zero-shot)")
avaliar(tok, modelo, "LoRA zero-shot", erros=True)

# 5) O adaptador é um arquivo pequeno, separado do modelo original
modelo.save_pretrained("saida/adaptador")
mb = os.path.getsize("saida/adaptador/adapter_model.safetensors") / 1e6
print(f"Adaptador salvo: saida/adaptador/adapter_model.safetensors ({mb:.1f} MB)")

# 6) O modelo ainda sabe conversar? Mesma pergunta com e sem o adaptador
pergunta = [{"role": "user", "content": "Em uma frase: o que é um gato?"}]
print("\nCom adaptador:", responder(tok, modelo, pergunta, max_tokens=30))
with modelo.disable_adapter():
    print("Sem adaptador:", responder(tok, modelo, pergunta, max_tokens=30))
