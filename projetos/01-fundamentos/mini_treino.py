# mini_treino.py — um "mini-LLM" de letras, treinado do zero na CPU
# Mostra: modelo = arquitetura + pesos, perda caindo, próximo "token" e temperatura.
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

torch.manual_seed(42)
os.makedirs("saida", exist_ok=True)

# Texto de treino: "Canção do Exílio", de Gonçalves Dias (1843, domínio público)
TEXTO = """Minha terra tem palmeiras,
Onde canta o Sabiá;
As aves, que aqui gorjeiam,
Não gorjeiam como lá.

Nosso céu tem mais estrelas,
Nossas várzeas têm mais flores,
Nossos bosques têm mais vida,
Nossa vida mais amores.

Em cismar, sozinho, à noite,
Mais prazer encontro eu lá;
Minha terra tem palmeiras,
Onde canta o Sabiá.

Minha terra tem primores,
Que tais não encontro eu cá;
Em cismar sozinho, à noite,
Mais prazer encontro eu lá;
Minha terra tem palmeiras,
Onde canta o Sabiá.

Não permita Deus que eu morra,
Sem que eu volte para lá;
Sem que desfrute os primores
Que não encontro por cá;
Sem qu'inda aviste as palmeiras,
Onde canta o Sabiá.
"""

# 1) Tokenizador: aqui cada LETRA é um token (os LLMs de verdade usam pedaços de palavra)
letras = sorted(set(TEXTO))
para_id = {c: i for i, c in enumerate(letras)}
para_letra = {i: c for c, i in para_id.items()}
codificar = lambda s: [para_id[c] for c in s]
decodificar = lambda ids: "".join(para_letra[i] for i in ids)
V = len(letras)
print(f"Vocabulário: {V} tokens (letras diferentes)")
print("Exemplo:", repr("Sabiá"), "->", codificar("Sabiá"))

# 2) Exemplos de treino: 4 letras de contexto -> qual é a próxima
CONTEXTO = 4
dados = torch.tensor(codificar(TEXTO))
X = torch.stack([dados[i:i + CONTEXTO] for i in range(len(dados) - CONTEXTO)])
Y = dados[CONTEXTO:]
print(f"Exemplos de treino: {len(X)}  (ex.: {decodificar(X[0].tolist())!r} -> {decodificar([Y[0].item()])!r})")

# 3) Arquitetura (o "molde")
class MiniLM(nn.Module):
    def __init__(self, vocab, dim=24, oculta=128):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)                  # cada token vira um vetor de 24 números
        self.oculta = nn.Linear(CONTEXTO * dim, oculta)
        self.saida = nn.Linear(oculta, vocab)                # uma "nota" (logit) para cada token possível
    def forward(self, ids):                                  # ids: (lote, CONTEXTO)
        x = self.emb(ids).flatten(1)
        return self.saida(torch.tanh(self.oculta(x)))

modelo = MiniLM(V)
print("\nPesos do modelo (nome -> forma):")
for nome, p in modelo.state_dict().items():
    print(f"  {nome:<16} {tuple(p.shape)}")
n_param = sum(p.numel() for p in modelo.parameters())
print(f"Total: {n_param:,} parâmetros".replace(",", "."))

@torch.no_grad()
def gerar(inicio, n=60, temperatura=1.0):
    ids = codificar(inicio)
    for _ in range(n):
        logits = modelo(torch.tensor([ids[-CONTEXTO:]]))[0]
        if temperatura == 0:                                 # sempre o mais provável
            prox = int(logits.argmax())
        else:
            probs = F.softmax(logits / temperatura, dim=-1)
            prox = int(torch.multinomial(probs, 1))
        ids.append(prox)
    return decodificar(ids)

INICIO = "Minh"
print("\nANTES do treino (pesos aleatórios):")
print(" ", repr(gerar(INICIO, 50)))

# 4) Treino: prever a próxima letra, medir o erro (perda) e ajustar os pesos
otim = torch.optim.Adam(modelo.parameters(), lr=3e-3)
print(f"\nPerda de um chute aleatório: ln({V}) = {torch.log(torch.tensor(float(V))):.2f}")
for passo in range(1, 801):
    perda = F.cross_entropy(modelo(X), Y)                    # quão errado o modelo está
    otim.zero_grad()
    perda.backward()                                         # gradiente: para que lado mexer cada peso
    otim.step()                                              # mexe um pouquinho
    if passo in (1, 50, 100, 200, 400, 800):
        print(f"  passo {passo:>4}  perda {perda.item():.3f}")

# 5) Próximo token: as probabilidades que o modelo dá
modelo.eval()
frase = "Minha terra tem "
with torch.no_grad():
    probs = F.softmax(modelo(torch.tensor([codificar(frase[-CONTEXTO:])]))[0], dim=-1)
top = torch.topk(probs, 3)
print(f"\nDepois de {frase!r}, as 3 letras mais prováveis:")
for p, i in zip(top.values, top.indices):
    print(f"  {decodificar([int(i)])!r:<6} {p.item():.1%}")

# 6) Gerar com temperaturas diferentes
for t in (0, 0.8, 1.5):
    torch.manual_seed(1)
    print(f"\nTemperatura {t}:")
    print(" ", repr(gerar(INICIO, 60, t)))

# 7) Salvar os pesos (página 2: formatos)
save_file(modelo.state_dict(), "saida/mini_lm.safetensors")
kb = os.path.getsize("saida/mini_lm.safetensors") / 1024
print(f"\nPesos salvos: saida/mini_lm.safetensors = {kb:.1f} KB ({n_param:,} parâmetros x 4 bytes)".replace(",", "."))
