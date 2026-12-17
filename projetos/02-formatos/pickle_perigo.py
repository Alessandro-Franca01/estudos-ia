# pickle_perigo.py — por que pickle de estranhos é perigoso (demo INOFENSIVA)
import torch

class Surpresa:
    # __reduce__ diz ao pickle "para recriar este objeto, chame esta função"
    def __reduce__(self):
        return (print, ("!!! Código executado só por carregar o arquivo !!!",))

torch.save({"pesos": torch.zeros(3), "extra": Surpresa()}, "saida/suspeito.pt")

print("1) Carregando com weights_only=True (padrão desde o PyTorch 2.6):")
try:
    torch.load("saida/suspeito.pt", weights_only=True)
except Exception as e:
    print("   Bloqueado ->", type(e).__name__)

print("2) Carregando com weights_only=False (modo antigo, confia em tudo):")
torch.load("saida/suspeito.pt", weights_only=False)
print("   Viu a frase acima? Ali poderia estar qualquer comando.")
