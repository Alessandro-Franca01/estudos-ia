# ouvir.py — Passo 2: voz -> texto (STT) com o Whisper, ouvindo os áudios do Passo 1
# Downloads na 1ª vez: whisper-tiny (151 MB), whisper-base (290 MB), whisper-small (967 MB).
import re, time
import numpy as np
import scipy.io.wavfile as wavfile
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from falar import FRASES        # o texto original de cada áudio (só importa a lista; não gera de novo)


def palavras(t):
    return re.sub(r"[^\w\s]", " ", t.lower()).split()


def wer(ref, hip):
    """Taxa de erro de palavras: (trocas + faltas + sobras) / palavras do original."""
    r, h = palavras(ref), palavras(hip)
    d = list(range(len(h) + 1))                          # distância de edição, linha a linha
    for i in range(1, len(r) + 1):
        ant, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            ant, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, ant + (r[i - 1] != h[j - 1]))
    return d[len(h)] / len(r)


audios = []
for i in range(1, len(FRASES) + 1):
    taxa, onda = wavfile.read(f"saida/frase{i}.wav")
    audios.append(onda.astype(np.float32) / 32768)       # Whisper quer números entre -1 e 1, a 16 kHz

for nome in ["openai/whisper-tiny", "openai/whisper-base", "openai/whisper-small"]:
    proc = WhisperProcessor.from_pretrained(nome)
    modelo = WhisperForConditionalGeneration.from_pretrained(nome).eval()
    n = sum(p.numel() for p in modelo.parameters()) / 1e6
    print(f"\n=== {nome} ({n:.0f} M parâmetros)")
    erros, t = [], time.perf_counter()
    for frase, onda in zip(FRASES, audios):
        mel = proc(onda, sampling_rate=16000, return_tensors="pt").input_features
        with torch.no_grad():
            ids = modelo.generate(mel, language="pt", task="transcribe")
        texto = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
        erros.append(wer(frase, texto))
        print(f"  WER {erros[-1]:4.0%} | {texto}")
    duracao = sum(len(a) for a in audios) / 16000
    gasto = time.perf_counter() - t
    print(f"  WER médio {np.mean(erros):.0%} | {duracao:.0f} s de áudio em {gasto:.1f} s")

print(f"\nO que entra no Whisper: espectrograma mel {tuple(mel.shape)} = 80 faixas de frequência x 3000 "
      "fatias de 10 ms (30 s; o áudio curto é completado com silêncio)")
