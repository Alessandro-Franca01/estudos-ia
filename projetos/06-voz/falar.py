# falar.py — Passo 1: texto -> voz (TTS) com o MMS-TTS em português, na CPU
# Download na 1ª vez: facebook/mms-tts-por (145 MB). Licença CC-BY-NC 4.0 (uso não comercial).
# Gera voz sintética; não clona a voz de ninguém. Os .wav vão para saida/ (fora do git).
import os, time
import numpy as np
import scipy.io.wavfile as wavfile
import torch
from transformers import VitsModel, AutoTokenizer

FRASES = [
    "O Brasil é o maior país da América do Sul.",
    "A reunião foi marcada para as quinze horas de quinta-feira.",
    "Comprei 3 kg de arroz por R$ 25,90.",             # números e símbolos: veja o que acontece
    "Comprei três quilos de arroz por vinte e cinco reais e noventa centavos.",
]

if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained("facebook/mms-tts-por")
    modelo = VitsModel.from_pretrained("facebook/mms-tts-por").eval()
    taxa = modelo.config.sampling_rate
    print(f"Modelo VITS: {sum(p.numel() for p in modelo.parameters()) / 1e6:.0f} M parâmetros | áudio a {taxa} Hz")

    os.makedirs("saida", exist_ok=True)
    torch.manual_seed(0)                                   # o VITS sorteia a entonação; fixamos a semente
    for i, frase in enumerate(FRASES, 1):
        entrada = tok(frase, return_tensors="pt")
        print(f"\n{i}. {frase}\n   o modelo lê: {tok.decode(entrada.input_ids[0])!r}")
        t = time.perf_counter()
        with torch.no_grad():
            onda = modelo(**entrada).waveform[0].numpy()
        gasto = time.perf_counter() - t
        duracao = len(onda) / taxa
        wavfile.write(f"saida/frase{i}.wav", taxa, (onda * 32767).clip(-32768, 32767).astype(np.int16))
        print(f"   {duracao:.1f} s de áudio em {gasto:.2f} s -> {duracao / gasto:.0f}x mais rápido que o tempo real"
              f" | saida/frase{i}.wav")
