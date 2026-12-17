# Projeto 06: o computador fala e ouve
Página: [docs/paginas/06-voz.html](../../docs/paginas/06-voz.html)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python falar.py   # TTS: 4 frases viram .wav em saida/ (MMS-TTS português, 145 MB)
python ouvir.py   # STT: Whisper tiny, base e small transcrevem os .wav e medem o WER
```

Downloads na 1ª vez: facebook/mms-tts-por (145 MB, licença CC-BY-NC 4.0), openai/whisper-tiny (151 MB),
whisper-base (290 MB) e whisper-small (967 MB), no cache do Hugging Face. RAM: ~2 GB.
Os áudios ficam em `saida/` (fora do git). Voz sintética; nada de clonar voz de ninguém.
