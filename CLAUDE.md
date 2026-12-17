# Estudos e projetos de IA

## Sobre mim
Dev brasileiro, Python, aprendendo IA na prática. Responda em pt-BR simples.
PC: Windows, 12 núcleos de CPU, sem GPU NVIDIA. GPU só pelo Google Colab (T4).

## Regras
- Priorize o que roda de graça: CPU local ou Colab gratuito. Avise antes se algo for pago.
- Só dados públicos ou meus; nada de clonar voz ou dados de terceiros.
- Downloads grandes: diga nome, origem e tamanho antes.
- Ao carregar pesos: prefira .safetensors/.onnx/.gguf; torch.load sempre com weights_only=True.
- Nunca versionar áudios, .ckpt, .onnx, .safetensors (ver .gitignore). Modelos vão para o Hugging Face; aqui só o link.

## Estrutura
- docs/ = site (GitHub Pages). Páginas em docs/paginas/NN-tema.html, visual comum em docs/assets/estilo.css.
- projetos/NN-tema/ = projeto prático de cada página (README + requirements.txt).
- meus-projetos/<nome>/ = projetos reais, README com o que fiz, aprendizados e erros.
- dados/meus-projetos.json = fonte única dos links. Ao mudar, copie para docs/meus-projetos.json.

## Ao criar uma página nova
Teoria enxuta com termos explicados, exemplos reais (links HF + Python curto), teste de fixação com respostas escondidas, projeto prático testado, resumo em 5 linhas + próximo assunto, fontes com link.
