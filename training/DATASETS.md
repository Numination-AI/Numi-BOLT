# Fuentes del corpus inicial de Numi-BOLT

El repositorio contiene el descargador, no copias de los datasets. Al ejecutarlo, los datos se descargan directamente desde Hugging Face al directorio temporal configurado.

| Etapa | Dataset | Uso | Licencia indicada por el dataset |
|---|---|---|---|
| Preentrenamiento | [SmolLM-Corpus / Cosmopedia v2](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) | Texto educativo en inglés | ODC-BY |
| Preentrenamiento | [Wikimedia Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), configuración 20231101.es | Texto enciclopédico en español | CC-BY-SA-3.0 / GFDL |
| Preentrenamiento | [CodeAlpaca-20k](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k) | Instrucciones y respuestas de código | CC-BY-4.0 |
| SFT | [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1) | Pares de conversación en español e inglés | Apache-2.0 |

## Ejecutar

```bash
python -m pip install -r training/requirements.txt
python training/download_public_corpus.py --out /kaggle/tmp/bolt-data
```

El resultado queda separado por etapa:

- `/kaggle/tmp/bolt-data/pretrain/`: archivos JSONL para `training/train.py`.
- `/kaggle/tmp/bolt-data/sft/`: archivos JSONL para `training/sft.py`.
- `/kaggle/tmp/bolt-data/manifest.json`: conteos y fuentes usadas.

Los valores predeterminados limitan el corpus a 25 millones de caracteres, 50.000 documentos y 12.000 ejemplos SFT para controlar disco y memoria. Se puede aumentar con los argumentos de línea de comandos, siempre revisando las licencias, términos de uso, atribución y condiciones aplicables de cada fuente.

## Limitación importante

Este corpus de arranque permite validar y empezar experimentos pequeños. No es un conjunto de datos suficiente para afirmar que Numi-BOLT ya tiene calidad de producto. Para una versión seria habrá que ampliar y auditar datos de programación, matemáticas, español, inglés e instrucciones, revisar deduplicación y contaminación de evaluaciones, y mantener la procedencia/licencia de cada fuente.
