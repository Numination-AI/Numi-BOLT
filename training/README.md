# Numi-BOLT — entrenamiento en Kaggle

El entrenamiento parte de pesos inicializados aleatoriamente. No descarga ni reutiliza checkpoints de otros modelos. El tokenizador también se entrena desde cero con el entrenador C++ del repositorio.

## 1. Actualizar el repositorio

Como el repositorio es público:

```python
%cd /kaggle/working/Numi-BOLT
!git pull --ff-only origin main
!pip install -q -r training/requirements.txt
```

Activa el acelerador **GPU x2** en Kaggle y comprueba:

```python
import torch
print("CUDA:", torch.cuda.is_available())
print("GPU:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
```

## 2. Descargar el corpus público

No hace falta subir datasets manualmente ni guardarlos en GitHub. El descargador trae muestras acotadas desde Hugging Face y las guarda en almacenamiento temporal:

```python
!python training/download_public_corpus.py \
  --out /kaggle/tmp/bolt-data \
  --max-pretrain-chars 25000000 \
  --max-pretrain-docs 50000 \
  --max-sft-examples 12000
```

Fuentes incluidas:
- SmolLM-Corpus / Cosmopedia v2: contenido educativo en inglés.
- Wikimedia Wikipedia, configuración española: texto en español.
- CodeAlpaca-20k: instrucciones y respuestas de programación.
- OpenAssistant OASST1: pares de conversación en español e inglés para SFT.

El descargador separa preentrenamiento y SFT. Revisa `/kaggle/tmp/bolt-data/manifest.json` para ver cuántos ejemplos se obtuvieron realmente. Las licencias y atribuciones están documentadas en [DATASETS.md](DATASETS.md).

El corpus inicial sirve para comprobar el flujo y hacer experimentos pequeños. No basta para afirmar que el modelo tiene calidad de producción.

## 3. Compilar el tokenizador C++

```python
!cmake -S . -B /kaggle/tmp/bolt-build -DCMAKE_BUILD_TYPE=Release
!cmake --build /kaggle/tmp/bolt-build --parallel 2
```

Crear una muestra para la primera prueba:

```python
!python training/prepare_tokenizer_sample.py \
  --input /kaggle/tmp/bolt-data/pretrain \
  --output /kaggle/tmp/tokenizer_sample.txt \
  --max-chars 100000 \
  --seed 20261230
```

Entrenar el tokenizador pequeño de prueba:

```python
! /kaggle/tmp/bolt-build/numi_tokenizer_train \
  /kaggle/tmp/tokenizer_sample.txt \
  /kaggle/working/numi_tokenizer_smoke.json \
  1024 2
```

**1024 tokens es solo para el smoke test**, no es el vocabulario final recomendado. El entrenador BPE actual recalcula frecuencias en cada fusión; no le pases millones de caracteres ni pidas un vocabulario grande sin medir antes el tiempo y la memoria. El mismo tokenizador definitivo debe usarse en preentrenamiento, SFT e inferencia.

## 4. Probar el pipeline con dos GPU

```python
!torchrun --standalone --nproc_per_node=2 \
  training/train.py \
  --data /kaggle/tmp/bolt-data/pretrain \
  --tokenizer /kaggle/working/numi_tokenizer_smoke.json \
  --out /kaggle/working/bolt-smoke \
  --steps 5 \
  --seq-len 128 \
  --batch-size 1 \
  --grad-accum 1 \
  --hidden 128 \
  --intermediate 352 \
  --layers 2 \
  --heads 4 \
  --kv-heads 2 \
  --warmup-steps 1 \
  --val-every 5 \
  --val-steps 2 \
  --save-every 5 \
  --val-fraction 0.1
```

Este paso comprueba carga de datos, forward, backward, optimizador, validación, checkpoints y exportación. No es el entrenamiento final y no mide calidad conversacional.

## 5. Preentrenamiento y SFT

No uses el tokenizador de 1024 del smoke test para declarar terminado el modelo. Antes del entrenamiento largo hay que optimizar y medir el BPE actual, entrenar un vocabulario representativo y ampliar/auditar el corpus. Mantén idéntico el tokenizador en ambas etapas.

Después del preentrenamiento, `training/sft.py` consume `/kaggle/tmp/bolt-data/sft` y el checkpoint propio producido por `training/train.py`. Ejemplo:

```python
!torchrun --standalone --nproc_per_node=2 \
  training/sft.py \
  --data /kaggle/tmp/bolt-data/sft \
  --tokenizer /kaggle/working/numi_tokenizer.json \
  --pretrained-checkpoint /kaggle/working/numi-bolt-run/last.pt \
  --out /kaggle/working/numi-bolt-sft \
  --steps 3000 \
  --seq-len 512 \
  --batch-size 1 \
  --grad-accum 8 \
  --lr 5e-5
```

Guarda `last.pt`, el tokenizador y las exportaciones en almacenamiento persistente antes de que la sesión de Kaggle termine. `/kaggle/tmp` es temporal y se puede borrar al terminar la sesión; `/kaggle/working` está sujeto al límite de almacenamiento de Kaggle.

## Importante

Las dos GPU T4 no suman su VRAM en un único bloque: DDP mantiene una copia del modelo en cada GPU. Empieza con el smoke test, comprueba los logs y ajusta el tamaño según la memoria real. Una pérdida menor no demuestra por sí sola que el modelo responda correctamente; evalúa por separado conversación, español, programación y razonamiento.
