# Entrenamiento de Numi-BOLT en Kaggle (2 GPU)

El pipeline está en esta carpeta. PyTorch realiza autograd, AdamW, precisión mixta y entrenamiento distribuido. La definición del modelo y el exportador respetan los nombres y dimensiones que carga el runtime C++.

Todos los pesos empiezan con inicialización aleatoria. No se descargan pesos, adaptadores ni vocabularios de otros modelos. El tokenizador se entrena con el código C++ del propio repositorio.

## 1. Preparar Kaggle

Crea un notebook y activa el acelerador GPU x2. Adjunta un dataset de texto y código con licencia que permita entrenamiento. Los datos deben estar depurados, deduplicados y libres de datos privados y de evaluaciones reservadas.

El repositorio de la organización es privado. Guarda un token fine-grained de GitHub con permiso **Contents: read** para este repositorio en Kaggle Secrets con el nombre NUMINATION_GITHUB_TOKEN. El token no debe escribirse en el notebook ni imprimirse.

Clona el repositorio usando el secreto:

    from kaggle_secrets import UserSecretsClient
    import base64, os, subprocess
    token = UserSecretsClient().get_secret("NUMINATION_GITHUB_TOKEN")
    env = os.environ.copy()
    env["GIT_CONFIG_COUNT"] = "1"
    env["GIT_CONFIG_KEY_0"] = "http.https://github.com/.extraheader"
    env["GIT_CONFIG_VALUE_0"] = "AUTHORIZATION: basic " + base64.b64encode(("x-access-token:" + token).encode()).decode()
    subprocess.run(["git", "clone", "https://github.com/Numination-AI/Numi-BOLT.git"], env=env, check=True)
    del token, env

Instala dependencias:

    %cd Numi-BOLT
    !pip install -r training/requirements.txt

Comprueba que Kaggle detecta las dos GPU:

    !python -c "import torch; print(torch.cuda.device_count()); print(torch.cuda.get_device_name(0)); print(torch.cuda.get_device_name(1))"

Si no aparecen dos GPU, no ejecutes torchrun con dos procesos.

## 2. Entrenar el tokenizador nativo

El corpus para el tokenizador debe ser una muestra representativa del conjunto de entrenamiento, con español, inglés, código, puntuación, números y Unicode. No uses un vocabulario de Qwen, Llama, GPT, SmolLM ni otro modelo.

Compila el entrenador C++:

    !cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    !cmake --build build --parallel 2

Ejecuta el entrenamiento con la muestra del corpus:

    !mkdir -p /kaggle/working/bolt-artifacts
    !python training/prepare_tokenizer_sample.py --input /kaggle/input/TU_DATASET/train --output /kaggle/working/bolt-artifacts/tokenizer_sample.txt --max-chars 100000 --seed 20261230
    !./build/numi_tokenizer_train /kaggle/working/bolt-artifacts/tokenizer_sample.txt /kaggle/working/bolt-artifacts/numi_tokenizer.json 1024 2

El último argumento es la frecuencia mínima. El vocabulario final incluye los bytes de respaldo y los tokens especiales, por lo que será al menos tan grande como el objetivo indicado.

Importante: el entrenador Byte-Level BPE C++ actual recalcula las frecuencias en cada fusión. Empieza con un archivo de muestra pequeño y un vocabulario de 1024, mide tiempo y memoria, y solo después aumenta tamaño y vocabulario. No alimentes millones de caracteres a la primera ejecución. Un tokenizador entrenado con una muestra insuficiente empeora la fragmentación de palabras; usa una muestra diversa y representativa.

El artefacto debe llamarse numi_tokenizer.json. Ese archivo exacto se usa para preentrenar, SFT y exportar el modelo.

## 3. Organizar los datos de preentrenamiento

El argumento --data acepta un archivo o una carpeta. Se leen archivos .txt, .jsonl y .ndjson.

En JSONL se aceptan registros con texto en cualquiera de estos campos: text, content, document o body. También se aceptan registros messages/conversations básicos. En TXT cada línea no vacía se trata como un documento.

Ejemplo de JSONL:

    {"text":"A function is a reusable block of code."}
    {"text":"Una función es un bloque de código reutilizable."}

El pipeline divide documentos en entrenamiento y validación antes de tokenizarlos. Mantén los archivos de evaluación fuera del corpus de entrenamiento.

## 4. Primer smoke test

Antes de una sesión larga, ejecuta un entrenamiento minúsculo para comprobar que el entorno GPU funciona:

    !torchrun --standalone --nproc_per_node=2 training/train.py \
      --data /kaggle/input/TU_DATASET/train \
      --tokenizer /kaggle/working/bolt-artifacts/numi_tokenizer.json \
      --out /kaggle/working/bolt-smoke \
      --steps 5 --seq-len 128 --batch-size 1 --grad-accum 1 \
      --hidden 128 --intermediate 352 --layers 2 --heads 4 --kv-heads 2 \
      --warmup-steps 1 --val-every 5 --val-steps 2 --save-every 5

El smoke test solo verifica forward, backward, optimizador, validación, guardado y exportación. No mide calidad del modelo.

## 5. Preentrenamiento con las dos GPU

Cuando el smoke test funcione, inicia el entrenamiento principal. Este perfil es un punto de partida experimental; no garantiza que quepa en cualquier GPU ni que produzca calidad competitiva.

    !torchrun --standalone --nproc_per_node=2 training/train.py \
      --data /kaggle/input/TU_DATASET/train \
      --tokenizer /kaggle/working/bolt-artifacts/numi_tokenizer.json \
      --out /kaggle/working/numi-bolt-run \
      --steps 10000 --seq-len 1024 --batch-size 1 --grad-accum 8 \
      --hidden 512 --intermediate 1408 --layers 8 --heads 8 --kv-heads 2 \
      --lr 3e-4 --warmup-steps 200 --val-every 250 --val-steps 20 --save-every 250

El tamaño efectivo de lote en tokens por actualización es batch-size × grad-accum × número de GPU × seq-len. Reduce seq-len, hidden size o batch-size si hay falta de memoria. Aumenta grad-accum para recuperar parte del tamaño efectivo del lote sin duplicar memoria de activaciones.

El entrenamiento guarda:
- last.pt: modelo, optimizador, paso y estados aleatorios para reanudar.
- best/: exportación C++ con la menor pérdida de validación observada.
- latest/: exportación periódica.
- final/: exportación final compatible con el runtime.

No cierres la sesión sin copiar periódicamente los artefactos importantes desde /kaggle/working a un almacenamiento persistente.

## 6. Reanudar

Usa el mismo corpus, tokenizador, dimensiones y carpeta de salida:

    !torchrun --standalone --nproc_per_node=2 training/train.py \
      --data /kaggle/input/TU_DATASET/train \
      --tokenizer /kaggle/working/bolt-artifacts/numi_tokenizer.json \
      --out /kaggle/working/numi-bolt-run \
      --resume /kaggle/working/numi-bolt-run/last.pt \
      --steps 10000 --seq-len 1024 --batch-size 1 --grad-accum 8 \
      --hidden 512 --intermediate 1408 --layers 8 --heads 8 --kv-heads 2

El argumento --steps indica el paso final total, no pasos adicionales. Si Kaggle reinicia el entorno, primero restaura last.pt y el artefacto del tokenizador desde el almacenamiento persistente.

## 7. SFT: enseñar a seguir instrucciones

El preentrenamiento aprende a predecir el siguiente token. No enseña por sí solo a obedecer instrucciones, mantener un diálogo o responder como asistente. Para eso existe training/sft.py.

Se acepta un registro JSONL con messages que termina en assistant:

    {"messages":[{"role":"system","content":"Responde en español."},{"role":"user","content":"¿Qué es una variable?"},{"role":"assistant","content":"Una variable es un nombre asociado a un valor."}]}

También se admite prompt y response:

    {"prompt":"Write a Python function that adds two numbers.","response":"def add(a, b):\n    return a + b"}

El SFT aplica la pérdida a los tokens de la respuesta del asistente; no intenta aprender como respuesta el texto del usuario ni las instrucciones del sistema.

Ejecuta SFT sobre el checkpoint propio de BOLT:

    !torchrun --standalone --nproc_per_node=2 training/sft.py \
      --data /kaggle/input/TU_DATASET_INSTRUCCIONES \
      --tokenizer /kaggle/working/bolt-artifacts/numi_tokenizer.json \
      --pretrained-checkpoint /kaggle/working/numi-bolt-run/last.pt \
      --out /kaggle/working/numi-bolt-sft \
      --steps 3000 --seq-len 1024 --batch-size 1 --grad-accum 8 --lr 5e-5

Combina datos buenos de conversación, español, inglés, razonamiento verificable y programación. Revisa manualmente ejemplos, licencias, duplicados y contaminación de validación. Más ejemplos no significan automáticamente mejor entrenamiento.

Para reanudar SFT después de una interrupción, conserva tanto el checkpoint de preentrenamiento original como la carpeta de SFT y añade --resume apuntando a last_sft.pt. Mantén el mismo tokenizador y arquitectura:

    !torchrun --standalone --nproc_per_node=2 training/sft.py \
      --data /kaggle/input/TU_DATASET_INSTRUCCIONES \
      --tokenizer /kaggle/working/bolt-artifacts/numi_tokenizer.json \
      --pretrained-checkpoint /kaggle/working/numi-bolt-run/last.pt \
      --out /kaggle/working/numi-bolt-sft \
      --resume /kaggle/working/numi-bolt-sft/last_sft.pt \
      --steps 3000 --seq-len 1024 --batch-size 1 --grad-accum 8 --lr 5e-5



## 9. Revisar respuestas antes de exportar

Puedes inspeccionar el checkpoint SFT con el mismo modelo y tokenizador:

    !python training/evaluate.py \
      --checkpoint /kaggle/working/numi-bolt-sft/last_sft.pt \
      --tokenizer /kaggle/working/bolt-artifacts/numi_tokenizer.json \
      --mode chat --prompt "Explícame qué es una función en Python." \
      --max-new-tokens 128 --device cuda

Para revisar programación, cambia el modo:

    !python training/evaluate.py \
      --checkpoint /kaggle/working/numi-bolt-sft/last_sft.pt \
      --tokenizer /kaggle/working/bolt-artifacts/numi_tokenizer.json \
      --mode coder --prompt "Write a Python function that reverses a string." \
      --max-new-tokens 128 --device cuda

Sin --prompt, el evaluador abre un ciclo interactivo. Un checkpoint recién inicializado puede producir texto incoherente; la calidad debe medirse después de suficiente pretraining y SFT con datos verificados.

## 10. Cargar el modelo en el runtime C++

Compila el runtime:

    !cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    !cmake --build build --parallel 2

Ejecuta la carpeta final exportada por SFT:

    !./build/numi_chat \
      /kaggle/working/numi-bolt-sft/final/config.json \
      /kaggle/working/numi-bolt-sft/final/model.safetensors \
      /kaggle/working/numi-bolt-sft/final/numi_tokenizer.json

Dentro del CLI, /coder activa el modo de programación, /chat vuelve al modo de conversación, /reset limpia el historial y /exit termina el proceso.

La exportación incluye model.safetensors, config.json, numi_tokenizer.json y manifest.json. El manifest contiene hashes SHA-256 para comprobar integridad.

## 9. Qué no debe darse por terminado

Un smoke test no es un modelo útil. Una pérdida de entrenamiento que baja no demuestra que responda bien. Antes de usar un checkpoint como modelo de Numination, compara respuestas en un conjunto de evaluación separado: seguimiento de instrucciones, conversaciones multivuelta, español, inglés, explicación de código, generación y depuración de código, matemáticas básicas y factualidad.

Dos GPU de Kaggle permiten desarrollar y entrenar un modelo experimental pequeño. No equivalen al cómputo, datos o presupuesto usados por modelos de varios miles de millones de parámetros entrenados durante grandes escalas de tokens. Los resultados deben medirse, no suponerse.
