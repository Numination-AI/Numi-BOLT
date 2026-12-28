# Tokenizer — Numi-BOLT runtime

`numi::Tokenizer` (`tokenizer/tokenizer.{hpp,cpp}`) es un tokenizador de
**Byte-Level BPE entrenable desde cero**. Es un componente independiente de
`numi_core` y del Transformer: no depende de pesos, vocabularios ni
checkpoints de terceros, y todo el vocabulario se aprende a partir de un
corpus proporcionado por el usuario.

No es compatible con modelos base (GPT-2, Llama, Mistral, Qwen, Gemma, BERT,
…) ni importa vocabulos ajenos. El entrenamiento del tokenizer es un proceso
distinto del entrenamiento del modelo neuronal.

---

## Algoritmo

Byte-Level BPE:

1. El texto se representa como una secuencia de bytes (0..255). Cada byte es
   un token inicial. Esto hace que **cualquier secuencia de bytes sea
   representable**: no existe un `UNK` genérico que descarte contenido.
2. Se cuentan los pares de tokens adyacentes en todo el corpus.
3. Se fusiona iterativamente el par de mayor frecuencia (empates resueltos de
   forma determinista: el par más pequeño en orden lexicográfico de IDs),
   registrando la fusión y su orden de aprendizaje (rank).
4. Se repite hasta alcanzar `vocab_size` o hasta que ningún par supere
   `min_frequency`.
5. La codificación aplica las fusiones en orden de rank (menor rank primero),
   produciendo una segmentación determinista.
6. La decodificación concatena los bytes de los tokens y los interpreta como
   UTF-8.

## Reversibilidad

Como las fusiones solo agrupan bytes sin modificarlos, concatenar los bytes
de los tokens resultantes devuelve exactamente la secuencia de bytes original.
Por lo tanto, con `add_bos = false` y `add_eos = false` (valores por defecto):

```
decode(encode(texto)) == texto
```

Se ha verificado con ASCII, español (`café niño mañana`), caracteres
europeos (`ñ`, tildes), japonés (`日本語 テスト`), emoji (`🚀🔥😀`,
incluido emoji con ZWJ `👨‍👩‍👧‍👦`), griego, chino, saltos de línea,
tabulaciones, puntuación y todos los bytes 0..255 (incluidos bytes que no
forman UTF-8 válido, preservados a nivel de byte).

## Normalización y pretokenización

Por defecto no hay normalización destructiva (no minúsculas, no NFKC) ni
pretokenización que elimine espacios: el tokenizer opera sobre los bytes
tal cual. Esto preserva espacios, puntuación, saltos de línea y mayúsculas
exactamente. La normalización/pretokenización pueden añadirse después como
política explícita y configurada; nunca se aplican en silencio.

## Tokens especiales

Configurables durante el entrenamiento: `bos`, `eos`, `pad`, `unk`, `mask`,
`sep`, `cls`. Se reservan los primeros IDs del vocabulario (en ese orden,
deduplicados) y nunca se pierden ni se confunden con tokens aprendidos.
No se insertan `BOS`/`EOS` automáticamente: solo se añaden si
`config.add_bos` / `config.add_eos` lo indican. Al decodificar,
`config.skip_special_tokens` los omite si se desea.

## Entrenamiento

`Tokenizer::train(corpus, config)` aprende el vocabulario a partir de un
vector de documentos UTF-8. Es determinista para las mismas entradas y
configuración. Parámetros reales (sin campos decorativos):

- `vocab_size`: tamaño objetivo del vocabulario (mínimo 1; los 256 bytes base
  y los tokens especiales siempre están presentes, por lo que el tamaño real
  es al menos ese número).
- `min_frequency`: frecuencia mínima para aprender una fusión.
- `add_bos`, `add_eos`, `skip_special_tokens`: comportamiento de codificación
  y decodificación.
- Los siete strings de tokens especiales.

## Serialización

El artefacto es `numi_tokenizer.json` (formato propio `numi_tokenizer_v1`),
JSON, autocontenido y versionado. Almacena:

- `format`, `version`, `algorithm` (`byte_level_bpe`).
- `vocab_size`, `min_frequency`, `add_bos`, `add_eos`, `skip_special_tokens`.
- `special_tokens`: nombre → string de cada token especial configurado.
- `vocab`: lista secuencial `[id, [bytes...]]` de todos los tokens.
- `merges`: lista ordenada `[[id_a, id_b], ...]` de fusiones aprendidas.

`Tokenizer::save(path)` escribe el artefacto tras validar.
`Tokenizer::load(path)` lo lee y rechaza con `std::runtime_error` archivos
vacíos, JSON inválido, versión desconocida, algoritmo no soportado,
vocabulario vacío, bytes fuera de rango (0..255), IDs no secuenciales o
duplicados, fusiones con IDs inexistentes o desalineación entre tokens
especiales y bytes base. La carga es segura ante archivos corruptos o
maliciosos (se validan todos los índices antes de usarlos).

## Integración con Numi-BOLT

El tokenizer es independiente del Transformer y de `numi::Tensor`. No se
mezcla con la lógica de inferencia. El flujo soportado es:

1. Entrenar el tokenizer sobre un corpus propio y guardar el artefacto.
2. Cargar el tokenizer y el modelo por separado.
3. Codificar un prompt con `tokenizer.encode(prompt)` → IDs.
4. Ejecutar inferencia sobre esos IDs.
5. Decodificar los IDs generados con `tokenizer.decode(ids)`.

La compatibilidad real entre el vocabulario del tokenizer y las capas de
embedding / LM Head del modelo (mismo tamaño de vocabulario, mismos IDs de
tokens especiales) es responsabilidad del training owner y se declara en
`docs/MODEL_COMPATIBILITY_CONTRACT.md` (sección Tokenizer Export Contract).
El runtime no asume compatibilidad solo porque ambos artefactos se puedan
cargar.

## API pública resumida

- `Tokenizer()` / `Tokenizer(config)` — sin entrenar.
- `train(corpus, config)` — entrena desde cero.
- `save(path)` / `load(path)` — artefacto `numi_tokenizer.json`.
- `is_trained()`, `vocab_size()`, `config()`, `validate()`.
- `token_to_id(token)` / `id_to_token(id)` — búsqueda bidireccional.
- `bos_id()`, `eos_id()`, `pad_id()`, `unk_id()`, `mask_id()`, `sep_id()`,
  `cls_id()`.
- `is_special_token(token)` / `is_special_id(id)`.
- `encode(text)` → `vector<size_t>`; `decode(ids)` → `string`.
- `encode_batch(texts)` / `decode_batch(batches)` — lotes, orden preservado.

## Errores

Todos los errores son excepciones estándar con mensaje descriptivo, antes de
tocar el estado:
- `std::logic_error`: operaciones sobre tokenizer sin entrenar.
- `std::invalid_argument`: corpus vacío o `vocab_size` cero en entrenamiento,
  `answer_length` inválido (heredado de generación).
- `std::runtime_error`: artefacto corrupto, versión/incompatibles,
  desalineación interna (`validate`).
- `std::out_of_range`: ID fuera de rango en `decode`.

## Limitaciones

- Implementado un solo algoritmo (Byte-Level BPE). Unigram/WordPiece/SentencePiece
  quedan como futura extensión detrás de la misma interfaz.
- No hay normalización Unicode (NFC/NFKC) ni pretokenización por palabras;
  el diseño por bytes es reversible pero no agrupa grafemas.
- El entrenamiento reconstruye los contadores de pares desde cero en cada
  iteración (O(fusiones × bytes del corpus)); adecuado para corpus de
  desarrollo, por optimizar para corpus muy grandes.
- No hay compatibilidad afirmada con modelos entrenados reales hasta que el
  training owner confirme el contrato de exportación.

## Estado

Implementado, probado con suite independiente (`tests/tokenizer_tests.cpp`),
compilado con `-Wall -Wextra -Wpedantic -Wconversion -Wshadow` y verificado
con AddressSanitizer + UndefinedBehaviorSanitizer.
