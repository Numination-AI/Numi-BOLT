# Contrato de compatibilidad del checkpoint — Numi-BOLT runtime

Este documento especifica la información que el runtime de inferencia C++20
de Numi-BOLT necesita para cargar y ejecutar un modelo entrenado. Está
dirigido al responsable del entrenamiento, quien debe exportar el modelo
según este contrato.

Los campos marcados `PENDIENTE DE CONFIRMACIÓN` son desconocidos a día de
hoy: no rellenarlos con valores inventados. El training owner debe
confirmarlos antes de exportar un checkpoint usable por el runtime.

El runtime no carga pesos de terceros, ni vocabularios, ni checkpoints
pretraídos (política de modelo en `README.md`, §1). Todo lo que se carga es
un artifacto exportado por el pipeline de entrenamiento de Numination.

---

## 1. Arquitectura del modelo

| Campo | Valor / Estado |
|---|---|
| Tipo de modelo | Decoder-only causal Transformer (pre-norm) |
| Número de capas (`num_hidden_layers`) | PENDIENTE DE CONFIRMACIÓN |
| Hidden size (`hidden_size`) | PENDIENTE DE CONFIRMACIÓN |
| Intermediate size (FFN, `intermediate_size`) | PENDIENTE DE CONFIRMACIÓN |
| Attention heads (`num_attention_heads`) | PENDIENTE DE CONFIRMACIÓN |
| KV heads (`num_key_value_heads`, GQA) | PENDIENTE DE CONFIRMACIÓN. Debe dividir a `num_attention_heads` |
| Head dimension (`head_dim = hidden_size / num_attention_heads`) | PENDIENTE DE CONFIRMACIÓN. Debe ser par y >= 2 |
| Vocabulary size (`vocab_size`) | PENDIENTE DE CONFIRMACIÓN |
| Context length (`max_position_embeddings` / `max_sequence_length`) | PENDIENTE DE CONFIRMACIÓN |
| Norm epsilon (`rms_epsilon`) | PENDIENTE DE CONFIRMACIÓN |
| Activación | SwiGLU |
| Biases | PENDIENTE DE CONFIRMACIÓN (el runtime actual no usa biases en las proyecciones) |
| Embedding tying (`tie_word_embeddings`) | PENDIENTE DE CONFIRMACIÓN. Si `true`, no se exporta `lm_head` |

---

## 2. RoPE (posicionamiento rotatorio)

El runtime aplica RoPE a Q y K sobre la última dimensión (head_dim), con dos
convenciones de emparejamiento configurables:

| Campo | Valor / Estado |
|---|---|
| Pairing (`rope_pairing`) | `interleaved` (pares (0,1),(2,3),…) o `split_half` (pares (i, i + head_dim/2)). PENDIENTE DE CONFIRMACIÓN |
| Theta (`rope_theta`) | PENDIENTE DE CONFIRMACIÓN (typ. 10000.0) |
| Rotary dimension | PENDIENTE DE CONFIRMACIÓN (igual a head_dim salvo escalado parcial) |
| Scaling | PENDIENTE DE CONFIRMACIÓN (ninguna por defecto) |
| Posiciones | Absolutas, 0-indexadas. El runtime las gestiona internamente en prefill y decode incremental |

---

## 3. Tokenizador

El runtime incluye un tokenizer de **Byte-Level BPE entrenable desde cero**
(`tokenizer/tokenizer.{hpp,cpp}`, artefacto `numi_tokenizer.json`,
formato `numi_tokenizer_v1`). Opera a nivel de byte (0..255), es reversible
y no requiere un `UNK` genérico.

| Campo | Valor / Estado |
|---|---|
| Algoritmo | Byte-Level BPE (implementado) |
| Versión del algoritmo | `numi_tokenizer_v1` |
| Archivo serializado | `numi_tokenizer.json` (implementado) |
| Normalización | Ninguna destructiva por defecto (opera sobre bytes tal cual) |
| Pretokenización | Ninguna que elimine espacios (byte-level) |
| Byte fallback | Intrínseco: todos los bytes 0..255 son tokens base |
| Vocabulario | Aprendido del corpus; tamaño objetivo `vocab_size` (mínimo 256 bytes + tokens especiales) |
| Orden de IDs | Determinista: tokens especiales reservados primero, luego bytes 0..255, luego fusiones por orden de aprendizaje |
| Special tokens e IDs | Configurables: `bos`, `eos`, `pad`, `unk`, `mask`, `sep`, `cls`. IDs pendientes de confirmación con el training owner |
| UTF-8 | Entrada y salida a nivel de byte; `decode(encode(texto)) == texto` para UTF-8 válido con configuración por defecto |

### Contrato de exportación del tokenizer (para el training owner)

Si el modelo neuronal se entrena con este tokenizer, el training owner debe
exportar el artefacto `numi_tokenizer.json` generado por el entrenamiento y
confirmar:

1. El algoritmo (`byte_level_bpe`) y su versión.
2. El vocabulario y el orden estable de IDs (no cambiar silenciosamente;
   el orden de IDs es una superficie de compatibilidad con los embeddings).
3. Los tokens especiales y sus IDs (`bos`, `eos`, `pad`, `unk`, …), que
   deben coincidir con los usados para entrenar el modelo.
4. El tamaño del vocabulario, que debe coincidir con las dimensiones de
   embedding y LM Head del modelo.
5. El hash del artefacto, para verificar integridad en tiempo de carga.

El runtime valida el artefacto al cargarlo (estructura, IDs, fusiones,
bytes, finitud) y rechaza cualquier archivo corrupto o incompatible. No se
afirma compatibilidad con un modelo entrenado hasta que el training owner
confirme que utilizó exactamente este artefacto (o uno equivalente) para
entrenar.

---

## 4. Checkpoint

| Campo | Valor / Estado |
|---|---|
| Formato | SafeTensors (lector validado en `src/weight_loader.cpp`) |
| Dtypes admitidos en conversión a float32 | F32, F16, BF16, F64. (Enteros y bool no se convierten a pesos de modelo) |
| Nombres de tensores | Según `ModelWeightNames` (`include/numi/weight_loader.hpp`), con `{layer}` sustituido por el índice decimal |
| Shapes | Según `DecoderWeights` / `TransformerWeights` (`include/numi/transformer.hpp`) |
| Orientación | Matrices en layout [input_dim, output_dim], aplicadas como `x.matmul(weight)`. El loader puede transponer si `LoadOptions::transposed_matrices = true` (nunca se adivina) |
| Sharding | PENDIENTE DE CONFIRMACIÓN (el lector actual lee un único archivo SafeTensors sin sharding) |
| Checksum / integridad | PENDIENTE DE CONFIRMACIÓN (el runtime valida offsets, solapamientos y finitud de los valores al cargar) |

Carga transaccional: un checkpoint inválido no deja el modelo parcialmente
modificado; falla con `WeightLoadError` antes de construir el `Transformer`.

---

## 5. Cuantización

| Campo | Valor / Estado |
|---|---|
| Formato | PENDIENTE DE CONFIRMACIÓN |
| Escalas | PENDIENTE DE CONFIRMACIÓN |
| Zero points | PENDIENTE DE CONFIRMACIÓN |
| Group size | PENDIENTE DE CONFIRMACIÓN |

No existe cuantización en el runtime. No añadir tipos cuantizados hasta que
el camino denso float32 (entrenamiento + inferencia) esté numéricamente
verificado.

---

## 6. Notas para el exportador

1. Exporte un único archivo SafeTensors con los tensores listados en §4,
   usando los nombres de `ModelWeightNames` (o sobrescriba `ModelWeightNames`
   al cargar).
2. Valide shapes contra el `ModelConfig` antes de exportar: `hidden_size`
   divisible por `num_attention_heads`, `num_key_value_heads` divide a
   `num_attention_heads`, `head_dim` par y >= 2.
3. No incluya `lm_head.weight` si `tie_word_embeddings = true`; el runtime lo
   rechaza como peso inesperado.
4. Todos los valores deben ser finitos (no NaN, no Inf); el loader los rechaza
   en la conversión a float32.
5. Registre la versión del vocabulario y del tokenizer junto al checkpoint:
   el orden de los IDs del vocabulario es una superficie de compatibilidad y
   no debe cambiar silenciosamente.
