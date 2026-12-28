# Numi-BOLT — Análisis técnico completo de arquitectura y ejecución del modelo

> Análisis basado exclusivamente en el código presente en el árbol `main`
> (HEAD `e720559`, más los archivos locales no versionados `.gitignore` y los
> tres `AGENTS.md`, ignorados por Git). Nada de lo declarado como "objetivo",
> "planificado" o presente solo en JSON de configuración se presenta aquí como
> implementado. Las afirmaciones de rendimiento y corrección citan mediciones
> ejecutadas durante esta inspección (ver §13).

## 1. Resumen ejecutivo

Numi-BOLT **hoy no puede cargar ni ejecutar un modelo de lenguaje entrenado**.
Lo que existe y funciona es una base numérica mínima en C++20:

- Una clase `numi::Tensor` (float32, denso, row-major) con `matmul` rank-2,
  `add`, `rms_norm`, inicialización aleatoria con semilla y validación de
  formas/overflow. Es el único target de librería de CMake (`numi_core`).
- Un tokenizer mínimo por palabras completas que **ni siquiera está conectado
  al build** (sin target de CMake, sin tests, invisible para CI).
- 20 directorios scaffold con un solo `README.md` de planificación cada uno, y
  un mapa de estructura objetivo (`docs/NUMI_BOLT_PROJECT_STRUCTURE.md`) que
  describe carpetas que no existen.

No existe: cargador de pesos de ningún formato, parser de configuración,
tokenizer entrenado/serializado, embeddings, RoPE, atención (MHA/GQA), softmax,
SwiGLU, KV cache, muestreo, bucle de generación, CLI/producto ejecutable,
autograd, optimizador, cuantización ni backend GPU. `configs/bolt-dev.json`
describe la arquitectura objetivo de un perfil de humo (6 capas, hidden 256,
vocab 8192) pero **ninguna línea de código lo lee**.

División de trabajo asumida (confirmada por el propietario): **el entrenamiento
lo hará otra persona**; la responsabilidad de este repositorio es el motor, el
runtime y la ejecución. Para cumplirla falta construir, en este orden: contrato
de formato+configuración, cargador seguro, kernels que faltan, decoder, y
generación. Detalle en §7 y §16.

Veredicto de preparación para cargar un modelo entrenado: **etapa 0 de 7**
(primitivas numéricas sueltas, sin cadena de carga→forward→sampling).

## 2. Estructura real del repositorio

34 archivos versionados. Más `.gitignore` (sin versionar aún) y 3 `AGENTS.md`
locales ignorados. Árbol real (verificado con `find` y `git ls-files`):

```text
CMakeLists.txt                  # único build: lib numi_core + 1 test
README.md                       # identidad, política de modelo, estado honesto
include/numi/tensor.hpp         # ÚNICA API pública construida
src/tensor.cpp                  # implementación Tensor (102 líneas)
tests/tensor_tests.cpp          # único test (3 funciones)
tokenizer/                      # código real SIN target de CMake
  tokenizer.hpp / tokenizer.cpp / example.cpp
  README.md                     # honesto: no es Unigram ni multilingüe
  data/README.md  tests/README.md   # scaffolds
configs/bolt-dev.json           # perfil objetivo; lo lee cero código
docs/
  ARCHITECTURE.md               # diseño OBJETIVO + milestones
  NUMI_BOLT_PROJECT_STRUCTURE.md# mapa OBJETIVO (mayoría de carpetas no existen)
core/{tensor,device,memory,compute,kernels,allocator}/README.md     # scaffold ×6
autograd/{operations,gradients,graph}/README.md                     # scaffold ×3
embeddings/{word,position,learned}/README.md                        # scaffold ×3
transformer/{decoder,encoder,attention,normalization,feed_forward,layers}/README.md  # scaffold ×6
.github/workflows/{ci.yml,source-archive.yml}
```

Categorías: código construido+testeado = 3 archivos; código en disco sin
construir = 3; scaffold README-only = 20; resto (CMake, README, config,
workflows, docs) = 8. Carpetas del mapa objetivo que **no existen**:
`attention/`, `optimizers/`, `inference/`, `training/`, `models/`,
`multimodal/`, `vision/`, `api/`, `formats/`, `quantization/`, `runtime/`,
`benchmarks/`, `scripts/`, `data/` (raíz), `tests/{unit,…}`, etc.

## 3. Arquitectura del sistema

### 3.1 Componentes y responsabilidades

| Componente | Responsabilidad | Dónde | Estado |
|---|---|---|---|
| Tensor core | Almacén denso float32 + ops `matmul/add/rms_norm`, init con semilla | `include/numi/tensor.hpp`, `src/tensor.cpp` | **Implementado y construido** |
| Tests core | Smoke tests numéricos | `tests/tensor_tests.cpp` | Implementado (cobertura parcial, §13) |
| Tokenizer | Palabra→ID y ID→texto, vocab por inserción | `tokenizer/tokenizer.{hpp,cpp}` | Implementado en disco, **no construido ni testeado** |
| Demo tokenizer | Ejemplo ejecutable `Hola mundo→0 1` | `tokenizer/example.cpp` | Demo, no API ni test |
| Build/CI | CMake 3.20+, C++20, 1 lib + 1 test; CI Ubuntu Release; tarball verificado SHA-256 en tags | `CMakeLists.txt`, `.github/workflows/*` | Implementado |
| Config de modelo | Perfil objetivo dev (hidden 256, 6 capas…) | `configs/bolt-dev.json` | Declarativo; **sin consumidor** |
| Docs de arquitectura | Diseño objetivo y mapa objetivo | `docs/ARCHITECTURE.md`, `docs/NUMI_BOLT_PROJECT_STRUCTURE.md` | Documentación de intención |
| Todo lo demás (autograd, transformer, embeddings, optimizers, inference, runtime, cuantización, visión…) | — | scaffolds o inexistente | **No implementado** |

### 3.2 Tensor: representación, memoria, errores (el único motor real)

`numi::Tensor` (`tensor.hpp:10-32`, impl. `tensor.cpp`):

- Datos: `std::vector<std::size_t> shape_`, `std::vector<float> values_`
  poseídos **por valor** (RAII, sin punteros). Layout denso contiguo
  **row-major**: índice `values_[row * shape_[1] + column]`. Sin strides, sin
  vistas, sin dtype (float32 fijo), sin dispositivo.
- Invariantes garantizados por el constructor (`tensor.cpp:11-27`): shape no
  vacía, ninguna dimensión cero, producto de dimensiones == `values_.size()`,
  con chequeo de overflow previo a alocar (`element_count`,
  `std::overflow_error`). No hay tope de tamaño total (ver hallazgo M3, §11).
- Semántica de valor: ops devuelven `Tensor` nuevo por valor (move barato);
  `values()` expone `const&` (no mutable). Copiar un `Tensor` copia ambos
  vectores enteros: **no hay almacenamiento compartido** — hoy es imposible
  "empatar" (weight tying) dos tensores sin duplicar memoria.
- Errores: taxonomía estándar consistente — `invalid_argument` (contrato/
  forma/escalar inválido), `out_of_range` (índice en `at()`), `overflow_error`
  (tamaño). Validación de escalares con el idioma `!(x > 0) || !isfinite(x)`
  (rechaza NaN). **No** se valida que los datos sean finitos (M2).

API pública exacta:

| Método | Contrato | Excepciones |
|---|---|---|
| `Tensor(shape, values)` | Producto(shape)==values.size() | `invalid_argument`, `overflow_error` |
| `zeros(shape)` | Todo `0.0F` | id. |
| `random_normal(shape, std, seed)` | `mt19937_64`+`normal_distribution<float>` local, std finita>0 | `invalid_argument` |
| `shape()/values()/size()/rank()` (`noexcept`, `[[nodiscard]]`) | Observadores | — |
| `at(row,col)` const y mutante | Solo rank-2, bounds-checked | `out_of_range` |
| `matmul(other)` | Rank-2, `shape_[1]==other.shape_[0]`; triple loop ingenuo | `invalid_argument` |
| `add(other)` | Shapes idénticas (sin broadcast) | `invalid_argument` |
| `rms_norm(eps=1e-5)` | Por fila sobre última dim., cualquier rank; suma de cuadrados en `double`; **sin ganancia aprendible** | `invalid_argument` |

### 3.3 Tokenizer: comportamiento exacto

`numi::Tokenizer` (`tokenizer/tokenizer.hpp:10-28`): vocabulario
`vector<string>` + `unordered_map<string,size_t>`; ID = índice por orden de
primera inserción (deduplica, salta vacíos). Si el token desconocido
(`"<unk>"` por defecto) no está, el constructor **lo añade** (el tamaño final
puede ser vocab+1). `normalize` = minúsculas solo ASCII `A-Z`.
`encode` = `istringstream >>` (split por whitespace según locale, sin
puntuación ni subpalabras); palabra desconocida → `unknown_id`.
`decode` = join con espacios; ID fuera de rango → `"<unk>"` en silencio
(asimétrico con `Tensor`, que lanza). Sin serialización, sin Unicode, sin
tokenizer entrenado. Verificado por ejecución: `encode("Hola, mundo!")` con
vocab `{hola,mundo,numi}` → `[3 3]` (ambas palabras se pierden por la
puntuación); `decode({999})` → `"<unk>"` sin error.

### 3.4 Build

`CMakeLists.txt` (21 líneas): proyecto `numi_bolt` 0.1.0, `numi_core` =
solo `src/tensor.cpp`, include público `include/`, `cxx_std_20` público,
warnings privadas (`-Wall -Wextra -Wpedantic -Wconversion -Wshadow`; MSVC
`/W4 /permissive-`), `enable_testing`, un ejecutable de tests. CI:
Ubuntu+Release, configure/build/`ctest`. Sin dependencias de terceros, sin
FetchContent, sin opciones (no hay `-march=native`, ni sanitizers, ni
`-Werror`). El único `main` de producto no existe: solo los `main` de tests
y del ejemplo.

### 3.5 Flujo de ejecución actual

No hay flujo de producto. Los únicos flujos ejecutables son: (1) el test
(`tests/tensor_tests.cpp:main` → 3 funciones → `require`/exit), y (2) el
ejemplo del tokenizer si se compila a mano. Cualquier "flujo de inferencia"
es hoy conceptual (§9).

## 4. Mapa de dependencias

```text
C++ stdlib ──► numi_core (include/numi/tensor.hpp + src/tensor.cpp)
                     ▲
                     └── tests/tensor_tests.cpp ──► numi_core_tests (CTest)

C++ stdlib ──► tokenizer/tokenizer.{hpp,cpp}   (aislado: sin target CMake,
                                                sin dependencia de Tensor)

configs/bolt-dev.json ──► (nadie lo lee)
docs/*, scaffolds */README.md ──► (documentación de intención, sin código)
```

Dependencias externas: **ninguna**. No hay capas intermedias, interfaces ni
backends: cada clase es concreta y única (`Tensor`, `Tokenizer`).

## 5. Funcionamiento de cada módulo

Estados: **Impl.** = implementado; **Parc.** = parcial; **Decl.** = solo
declarado en docs/config/scaffold; **Aus.** = ausente sin rastro en código.
(Verificado por grep sobre `*.cpp/.hpp/.txt/.yml/.json`: cero hits de
softmax/RoPE/attention/optimizer/caché/cuantización en código; solo aparecen
como strings en `bolt-dev.json`.)

| Componente | Estado | Qué hace / recibiría → devolvería | Dónde / evidencia |
|---|---|---|---|
| Tensor engine | **Impl.** | Almacén float32 row-major + validación (§3.2) | `numi/tensor.hpp`, `src/tensor.cpp` |
| Operaciones matemáticas | **Impl. parcial** | `matmul` rank2, `add`, `rms_norm`; sin broadcast, batched, transpose, softmax, silu, gather | `tensor.cpp:62-100` |
| Autograd/backprop | **Aus.** | Recibiría grafo forward → gradientes; hoy cualquier entrenamiento es manual e inexistente | `autograd/*` = scaffolds |
| Tokenizer | **Impl. (no construido)** | texto→IDs / IDs→texto por palabras (§3.3) | `tokenizer/tokenizer.cpp` |
| Embeddings | Aus. | Lookup token→fila `[hidden]`; ni tabla ni op `gather` (solo accesible a mano vía `values()`/`at()`) | `embeddings/*` scaffolds |
| Positional encoding / RoPE | Decl. | Objetivo: rotaciones RoPE θ=10000 (`bolt-dev.json`); sin kernel | JSON + `docs/ARCHITECTURE.md` |
| Transformer / Decoder | Decl. | Objetivo: bloque pre-norm RMSNorm→RoPE→GQA causal→residual→RMSNorm→SwiGLU→residual, head final | `docs/ARCHITECTURE.md` |
| MHA | Aus. (ni siquiera objetivo: el objetivo es GQA) | — | — |
| GQA | Decl. | Objetivo: 8 Q-heads / 2 KV-heads, patrón local(256)/global(cada 3) | `bolt-dev.json:24-29` |
| RoPE | Decl. | Ver arriba | `bolt-dev.json:21-22` |
| RMSNorm | **Impl. parcial** | Normaliza por fila **sin peso/ganancia**; correcto en rango normal, devuelve ceros con datos ~1e20 (M1) | `tensor.cpp:82-100` |
| SwiGLU | Decl. | Objetivo FFN `intermediate=704`; sin silu ni FFN | `bolt-dev.json:23` |
| KV Cache | Aus. | Sin tipo de almacenamiento incremental; `Tensor` copia por valor | — |
| Optimizers | Decl. | Objetivo AdamW+clip+warmup+cosine (`bolt-dev.json:9`), sin código | JSON + ARCH |
| Sampling | Aus. | Sin RNG de muestreo sobre logits (solo `random_normal` para init) | — |
| Text generation | Aus. | Sin bucle, sin `main` de producto | — |
| Inference engine | Aus. | Sin forward de modelo, sin sesión, sin API de inferencia | — |
| Quantization | Aus. | Sin tipos cuantizados, escalas ni dequantización; `quantization/` ni existe como carpeta | Mapa objetivo |
| CPU execution | **Impl.** | Único backend: CPU mono-hilo, loop ingenuo | `tensor.cpp` |
| GPU execution | Aus. | Sin device, sin CUDA/Metal, sin abstracción de backend | grep: 0 hits |

## 6. Estado real de implementación

| Pieza | Estado |
|---|---|
| `Tensor` + `matmul/add/rms_norm/random_normal/zeros` + tests | ✅ Construido y testeado |
| `Tokenizer` palabra completa | ⚠️ Código en disco, fuera de CMake/CI/tests |
| Scaffold (20 dirs con README "Planificado") | 📝 Intención, cero código |
| Resto del mapa de estructura | 📝 Intención, carpetas inexistentes |
| `bolt-dev.json` (arquitectura objetivo) | 📝 Declarativo, sin lector |
| Transformer/autograd/AdamW/tokenizer entrenado/visión/cargador de pesos | ❌ No existe; milestones pendientes en `docs/ARCHITECTURE.md` |

## 7. Integración del modelo entrenado (responsabilidad de este repo)

El entrenamiento lo realiza otra persona. El entregable externo debería ser:
**pesos + config + artefacto de tokenizer**, todos producidos entrenando
BOLT desde init aleatorio (política del proyecto: prohibido cargar pesos,
adaptadores o vocabularios preentrenados de terceros). Hoy **no hay ningún
punto de integración**: ni lector de archivos, ni struct de config, ni
convención de nombres de tensores. El único puente posible con la API actual
es el constructor `Tensor(shape, vector<float>)`: cualquier cargador futuro
debe aterrizar en float32 denso row-major contiguo.

Contrato mínimo que hay que definir **antes** de recibir pesos (decisión de
este repo, no del entrenador):

1. **Formato contenedor y manifiesto**: por tensor, nombre canónico, shape,
   dtype y (en formatos con offsets) rango de bytes; validación completa
   antes de alocar (ver §8). Manifiesto con SHA-256, config y versión de
   tokenizer (objetivo ya escrito en `docs/ARCHITECTURE.md`).
2. **Correspondencia de nombres**: convención versionada, p.ej.
   `embed_tokens`, `layers.{i}.attn_q/k/v/o`, `layers.{i}.ffn_gate/up/down`,
   `norm`, `lm_head`; y **orientación de cada matriz** (la primitiva actual
   solo hace `A[M,K]·B[K,N]`: una capa lineal `y=xW` exige pesos guardados
   como `[in,out]` o una op de transposición que hoy no existe).
3. **Config consumible**: struct tipada leída de JSON con validación cruzada
   (p.ej. `hidden % num_heads == 0`, `num_kv_heads <= num_heads`,
   `head_dim = hidden/heads`, `vocab` == tamaño real del vocabulario,
   `intermediate>0`, `local_window<=max_positions`), error explícito ante
   campos desconocidos/ausentes. Valores objetivo en `bolt-dev.json`:
   vocab 8192, hidden 256, intermediate 704, capas 6, heads 8, KV-heads 2,
   contexto 2048, ε=1e-5, RoPE θ=10000, patrón local(256)/global(cada 3),
   `tie_word_embeddings=true`, FFN SwiGLU, atención GQA causal.
4. **Tokenizer entrenado**: artefacto serializado versionado (vocabulario
   ordenado; el orden de IDs es superficie de compatibilidad — reordenar
   corrupta embeddings). Hoy no hay formato ni serialización; el
   `Tokenizer` en disco es palabra-completa sin entrenar.
5. **Weight tying**: con la semántica actual cada `Tensor` posee su copia;
   atar embedding=lm_head exigiría duplicar memoria (o una decisión de
   diseño: almacenamiento compartido/vistas, que hoy no existe).
6. **Dtypes/precisión**: el motor solo almacena float32. Pesos externos en
   bf16/fp16/int8 exigirían conversión al cargar (y memoria extra temporal);
   int8 además exige kernels de des/cuantización inexistentes.

Estimación derivada del perfil dev (aritmética sobre `bolt-dev.json`, sin
bias porque la config no los declara): por capa ≈705k parámetros
(Q 65,5k + K/V 16,4k×2 + O 65,5k + SwiGLU 540,7k + normas 512);
total ≈6,33M parámetros ≈25 MB en float32 (embedding 2,10M contado una vez
por el tying). KV cache derivada: 6 capas×2 KV-heads×32 dim×2(K,V)×4 B ≈
3 KB/token ≈6 MB a contexto 2048. Son costes del *objetivo*, no del código
actual (que no tiene modelo).

## 8. Formatos de pesos y compatibilidad

### 8.1 Formatos: ninguno soportado

| Formato | Estado real | Nota |
|---|---|---|
| `numi_checkpoint_v1` | ❌ Solo un string en `bolt-dev.json:45` | Sin formato, sin lector/escritor. Es un objetivo, no un formato |
| SafeTensors | ❌ Sin lector | Integrable en el futuro: cabecera JSON (dtype/shape/offsets) + buffer little-endian. Exige lector propio validando dtype/shape/offsets antes de alocar y conversión a float32 si el peso viene bf16/fp16. No hay dependencia ni código para ello hoy |
| GGUF | ❌ Sin soporte | Además choca con la política §1: GGUF suele ser formato de pesos ajenos; `docs/ARCHITECTURE.md` solo contempla *evaluar* un backend ggml para kernels, nunca cargar pesos externos. Usarlo como contenedor de pesos BOLT propios sería un proyecto grande (metadatos KV + tipos cuantizados) y no es el primer paso sensato |
| Binario propio / otros | ❌ | Nada |

### 8.2 Compatibilidad por arquitectura (tiers honestos)

- **Implementada: ninguna arquitectura de modelo.** Sin cargador no se
  ejecuta ni el modelo más simple. Las primitivas rank-2 permitirían
  *algún día* componer un bloque denso, pero faltan softmax, máscara causal,
  RoPE, gather de embeddings, broadcast de bias, ganancia de RMSNorm y
  atención completa.
- **Parcialmente posible (con trabajo acotado, sin cambiar el núcleo):**
  decoder-only denso con RMSNorm (añadiendo ganancia), porque `matmul`+
  `add`+`rms_norm` ya cubren proyecciones y residuales si los pesos llegan
  en float32 `[in,out]` y se escribe el resto de kernels. Vocab/contexto
  distintos serían solo cuestión de config *cuando exista* config+cargador.
- **Futura (requiere desarrollo nuevo):** GQA (es el objetivo, pero hoy es
  papel), RoPE, SwiGLU (falta silu y la FFN), MHA (trivial de derivar de
  GQA con kv_heads=heads, pero igual de ausente), cualquier cuantización,
  cualquier backend GPU, visión.

No confundir: que `bolt-dev.json` *nombre* GQA/RoPE/RMSNorm/SwiGLU no hace
al motor compatible con esas técnicas.

## 9. Flujo completo de inferencia: estado paso a paso

| # | Paso | ¿Soportado hoy? | Qué falta |
|---|---|---|---|
| 1 | Recepción del mensaje | ❌ | Sin API/CLI/servidor; no hay `main` de producto |
| 2 | Tokenización | ⚠️ Parcial | `Tokenizer` por palabras sin construir ni entrenar; sin subpalabras/Unicode (§3.3) |
| 3 | Tokens→IDs | ⚠️ Parcial | Mismo tokenizer; puntuación no vista → `<unk>` silencioso |
| 4 | Embeddings | ❌ | Sin tabla ni gather; solo indexación manual vía `values()` |
| 5 | Capas Transformer | ❌ | Sin bloque decoder |
| 6 | Atención | ❌ | Sin Q/K/V, softmax, máscara, RoPE, GQA |
| 7 | Normalización + FFN | ⚠️ Muy parcial | `rms_norm` sin ganancia; sin SwiGLU/MLP |
| 8 | Proyección a vocabulario | ⚠️ Primitiva | `matmul` rank-2 podría proyectar `[1,hidden]·[hidden,vocab]`; sin lm_head ni pesos |
| 9 | Logits | ⚠️ Primitiva | Salida de ese `matmul`; sin softmax de salida (no hace falta para sampling directo) |
| 10 | Sampling siguiente token | ❌ | Sin muestreo (greedy/temperatura/top-k…); `random_normal` es init, no sampler |
| 11 | KV Cache | ❌ | Sin almacenamiento incremental de K/V |
| 12 | Repetir hasta fin | ❌ | Sin bucle de generación ni criterios de parada |
| 13 | Decode tokens→texto | ⚠️ Parcial | `decode` por palabras con join; IDs inválidos → `<unk>` silencioso |

Resumen: de 13 pasos, 0 completos, 5 parciales como primitivas sueltas
(2,3,7,8/9,13) y el resto ausentes.

## 10. Requisitos para ejecutar el modelo

Checklist mínimo viable (sin esto no hay ejecución posible):

1. **Contrato de artefacto** (§7): formato versionado + manifiesto SHA-256 +
   convención de nombres/orientación de tensores.
2. **Cargador seguro**: lee y valida (dtype, shape, offsets, tamaños,
   finitud) *antes* de alocar; convierte a float32; construye `Tensor`s.
3. **Config tipada + validación cruzada** desde JSON (schema versionado).
4. **Tokenizer entrenado**: artefacto versionado + cableado CMake + tests;
   embeddings dimensionados contra su vocabulario real.
5. **Kernels que faltan**: gather de embedding, softmax estable, silu,
   RoPE, máscara causal, atención GQA densa, ganancia en RMSNorm,
   transposición/vistas o convención de orientación, batched/operaciones
   por fila necesarias (sin broadcast hoy ni para bias).
6. **Modelo**: bloque decoder ×N, norma final, head (con tying decidido).
7. **Generación**: KV cache, bucle incremental, sampling, criterios de
   parada, `main`/API mínima de inferencia.
8. **Tests de integración** numéricos extremo a extremo (forward contra
   referencia independiente) y benchmarks (§13).

Hardware: hoy solo CPU mono-hilo. El perfil dev (≈6,3M params, §7) cabría
holgadamente en CPU una vez implementado el motor; modelos mayores exigirían
el trabajo de rendimiento de §12.

## 11. Seguridad (auditoría tipo Ponytail: qué se revisó y qué se encontró)

Supuesto de carga: herramienta local mono-usuario en desarrollo. Los riesgos
de "cargador de pesos" son futuros pero se listan porque el cargador es la
próxima superficie de ataque. Sin código muerto relevante, sin punteros
crudos, sin estado global mutable: en el código actual **no se encontraron**
fugas, use-after-free ni carreras (todo RAII con `vector`; sin hilos).
ASan+UBSan limpios sobre los tests existentes (§13).

### Must fix

1. **`rms_norm` devuelve ceros con datos grandes** (`src/tensor.cpp:95`).
   - **Qué es:** la media de cuadrados se calcula en `double` pero se
     convierte a `float` antes de la raíz: con valores ~1e20 la media (1e40)
     se vuelve `inf` en float, `1/inf = 0` y toda la fila sale 0.
   - **Caso concreto (ejecutado):** `Tensor({1,2},{1e20,1e20}).rms_norm()` →
     `0, 0` en vez de `≈0.707, 0.707`.
   - **Fix mínimo:** hacer la raíz y la inversa en `double` y multiplicar en
     `double` (o escalar la fila antes de elevar al cuadrado).
   - **Si se salta:** activaciones extremas se anulan en silencio y el
     modelo produce basura sin ningún error.

2. **Los datos del tensor no se validan: NaN/Inf atraviesan todo**
   (`src/tensor.cpp:23-27`).
   - **Qué es:** el constructor valida forma y tamaño, nunca los valores.
   - **Caso concreto (ejecutado):** tensor con NaN → `rms_norm` devuelve
     NaN sin error; tensor con Inf → `add` propaga Inf.
   - **Fix mínimo:** validar finitud en la frontera donde nacerá el problema
     real — el cargador de pesos (y documentar que el constructor in-process
     la acepta). No hace falta encarecer cada op.
   - **Si se salta:** un peso corrupto/NaN se carga y contamina cada salida
     sin diagnóstico.

3. **Sin tope de tamaño: una shape enorme intenta alocar y escapa la taxonomía**
   (`src/tensor.cpp:11-27,29-32`).
   - **Qué es:** `element_count` solo detecta overflow del producto. Una
     shape de un solo elemento gigante pasa el chequeo y `vector` lanza.
   - **Caso concreto (ejecutado):** `Tensor::zeros({SIZE_MAX})` →
     `std::length_error: cannot create std::vector larger than max_size()`,
     no una de las excepciones documentadas del API.
   - **Fix mínimo:** tope explícito de elementos/bytes en el cargador (y en
     `zeros`/ctor si se quiere el API hermético) antes de alocar.
   - **Si se salta:** cuando exista cargador, una cabecera falsa pedirá
     gigabytes/terabytes antes de cualquier validación (DoS por OOM).

4. **El tokenizer no compila en CI** (`CMakeLists.txt`, por ausencia).
   - **Qué es:** no hay target para `tokenizer/*`; CI nunca lo compila.
   - **Fix mínimo:** target de librería + tests en el mismo cambio (regla ya
     escrita en `tokenizer/AGENTS.md`).
   - **Si se salta:** el código se pudre en silencio mientras parece parte
     del producto.

### Should fix

5. **El test de RMSNorm pasaría aunque la implementación fuera la identidad**
   (`tests/tensor_tests.cpp:28-33`): solo comprueba forma y que todo es
   finito. Un `rms_norm` que devolviera la entrada tal cual pasaría.
   Fix: comparar valores contra referencia en `double` (esta inspección
   verificó que hoy el valor es correcto en rango normal: 0.46291 = ref).
   Si se salta: una regresión numérica real pasa desapercibida.

6. **Cero tests de caminos de error** (`tests/tensor_tests.cpp`): la
   validación de formas/excepciones es la feature principal del core y no
   tiene ni un test (shape vacía/cero, mismatch, índices, matmul
   incompatible, ε/std inválidos, overflow). Tampoco hay test de `add`.
   Fix: helper `require_throws<T>` en el mismo estilo del harness.

7. **Warning `-Wconversion` permanente en CI** (`src/tensor.cpp:95`,
   conversión `size_t→double`), sin `-Werror`: la build pasa siempre, así
   que warnings futuras también pasarán. Fix: `static_cast<double>(width)`
   explícito (y valorar `-Werror` tras limpiarlo).

8. **Token fantasma `""` posible en el tokenizer**
   (`tokenizer/tokenizer.cpp:20-28`).
   - **Caso concreto (ejecutado):** `Tokenizer({"hola"}, "")` → vocab de 2
     con token vacío, `unknown_id=1`, `decode({1})=''`.
   - Fix: rechazar `unknown_token` vacío con `invalid_argument`.
   - Si se salta: vocabularios con un token invisible rompen el mapeo
     ID↔texto de forma silenciosa.

9. **`decode` convierte cualquier ID inválido en `"<unk>"` sin avisar**
   (`tokenizer/tokenizer.cpp:56`). Hoy es cosmético; en inferencia ocultará
   bugs de IDs produciendo texto plausible. Fix: como mínimo fijar el
   contrato con tests; valorar variante estricta que lance.

10. **Reproducibilidad entre implementaciones no garantizada**
    (`src/tensor.cpp:38-41`): `std::normal_distribution` no promete la misma
    secuencia entre librerías estándar. La promesa "misma semilla ⇒ mismos
    pesos" solo vale dentro de la misma implementación. Fix si se necesita
    portabilidad bit a bit: generador propio (p.ej. Box-Muller sobre
    `mt19937_64` crudo).

11. **CI mínima**: solo Ubuntu/Release; sin sanitizers ni MSVC pese a que
    `CMakeLists.txt:12-16` tiene rama MSVC nunca ejercitada.

### Nice to have / verificados sin problema

12. Acumulación `float` en `matmul` (`tensor.cpp:70`): **medido, no es
    problema a cargas esperadas** — error relativo vs referencia `double` de
    2,4e-8 (K=256) a 1,2e-6 (K=16384) con datos aleatorios. Solo convendría
    acumular en `double` por consistencia con `rms_norm` si algún día
    preocupa.
13. Copias menores en tokenizer (`normalize` copia la entrada y
    `istringstream` vuelve a copiar, `tokenizer.cpp:41`) y split dependiente
    del locale global (`operator>>`): irrelevantes a escala de prompts
    actuales; anotar si el tokenizer se vuelve ruta caliente.
14. Concurrencia: sin hilos hoy; acceso `const` concurrente es seguro solo
    sin mutación vía `at()` mutante — sin acción hasta que exista
    paralelismo.

## 12. Rendimiento

### 12.1 Medido (ejecutado en esta inspección)

Entorno: g++ 16.2.1, x86_64, `-O2`, probes en `/tmp` (no en el repo):

| Operación | Tiempo | Rendimiento |
|---|---|---|
| `matmul` 256×256×256 | 65,1 ms | **0,515 GFLOP/s** |
| `matmul` 1024×1024×1024 | 4213 ms | **0,510 GFLOP/s** |

Es decir: un solo `matmul` de tamaño 1024 (habitual en un modelo real como
una proyección) tarda >4 s. Estimación derivada (no medida): decodificar
1 token del perfil dev exige ≈6,3M MACs/token ≈12,7 MFLOP; a 0,51 GFLOP/s
serían ~25 ms/token *en el mejor caso* — en la práctica peor, porque las
matrices reales son mucho más pequeñas que 1024³ y el overhead por llamada
domina. Conclusión: con el kernel actual el motor sería inutilizable
incluso para el perfil de humo a contexto largo (el prefill es cuadrático
en longitud sin atención eficiente, que ni siquiera existe).

### 12.2 Causas concretas (en el código)

- `matmul` (`tensor.cpp:62-73`) llama a `at()` —con chequeo de rango y de
  límites y excepción— por cada acceso: en el bucle interno, por elemento
  de `B` y por elemento de salida. El compilador no puede vectorizar ni
  inlinear bien con excepciones en el camino caliente. Es la causa dominante
  (los ~0,5 GFLOP/s planos entre 256 y 1024 lo confirman: no escala).
- Cada op aloca su tensor resultado (`matmul`, `add`, `rms_norm`): tráfico
  de memoria innecesario en un forward real (capas encadenadas = alloc por
  op). Sin buffers reutilizables ni vistas.
- Sin paralelismo, sin SIMD explícito, sin threads, sin GPU (grep: 0 hits).
  Nada de esto es un defecto *hoy* (correctitud primero), pero es el techo.
- Lo que **no** es problema medido: acumulación float (hallazgo 12) y copias
  por retorno de valor (NRVO/move: lo devuelto se mueve, no se copia en
  caliente; el coste está en el `vector` recién alocado, no en la copia).

### 12.3 Optimizaciones, en orden y sin cambiar la arquitectura

1. **Benchmark primero** (target separado, tamaños 256/1024/4096): sin
   número base no se acepta ninguna optimización (regla del proyecto).
2. **Reescribir el interior de `matmul` sobre `values_.data()`/`span`** tras
   validar una sola vez, manteniendo `at()` público para el resto. Mismo
   contrato, misma semántica: es la ganancia grande esperada (suele ser
   10-50× en este patrón) y no requiere cambiar el API.
3. Acumular en `double` si se quiere consistencia (coste pequeño medido
   como aceptable en precisión; impacto en velocidad a medir).
4. Después, si el benchmark lo justifica: bloqueo de caché, SIMD con
   opción opt-in (nunca `-march=native` por defecto: rompe
   reproducibilidad), y solo entonces hilos (con orden de reducción
   determinista donde se requiera reproducibilidad).
5. Buffers/vistas y KV cache exigen decisión de diseño (§7.5) — fuera de
   este orden.

Memoria en inferencia (estimada para el objetivo dev, §7): ~25 MB de pesos
float32 + ~6 MB de KV a 2048 + activaciones despreciables por token. El
cuello de botella será siempre el `matmul`, no la memoria, a esta escala.

## 13. Tests y verificación

### 13.1 Qué hay

Un único ejecutable (`tests/tensor_tests.cpp`), harness artesanal
(`require()`+`exit`, `main` con try/catch), 3 funciones:

- `test_seeded_initialization`: misma semilla ⇒ mismos valores; semilla
  distinta ⇒ valores distintos. ✔ correcto y con valor.
- `test_matmul`: 2×3·3×2 comprobando forma y 2 de 4 elementos (58, 154) con
  tolerancia 1e-5. ✔ valores derivados a mano; parcial (no comprueba
  `at(0,1)` ni `at(1,0)`).
- `test_rms_norm`: forma preservada y todo finito. ⚠️ Insuficiente (ver M5):
  no comprueba ningún valor.

### 13.2 Qué se ejecutó en esta inspección (resultados reales)

CMake no está instalado en este entorno (`cmake: orden no encontrada`), así
que se usaron los sustitutos directos con `g++ -std=c++20` y los flags del
proyecto, afirmando solo esto:

| Comando (sustituto) | Resultado |
|---|---|
| `g++ -O2 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Iinclude src/tensor.cpp tests/tensor_tests.cpp` + ejecutar | `Numi-BOLT core tests passed`; 1 warning: `tensor.cpp:95` (`-Wconversion`) |
| Igual + `-fsanitize=address,undefined -fno-sanitize-recover=all` | Pasa, sin reportes |
| Tokenizer standalone (`tokenizer.cpp+example.cpp`, mismos warnings) | `IDs: 0 1 / Texto: hola mundo`, sin warnings |
| Probes numéricos en `/tmp/opencode/probe.cpp`, `probe2.cpp` | Hallazgos M1-M3, S8, hechos 12-13 y tabla §12.1 |

La puerta canónica sigue siendo la de CI (`cmake -S . -B build`,
`cmake --build`, `ctest`) en cuanto haya CMake disponible.

### 13.3 Qué falta probar

- **Unitarios**: `add` (valores), `matmul` completo (4/4 elementos,
  identidad, ceros), `rms_norm` contra referencia por elemento (incl. filas
  constantes, width=1, eps inválido), formas 1×N/N×1/1×1, **todos** los
  caminos de excepción (M6) incluyendo overflow de shape y datos NaN/Inf
  (comportamiento a fijar), determinismo repetido de `random_normal`.
- **Tokenizer**: dedup/orden de IDs, append de `<unk>`, encode conocido/
  desconocido, round-trip, decode OOV, entrada vacía, puntuación.
- **Integración** (cuando exista motor): forward de un bloque y del modelo
  completo contra referencia independiente (p.ej. cálculo en Python
  durante el desarrollo), máscara causal (sin fuga de futuro), RoPE,
  GQA con KV cache vs sin cache (equivalencia), greedy determinista,
  guardar/cargar round-trip del formato elegido.
- **Benchmarks**: `matmul` en varios tamaños, `rms_norm`, y tokens/s
  extremo a extremo del perfil dev cuando exista generación. Nunca
  assertions de tiempo dentro de los unitarios.

## 14. Problemas detectados (índice priorizado)

Detalle completo en §11; aquí solo el ranking para actuar:

| ID | Sev. | Problema | Lugar |
|---|---|---|---|
| M1 | 🔴 | `rms_norm` → ceros con valores ~1e20 (cast a float intermedio) | `src/tensor.cpp:95` |
| M2 | 🔴 | Sin validación de finitud de datos (NaN/Inf silenciosos) | `src/tensor.cpp:23-27` |
| M3 | 🔴 | Sin tope de alocación; `zeros({SIZE_MAX})` lanza `length_error` de `vector` | `src/tensor.cpp:11-32` |
| M4 | 🔴 | Tokenizer fuera de CMake/CI/tests | `CMakeLists.txt` (ausencia) |
| — | 🔴 | No existe cadena cargar→ejecutar un modelo (formato, config, kernels, generación) | Todo el repo (§7-§10) |
| S5 | 🟠 | Test `rms_norm` no comprueba valores | `tests/tensor_tests.cpp:28-33` |
| S6 | 🟠 | Cero tests de excepciones/`add`/overflow | `tests/tensor_tests.cpp` |
| S7 | 🟠 | `-Wconversion` permanente sin `-Werror` en CI | `src/tensor.cpp:95`, `ci.yml` |
| S8 | 🟠 | Token `""` fantasma si `unknown_token` vacío | `tokenizer/tokenizer.cpp:20-28` |
| S9 | 🟠 | `decode` OOV silencioso → `"<unk>"` | `tokenizer/tokenizer.cpp:56` |
| S10 | 🟠 | `normal_distribution` no portable entre stdlibs | `src/tensor.cpp:38-41` |
| S11 | 🟠 | CI solo Ubuntu/Release (sin sanitizers ni MSVC) | `.github/workflows/ci.yml` |
| 12-14 | ⚪ | Acumulación float / copias tokenizer / concurrencia: medidos o inexistentes hoy | §11 |

## 15. Funcionalidades pendientes

Según milestones no marcados en `docs/ARCHITECTURE.md` y la inspección:

1. Broadcasting, operaciones batched, softmax estable, RoPE, máscaras.
2. Autograd + gradient checks por diferencias finitas.
3. AdamW + checkpointing de estado del optimizador (+resume).
4. Tokenizer entrenado (corpus pipeline, vocabulario serializado) y su
   integración en CMake.
5. Forward del decoder + entrenamiento next-token (del entrenador externo;
   aquí: forward de inferencia equivalente).
6. Evaluaciones de contexto largo y código.
7. Torre de visión random-init + proyector + entrenamiento multimodal.
8. Optimización CPU, backends opcionales, API de despliegue.
9. *(Añadido por esta inspección, previo a todo lo anterior para el objetivo
   "ejecutar un modelo ya entrenado"):* formato de pesos + cargador seguro
   (§7-§8), config tipada, KV cache, sampling, bucle de generación.

## 16. Hoja de ruta técnica priorizada

Orden para llegar a "cargar y ejecutar el modelo entrenado" sin romper la
política del proyecto ni el orden dense-first ya decidido:

**P0 — Contrato de artefacto (decisiones + cimientos, sin kernels aún)**
- Decidir formato: lector SafeTensors propio *o* `numi_checkpoint_v1`
  diseñado aquí (con manifiesto SHA-256, nombres y orientación por tensor).
  Recomendación de esta inspección: empezar por un formato propio simple y
  validado *o* lector SafeTensors mínimo solo-lectura; GGUF queda fuera
  (§8.1). Criterio: pesos del perfil dev cargan y sus shapes/dtypes se
  validan contra config antes de alocar.
- Struct de config + parser JSON + validaciones cruzadas (§7.3).
- Tokenizer: cablear CMake + tests *antes* de tocar comportamiento (M4);
  definir artefacto de vocabulario versionado para el tokenizer entrenado.
- Arreglos M1/M3/S7 (una línea cada uno) con sus tests S5/S6.

**P1 — Kernels del bloque (contra referencias numéricas)**
- Embedding gather, ganancia en RMSNorm, silu/SwiGLU, softmax estable,
  RoPE, atención causal GQA densa (KV cache aún no), transposición o
  convención `[in,out]`. Cada kernel: valores de referencia independientes
  en tests, como ya hace `test_matmul`.

**P2 — Modelo y generación**
- Forward completo (bloque ×N + final norm + head, tying decidido),
  KV cache incremental con test de equivalencia vs forward completo,
  sampling (greedy primero), bucle de generación, entrada ejecutable mínima.
  Criterio: texto generado desde pesos aleatorios del perfil dev con
  semilla fija = salida de la referencia de desarrollo, token a token.

**P3 — Rendimiento medido**
- Benchmarks en el repo (§12.3.1), interior de `matmul` sobre spans (§12.3.2),
  y solo después SIMD/hilos con números.

**P4 — Extensiones**
- Cuantización (tras float32 verificado), backends GPU opcionales, visión —
  en ese orden, nunca antes que P1-P3. MoE sigue diferido por diseño.

Limpieza (auditoría Ponytail, menor): no se encontró código muerto que borrar
en el core — el "sobrante" del repo no es código, son 20 READMEs scaffold y un
mapa de estructura de carpetas inexistentes: útiles como intención, dañinos
si alguien los toma por implementación. Lean: -0 líneas de código, -0
dependencias posibles hoy.
