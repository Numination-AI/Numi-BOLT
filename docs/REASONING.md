# Reasoning — Numi-BOLT runtime

`numi::ReasoningEffort` y `numi::generate_with_effort()` (`include/numi/reasoning.hpp`,
`src/reasoning.cpp`) son un **control de presupuesto de generación**, no un motor de
razonamiento ni una cadena de pensamiento. El modelo no se asume entrenado para
producir razonamiento interno, y ningún nivel aumenta la inteligencia, veracidad ni
profundidad cognitiva del modelo por sí mismo.

## Qué es y qué no es

- Es un perfil de recursos: número de pases de generación, tope de tokens internos y
  pases de verificación con selección por mayoría.
- **No** es `chain-of-thought`, no inventa tokens especiales (`<think>`, `<analysis>`, …),
  no asume formato de razonamiento del modelo, no oculta estados internos ni añade
  instrucciones secretas al prompt.
- Cada nivel produce únicamente cambios reales y comprobables en la ejecución:
  más o menos pases, más o menos presupuesto de tokens, selección por mayoría entre
  candidatos completos.

## Niveles (`ReasoningEffort`)

| Nivel | `max_passes` | `max_internal_tokens` | `verification_passes` | Comportamiento real |
|---|---:|---:|---:|---|
| `none` | 1 | 1.000.000 (tope duro) | false | Un único pase greedo; equivale a `greedy_generate`. |
| `low` | 3 | 4096 | true | Pase 0 greedo + hasta 2 pases sampleados; mayoría entre completos. |
| `medium` | 5 | 16384 | true | Igual, presupuesto mayor. |
| `high` | 9 | 65536 | true | Igual, presupuesto mayor. |
| `max` | 17 | 262144 | true | Máximo presupuesto autorizado; límites duros siguen aplicados. |

Los valores son **predeterminados de configuración**, no valores empíricamente óptimos
para ningún modelo. Se centralizan en `reasoning_config_for()` y pueden sobrescribirse
antes de validar.

## Flujo de ejecución

1. Se valida `ReasoningConfig` (rango de pases, presupuesto, coherencia con el nivel).
2. `none` → exactamente un pase greedo.
3. Con verificación → `passes_planned` pases; el 0 es greedo, los siguientes samplean
   candidatos con `sample_token` (seed derivado de `seed + pass`).
4. Cada pasa usa un `KvCache` propio (prefill del prompt + decode incremental), sin
   duplicar la caché del modelo ni poseerla.
5. Se aplica selección por mayoría entre candidatos completos; los empates ganan el
   pase más temprano.
6. Se respetan: `answer_length`, `eos_token_id`, `max_sequence_length`, presupuesto de
   tokens internos, cancelación atómica y límites duros (`kHardPassCap`, `kHardInternalTokenCap`).
7. Se devuelve `ReasoningResult` con los ids generados y `ReasoningReport` (nivel
   solicitado/efectivo, pases planeados/usados, tokens internos, agotamiento de
   presupuesto, cancelación, finalización).

## Integración

- **Generation:** reutiliza `Transformer::prefill` / `decode_token` y
  `numi::sample_token` / `numi::greedy_token`. No implementa un segundo loop de
  sampling ni duplica `GenerationConfig`.
- **Sampling:** se invoca mediante la API existente (`SamplingOptions`); la seed del
  usuario se preserva (derivada por pase).
- **KV Cache:** cada pasa crea su propio `KvCache` vacío; no se comparte entre pases ni
  entre solicitudes. No hay segundo KV Cache.
- **Tokenizer:** no se toca. No se asumen IDs de tokens especiales ni se inventan tokens.
- **ModelConfig:** se lee solo para dimensiones y límites; no se modifica.

## Métricas (`ReasoningReport`)

`requested`, `passes_planned`, `passes_used`, `internal_tokens_generated`,
`budget_exhausted`, `cancelled`, `completed`. Los contadores solo cuentan tokens
generados (no el prompt) y se actualizan tras una operación completada.

## Errores y validación

Todos los errores son `std::invalid_argument` con mensaje descriptivo, antes de tocar
el estado del modelo:
- prompt vacío, `answer_length` cero o superior al presupuesto,
- temperatura no finita / no positiva,
- `max_passes` fuera de rango, presupuesto fuera de rango,
- `none` con varios pases o verificación, verificación con menos de dos pases.

## Thread safety

No hay estado global mutable. Cada solicitud construye sus propios `KvCache` y pases,
por lo que dos llamadas concurrentes con objetos distintos no comparten estado. El
`Transformer` subyacente es de solo lectura tras la construcción; su concurrencia no
está especificada por este subsistema.

## Limitaciones

- Ningún nivel garantiza mejores respuestas; más tokens generados ≠ mejor calidad.
- Requiere un `Transformer` ya construido (pesos sintéticos en pruebas; ningún
  checkpoint real cargado).
- Sin tokenizer real ni vocabulario de LLM: no hay compatibilidad afirmada con modelos
  entrenados.
- `docs/MODEL_COMPATIBILITY_CONTRACT.md` especifica lo que falta del training owner.
