# Engine progress

`BLOCKED` = a required external contract (artifact, format, or convention)
does not exist in the repo yet. `IMPLEMENTED` components use explicit,
architecture-independent interfaces and synthetic weights in tests only;
nothing here has run a trained model.

| Phase | Component | Status | Source | Tests |
|---|---|---|---|---|
| 0 | Build foundation | TESTED | `CMakeLists.txt` (`numi_core` includes all engine sources; `numi_core_tests`); CMake unavailable locally, validated with g++ C++20 + project warning flags | `tests/tensor_tests.cpp` |
| 1 | Tensor core | TESTED | `include/numi/tensor.hpp`, `src/tensor.cpp` (matmul, transpose, add/subtract/multiply/scale, silu, weighted RMSNorm, stable softmax) | shapes, overflow, NaN/Inf, moved-from, reference values |
| 2 | Autograd | BLOCKED | Decision pending: ARCHITECTURE.md requires it for training; engine is inference-first, training has another owner | — |
| 3 | Tokenizer | IMPLEMENTED y probado | `tokenizer/tokenizer.{hpp,cpp}`: Byte-Level BPE entrenable desde cero, independiente de `numi_core` y del Transformer. Vocabulario aprendido de un corpus propio, fusiones deterministas, tokens especiales configurables, artefacto `numi_tokenizer.json` versionado, reversibilidad byte a byte (`decode(encode(texto)) == texto`). Wired into CMake as `numi_tokenizer` library + `numi_tokenizer_tests` CTest. No depende de vocabularios de terceros ni de modelos base. | `tests/tokenizer_tests.cpp`: estado sin entrenar, entrenamiento y vocab, determinismo, reversibilidad ASCII/Unicode/emoji/bytes 0..255, tokens especiales, add_bos/eos, skip_special_tokens, batch, save/load round-trip, archivo corrupto, validación de configuración |
| 4 | Model config | IMPLEMENTED | `ModelConfig` in `include/numi/config.hpp`: internal typed dimensions + explicit RoPE choices, validated; no file schema | divisibility/zero/epsilon/theta cases |
| 5 | Embeddings | IMPLEMENTED | Lookup inside `Transformer::forward` (vocab-bounds checked) | tiny transformer forward |
| 6 | Numerical ops | IMPLEMENTED | RoPE with explicit pairing (`interleaved`/`split_half`), theta and position offset, in `src/rope.cpp` | rotation references for both pairings, offsets, invalid configs |
| 7 | Attention/GQA | IMPLEMENTED | `attention()` in `src/attention.cpp`: GQA grouping, scaling, causal masking, optional per-head RoPE | manual scores, GQA broadcast, causal isolation, full-vs-incremental equivalence |
| 8 | Transformer block | IMPLEMENTED | Pre-norm block in `src/transformer.cpp` (ARCHITECTURE.md order, SwiGLU) | shape validation, tiny forward |
| 9 | Model assembly | IMPLEMENTED | `Transformer` (embeddings, blocks, final norm, tied or untied LM head) with internal [in, out] weight layout | deterministic synthetic forward, tied/untied |
| 10 | Weight loading | IMPLEMENTED (SafeTensors reader) | `include/numi/weight_loader.hpp`, `src/weight_loader.cpp`: validated SafeTensors parser (header length, JSON header, dtype/shape/data_offsets, offset overlap, byte-size overflow, dtype conversion to float32 with finiteness check), `WeightFile::tensor(name)`, `build_model()` with strict name→parameter mapping and unexpected/missing-weight errors, `load_model()` with measured `LoadReport`. Tied embeddings refuse a stray lm_head. | `tests/weight_loader_tests.cpp`: round-trip f32/f16/bf16/f64, subnormal/inf/NaN rejection, corrupt files (truncated, bad header, bad JSON, duplicate names, overlap), model building tied/untied/transposed/missing/unexpected, report fields |
| 11 | KV cache | INTEGRATED | `KvCache` in `src/kv_cache.cpp` (per-layer rows, capacity, reset), wired into `Transformer::prefill`/`decode_token` and `DecoderBlock::forward_token` (post-RoPE keys cached); cross-layer position continuity enforced | prefill/decode logits match full forward; cached-vs-full attention equivalence |
| 12 | Generation | IMPLEMENTED | Greedy (`greedy_generate`) and sampled (`generate`) autoregressive generation with KV-cache reuse in `src/sampling.cpp`; both stop at EOS or a full context. Sampling (temperature/top-k/top-p, seeded) integrated with KV cache. No tokenizer; repetition penalty not implemented | cached generation == full-recompute simulation, EOS stop, context-limit stop, greedy vs sampled determinism |
| 12b | Reasoning effort | IMPLEMENTED (runtime budget only) | Five-level `ReasoningEffort` + validated budgets + controller in `src/reasoning.cpp`: pass 0 greedy, further passes sampled candidates with majority selection, internal-token/pass caps and atomic cancellation enforced, full report (requested/planned/used/exhausted/cancelled/completed). This controls compute spent; it is not a reasoning trace and no trained-model benefit is claimed | all levels, budget exhaustion fallback to greedy, pre-cancelled run, EOS completion |
| 13 | Public API | IMPLEMENTED | `include/numi/inference.hpp` + `src/inference.cpp`: `Model::load(path, config)` builds a `Transformer` from a SafeTensors checkpoint (transactional), `Model::forward` and `Model::generate` (greedy or sampled, KV-cache reuse). Example: `examples/minimal_usage.cpp` (end-to-end synthetic load + generate) | synthetic SafeTensors load + greedy + sampled generation |
| 14 | Performance | IMPLEMENTED (measured) | `benchmarks/engine_benchmarks.cpp`: reproducible wall-clock benchmarks for matmul, RMSNorm, softmax, RoPE, attention (GQA), KV cache, transformer forward, and generation. Run separately; no timing assertions in unit tests. Measured on this host, `-O2`, tiny synthetic model | `benchmarks/engine_benchmarks.cpp` (real measurements, no invented numbers) |
| 15 | GPU | NOT STARTED | No hardware/toolchain requirement recorded | — |

Next actions, in order:

1. Training owner publishes the artifact contract (`docs/MODEL_COMPATIBILITY_CONTRACT.md`): checkpoint layout,
   tensor names/shapes/dtype, weight orientation, tokenizer vocabulary and
   IDs, RoPE pairing. Unblocks a real-tokenizer integration and a real-model
   smoke test.
2. Prefill currently processes the prompt token-by-token through the
   incremental path; a batched-matrix prefill would be faster. `KvCache`
   already supports it (append per layer after a full-sequence pass).
3. Decide Autograd ownership (Phase 2) before any training-side work.
4. Build artifact contract validation end-to-end with a real trained model
   once the training owner publishes the checkpoint and tokenizer.
