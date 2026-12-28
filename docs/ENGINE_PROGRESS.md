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
| 3 | Tokenizer | BLOCKED | `tokenizer/` is a minimal whole-word demo, not wired into CMake; no trained vocabulary or training-pipeline contract | — |
| 4 | Model config | IMPLEMENTED | `ModelConfig` in `include/numi/config.hpp`: internal typed dimensions + explicit RoPE choices, validated; no file schema | divisibility/zero/epsilon/theta cases |
| 5 | Embeddings | IMPLEMENTED | Lookup inside `Transformer::forward` (vocab-bounds checked) | tiny transformer forward |
| 6 | Numerical ops | IMPLEMENTED | RoPE with explicit pairing (`interleaved`/`split_half`), theta and position offset, in `src/rope.cpp` | rotation references for both pairings, offsets, invalid configs |
| 7 | Attention/GQA | IMPLEMENTED | `attention()` in `src/attention.cpp`: GQA grouping, scaling, causal masking, optional per-head RoPE | manual scores, GQA broadcast, causal isolation, full-vs-incremental equivalence |
| 8 | Transformer block | IMPLEMENTED | Pre-norm block in `src/transformer.cpp` (ARCHITECTURE.md order, SwiGLU) | shape validation, tiny forward |
| 9 | Model assembly | IMPLEMENTED | `Transformer` (embeddings, blocks, final norm, tied or untied LM head) with internal [in, out] weight layout | deterministic synthetic forward, tied/untied |
| 10 | Weight loading | BLOCKED | Only a format name exists (`numi_checkpoint_v1` in the dev profile); no producer/layout/naming contract | — |
| 11 | KV cache | IMPLEMENTED | `KvCache` in `src/kv_cache.cpp` (per-layer rows, capacity, reset); NOT yet wired into `Transformer` generation, which recomputes the full sequence | cached-vs-full attention equivalence at every position |
| 12 | Generation | IMPLEMENTED (partial) | Greedy generation + temperature/top-k/top-p sampling in `src/sampling.cpp`; no tokenizer, no KV-cache reuse in the loop; repetition penalty not implemented | determinism, EOS stop, truncation cases |
| 13 | Public API | NOT STARTED | Depends on Phase 10 (load from artifact) | — |
| 14 | Performance | IMPLEMENTED (partial) | matmul ~4.6 GFLOP/s at 1024³; dev-profile synthetic forward (hidden 256, 6 layers, seq 16) ~82 ms, greedy 8 tokens ~631 ms with full recompute (Release, local, single run) | benchmarks not in the test suite |
| 15 | GPU | NOT STARTED | No hardware/toolchain requirement recorded | — |

Next actions, in order:

1. Training owner publishes the artifact contract: checkpoint layout,
   tensor names/shapes/dtype, weight orientation, tokenizer vocabulary and
   IDs, RoPE pairing. Unblocks Phases 3 and 10, then 13.
2. Wire `KvCache` into `Transformer` forward for incremental decoding
   (the cache and its equivalence test already exist; generation currently
   recomputes the full sequence).
3. Decide Autograd ownership (Phase 2) before any training-side work.
