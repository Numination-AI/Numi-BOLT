# Engine progress

Status as of the Phase 0/1/6 audit. `BLOCKED` means a required external
contract (artifact, format, or convention) does not exist in the repo yet;
nothing is faked in its place.

| Phase | Component | Status | Source | Tests |
|---|---|---|---|---|
| 0 | Build foundation | TESTED | `CMakeLists.txt` (`numi_core`, `numi_core_tests`); CMake unavailable in the dev environment, validated with g++ C++20 + project warning flags | `tests/tensor_tests.cpp` |
| 1 | Tensor core | TESTED | `include/numi/tensor.hpp`, `src/tensor.cpp` | `tests/tensor_tests.cpp` (shapes, overflow, NaN/Inf, moved-from, ops) |
| 2 | Autograd | BLOCKED | Decision pending: ARCHITECTURE.md requires it for training; this engine is inference-first and training belongs to another owner | — |
| 3 | Tokenizer | BLOCKED | `tokenizer/` is a minimal whole-word demo, not wired into CMake; no trained vocabulary or training-pipeline contract exists | — |
| 4 | Model config | BLOCKED | `configs/bolt-dev.json` is a declarative smoke profile; no code reads it and no artifact contract defines the schema | — |
| 5 | Embeddings | NOT STARTED | Depends on Phase 4/10 (weight layout, tied-embedding convention) | — |
| 6 | Numerical ops | IMPLEMENTED | `transpose`, `multiply`, `silu`, stable `softmax` (last dimension, double accumulation) in Tensor; RoPE NOT STARTED (pairing convention unspecified) | reference-value tests in `tests/tensor_tests.cpp` |
| 7 | Attention/GQA | NOT STARTED | Depends on RoPE convention and weight orientation (Phase 10) | — |
| 8 | Transformer block | NOT STARTED | Depends on Phases 5–7 | — |
| 9 | Model assembly | NOT STARTED | Depends on Phases 4–8, 10 | — |
| 10 | Weight loading | BLOCKED | Only a format name exists (`numi_checkpoint_v1` in the dev profile); no producer, layout, or tensor naming contract | — |
| 11 | KV cache | NOT STARTED | Depends on Phase 7 | — |
| 12 | Generation | NOT STARTED | Depends on Phases 3, 9–11 | — |
| 13 | Public API | NOT STARTED | Depends on Phase 9 | — |
| 14 | Performance | IMPLEMENTED (partial) | matmul ~4.6 GFLOP/s at 1024³ (Release, direct re-measure in session notes); no engine-level benchmarks without a model | — |
| 15 | GPU | NOT STARTED | No hardware/toolchain requirement recorded | — |

Next actions, in order:

1. Training owner publishes the artifact contract: checkpoint layout,
   tensor names/shapes/dtype, weight orientation, tokenizer vocabulary and
   IDs, RoPE pairing convention. Unblocks Phases 3, 4, 10.
2. RoPE + attention masks (ARCHITECTURE.md milestone) once the pairing
   convention is fixed; then GQA (Phase 7) and the decoder block (Phase 8).
3. Decide Autograd ownership (Phase 2) before any training-side work.
