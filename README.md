# Numi-BOLT

Numi-BOLT is Numination's original C++ multimodal foundation model. One language backbone is intended to power both Numination Chat and Coder, with a separately trained vision tower connected to that decoder.

## Identity

- **BOLT-fast:** efficient memory use, incremental decoding, and cache-aware execution.
- **BOLT-capable:** general language modeling with code as a first-class training domain.
- **BOLT-vision:** a vision encoder trained from random initialization and aligned to the shared language representation.

These are engineering goals, not claims of measured speed or model quality.

## Model policy

- Initialize every trainable parameter from a reproducible random seed.
- Do not load third-party pretrained weights, adapters, tokenizer vocabularies, or teacher checkpoints.
- Study public C++ runtimes and research for engineering ideas, then implement BOLT independently.
- Keep Chat and Coder on the same language-model backbone.
- Train the visual encoder from random initialization and connect it to the shared language decoder.
- Record dataset provenance, licenses, deduplication, training stages, validation metrics, and checkpoint hashes.

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the target decoder, vision path, training requirements, and milestones.

The development smoke-test profile is [configs/bolt-dev.json](configs/bolt-dev.json). It is intentionally small and is not a production model configuration.

## Current status

The repository currently contains a C++20 tensor foundation: deterministic random initialization, tensor storage, rank-2 matrix multiplication, transpose, addition, multiplication, SiLU, RMSNorm, stable softmax, and numerical tests. Phase-by-phase engine status and blockers are tracked in `docs/ENGINE_PROGRESS.md`. It does **not** yet contain a complete Transformer, autograd, AdamW, trained tokenizer, vision tower, or trained checkpoint. No usable model weights are claimed to exist.

## Build and test

Requires a C++20 compiler and CMake 3.20 or newer.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

## Research references

- [ggml](https://github.com/ggml-org/ggml) — tensor operations and compute-backend design.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) — C/C++ inference runtime, cache handling, and multimodal serving.
- [rwkv.cpp](https://github.com/RWKV/rwkv.cpp) — recurrent-model inference and CPU-oriented implementation.

These are references only. BOLT does not reuse their model weights or claim their implementation as its own.

## Source archives

Use the workflow-generated `.tar.gz` release asset rather than GitHub's automatically generated source ZIP. The workflow verifies the archive and publishes a SHA-256 file alongside it. On Linux or Termux:

```sh
sha256sum -c numi-bolt-source.tar.gz.sha256
tar -xzf numi-bolt-source.tar.gz
```
