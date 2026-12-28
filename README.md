# Numi-BOLT

Numi-BOLT is Numination's original C++ language-and-vision model, designed to be trained from random initialization with its own tokenizer, datasets, and checkpoints.

## Model policy

- Initialize every trainable parameter from a reproducible random seed.
- Do not load third-party pretrained weights, adapters, or teacher checkpoints.
- Study public research and model cards for ideas, then implement independently.
- Keep Chat and Coder on the same language-model backbone.
- Train the visual encoder from random initialization and connect it to the shared language decoder.
- Record dataset provenance, licenses, deduplication, training stages, validation metrics, and checkpoint hashes.

## Current status

This repository is the C++ foundation, not a trained model. The first milestone is a dependency-light tensor core and numerical tests. Autograd, optimizer updates, the decoder-only Transformer, tokenizer training, and visual pretraining are subsequent milestones. No usable model weights are claimed to exist yet.

## Build and test

Requires a C++20 compiler and CMake 3.20 or newer.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

## Source archives

Use the workflow-generated `.tar.gz` release asset rather than GitHub's automatically generated source ZIP. The workflow verifies the archive and publishes a SHA-256 file alongside it. On Linux or Termux:

```sh
sha256sum -c numi-bolt-source.tar.gz.sha256
tar -xzf numi-bolt-source.tar.gz
```
