# Numi-BOLT architecture

## Identity

Numi-BOLT is Numination's original C++ multimodal foundation model. One decoder backbone serves both Numination Chat and Coder. Product behavior is selected by system instructions and tools, not by swapping to a different language model.

BOLT is designed around three properties:

- **Bolt-fast:** bounded memory, efficient inference, incremental decoding, and cache-aware execution.
- **Bolt-capable:** strong general language modeling with code as a first-class training domain.
- **Bolt-vision:** images are encoded by an independently trained visual tower and projected into the same language representation space.

The name describes the engineering target; it is not a claim that speed or quality has already been measured.

## Research references (ideas only)

- `ggml`: tensor layouts, compute graphs, backend abstraction, and memory-aware execution.
- `llama.cpp`: practical C/C++ model runtime, KV cache, quantized inference, and multimodal serving.
- `rwkv.cpp` / RWKV-7: recurrent-state alternatives and CPU-oriented inference.
- Public model cards and papers for GQA, RoPE, RMSNorm, SwiGLU, local/global attention, and vision-language alignment.

These projects are references, not BOLT dependencies or sources of pretrained weights. No third-party model weights, adapters, tokenizer vocabulary, or checkpoint will initialize BOLT.

## Language backbone (target design)

A pre-normalized decoder-only causal Transformer:

1. Token embedding.
2. Repeated decoder blocks:
   - RMSNorm.
   - Rotary positional embedding (RoPE).
   - Grouped-query causal self-attention (GQA).
   - Residual connection.
   - RMSNorm.
   - SwiGLU feed-forward network.
   - Residual connection.
3. Final RMSNorm and language-model head.

The first research configuration alternates local-window attention with periodic global-attention blocks. This is a testable design choice, not a claim that it is universally better. The attention pattern must be validated against long-context retrieval and code-completion tests before scaling.

The first implementation should use dense attention and a simple dense MLP. Mixture-of-Experts is explicitly deferred until the dense training path is numerically correct; adding MoE too early increases routing, balancing, and debugging complexity.

## Vision path (target design)

- Patch embedding from raw pixels.
- Vision Transformer blocks initialized from BOLT's own random seed.
- A learned projection maps visual tokens to the language hidden size.
- Visual tokens are inserted into the shared decoder sequence using explicit modality markers.
- Image-text alignment and joint multimodal training are separate measured stages.

OCR, object understanding, charts, and screenshots are capabilities to train and evaluate, not features implied by the architecture alone.

## Training requirements

- Initialize all trainable tensors from a documented seed; never load pretrained checkpoints.
- Implement reverse-mode automatic differentiation or a verified graph-backpropagation engine.
- Add gradient checks against finite differences before training.
- Implement AdamW with gradient clipping, warmup, cosine decay, and checkpoint-resume tests.
- Train the tokenizer from the approved corpus; do not borrow a pretrained vocabulary.
- Track corpus provenance, licenses, deduplication, data mixtures, validation loss, code benchmarks, and multimodal evaluations.
- Save checkpoints atomically with config, tokenizer version, optimizer state, step, and SHA-256 manifest.

## Runtime and portability

C++20 is the primary language. Keep model math, training, serialization, and inference APIs separate. CPU is the correctness baseline; optimized SIMD/GPU backends are later additions. An optional ggml backend may be evaluated for execution kernels, but it must not silently change the model definition or load external weights.

## Development profile

`configs/bolt-dev.json` is a deliberately small architecture smoke-test profile. It is not the intended production size and does not represent a trained checkpoint.

## Milestones

- [x] C++20 project, basic tensor storage, deterministic initialization, matrix multiply, RMSNorm, numerical smoke tests.
- [ ] Tensor broadcasting, batched operations, stable softmax, RoPE, attention masks.
- [ ] Autograd and finite-difference gradient checks.
- [ ] AdamW and optimizer-state checkpointing.
- [ ] Tokenizer training and corpus pipeline.
- [ ] Decoder forward pass and next-token training.
- [ ] Long-context and code evaluations.
- [ ] Random-init vision tower and visual projector.
- [ ] Joint image-text training and multimodal evaluations.
- [ ] CPU optimization, optional accelerated backends, and deployment API.

A milestone is complete only when code, tests, and reproducible metrics exist in the repository.
