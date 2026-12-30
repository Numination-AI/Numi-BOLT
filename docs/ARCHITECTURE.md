# Numi-BOLT architecture

## Identity

Numi-BOLT is Numination's original decoder-only language model. One language backbone serves both Numination Chat and Coder. Product behavior is selected by system instructions and tools, not by swapping to a different language model.

BOLT has three intended properties:

- **Bolt-fast:** bounded memory, incremental decoding and cache-aware execution.
- **Bolt-capable:** general language modeling with code as a first-class training domain.
- **Bolt-vision:** a future visual encoder projected into the shared language representation.

These are engineering targets, not claims of benchmark quality.

## Implementation split

- C++20 provides the reference inference runtime, native tokenizer, SafeTensors loader, KV cache and interactive Chat/Coder CLI.
- Python/PyTorch provides model autograd, random-init pretraining, supervised fine-tuning, two-GPU DDP and checkpoint export.
- The PyTorch model mirrors the C++ inference graph. The artifact contract defines tensor names, shapes, vocabulary IDs and matrix layout.
- The C++ runtime is CPU-based today. Kaggle GPUs accelerate the PyTorch training pipeline; they do not accelerate the C++ inference executable.

## Research references (engineering ideas only)

- ggml: tensor layouts, compute graphs, backend abstraction and memory-aware execution.
- llama.cpp: practical C/C++ model runtime, KV cache, quantized inference and multimodal serving.
- RWKV-7 / rwkv.cpp: alternative recurrent-state designs.
- Public papers for GQA, RoPE, RMSNorm, SwiGLU and vision-language alignment.

These projects are references, not sources of model weights, adapters, checkpoints or tokenizer vocabularies. BOLT is initialized and trained independently.

## Language backbone

The implemented language path is a pre-normalized decoder-only causal Transformer:

1. Token embedding.
2. Repeated decoder blocks:
   - RMSNorm.
   - Interleaved rotary positional embedding (RoPE).
   - Dense causal grouped-query self-attention (GQA).
   - Residual connection.
   - RMSNorm.
   - SwiGLU feed-forward network.
   - Residual connection.
3. Final RMSNorm and language-model head.

The current PyTorch training path and C++ runtime use dense global causal attention. Local-window/global attention schedules, MoE and other attention variants are research extensions; they are not silently implied by the architecture or current checkpoint.

## Vision path (future)

- Patch embedding from raw pixels.
- Vision Transformer blocks initialized from BOLT's own random seed.
- A learned projection maps visual tokens to the language hidden size.
- Visual tokens are inserted into the shared decoder sequence using explicit modality markers.
- Image-text alignment and joint multimodal training are separate measured stages.

The vision path is not implemented or trained by the current language-model pipeline. OCR, object understanding, charts and screenshots must be trained and evaluated before being claimed as supported capabilities.

## Training pipeline

The training code lives under training/:

- bolt.py defines the PyTorch model, native tokenizer bridge and C++ SafeTensors exporter.
- train.py performs causal next-token pretraining from random initialization with AdamW, mixed precision, gradient accumulation, DDP, validation and resumable checkpoints.
- sft.py performs supervised fine-tuning. It masks system/user prompt tokens and applies loss to assistant response tokens.
- chat_format.py defines the shared System/User/Assistant conversation format for Chat and Coder.

All model parameters are initialized from a documented random seed. No third-party pretrained weights, adapters, tokenizers or teacher checkpoints are loaded.

The tokenizer is trained separately with the native C++ Byte-Level BPE implementation using a corpus sample. Its exact artifact is then used for both pretraining and SFT. The model vocabulary size is derived from that artifact.

Dataset provenance, licenses, deduplication, data mixtures, held-out validation, benchmark metrics and checkpoint hashes must be recorded. A short Kaggle run is an engineering experiment, not evidence of production-quality language ability.

## Runtime and portability

Keep model math, training, serialization and inference APIs separate. The C++ CPU implementation is the correctness reference. The PyTorch graph is the training implementation. Cross-runtime logit comparison on identical token sequences is required before releasing a trained checkpoint.

Optimized C++ SIMD/CUDA backends and batched prefill can be added later without changing the model definition or loading external weights.

## Development profile

configs/bolt-dev.json is a deliberately small architecture smoke-test profile. It is not the default production model configuration and does not represent a trained checkpoint. The actual training dimensions are selected through training/train.py arguments and stored in the emitted config.json.

## Milestones

- [x] C++20 tensor core, deterministic initialization, numerical operations and tests.
- [x] Native Byte-Level BPE tokenizer, serialization, reversibility tests and CMake integration.
- [x] C++ causal Transformer, RoPE, GQA, SwiGLU, KV cache, generation and SafeTensors loading.
- [x] C++ config reader and interactive Chat/Coder executable.
- [x] PyTorch random-init language model matching the C++ tensor contract.
- [x] Two-GPU pretraining pipeline with AdamW, mixed precision, DDP, validation and resume.
- [x] Supervised assistant fine-tuning with prompt-label masking.
- [x] C++-compatible checkpoint exporter, config and manifest with SHA-256.
- [ ] Run the documented two-GPU Kaggle smoke test and record hardware metrics.
- [ ] Train and evaluate a full corpus-backed checkpoint; verify PyTorch/C++ logit parity.
- [ ] Long-context and code benchmarks on held-out datasets.
- [ ] Random-init vision tower and visual projector.
- [ ] Joint image-text training and multimodal evaluations.
- [ ] C++ CUDA inference backend and optimized batched prefill.

A completed code milestone does not mean the model has already been trained, benchmarked or shown to be useful. Keep code status and model quality as separate claims.
