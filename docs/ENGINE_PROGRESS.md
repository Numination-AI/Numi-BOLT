# Engine and training progress

This file distinguishes the C++ inference runtime from the PyTorch training pipeline. A component is considered implemented only when its source and tests exist. No model quality or benchmark claim follows from code completion alone.

| Area | Status | Implementation |
|---|---|---|
| C++20 build and tensor core | Implemented | CMake, dense float32 tensors, matrix multiplication, normalization, activations and numerical tests |
| Native tokenizer | Implemented | C++ Byte-Level BPE trainer, versioned numi_tokenizer_v1 artifact, special tokens, reversible byte fallback and CTest suite |
| Tokenizer bridge | Implemented | Python reader/encoder for the exact native BPE merges and vocabulary; tokenizer artifact SHA-256 recorded in exports |
| C++ model config | Implemented | Typed ModelConfig plus flat config.json reader with validation |
| C++ Transformer | Implemented | Embeddings, RMSNorm, interleaved/split-half RoPE, causal GQA, SwiGLU and tied/untied LM head |
| C++ SafeTensors loader | Implemented | Strict tensor names and shapes, dtype conversion, offset validation, finite-value checks and transactional model construction |
| C++ generation | Implemented | Greedy and sampled autoregressive decoding, top-k/top-p and incremental KV cache |
| C++ Chat/Coder executable | Implemented | examples/chat.cpp loads config, weights and native tokenizer; /chat, /coder, /reset and /exit modes |
| Training autograd | Implemented in PyTorch | training/bolt.py uses PyTorch autograd; no separate C++ autograd engine is required by this pipeline |
| Random-init pretraining | Implemented | training/train.py, causal next-token objective, AdamW, mixed precision, gradient accumulation, two-process DDP, validation and checkpoint resume |
| Supervised fine-tuning | Implemented | training/sft.py trains assistant output tokens while masking system/user prefix tokens |
| C++ checkpoint export | Implemented | SafeTensors tensor names match ModelWeightNames; PyTorch linear matrices are explicitly transposed to C++ [input, output] layout |
| Training tests | Implemented | training/tests/test_training.py covers BPE round-trip, model backward pass, export shapes and SFT label masking |
| C++ CUDA inference | Not started | The current C++ runtime is CPU-based. Kaggle GPUs are used by PyTorch training, not by the C++ executable |
| Vision tower and image-text training | Not started | The language backbone and text pipeline are implemented separately from the future vision path |

## Training artifact contract

The PyTorch exporter writes four inference artifacts together:

- model.safetensors
- config.json
- numi_tokenizer.json
- manifest.json

The training checkpoint last.pt additionally stores optimizer state and step information so a Kaggle run can resume. The artifact naming, dimensions, matrix orientation and tokenizer IDs are defined in docs/MODEL_COMPATIBILITY_CONTRACT.md.

## Verified locally

- Python modules compile with py_compile.
- Three training unit tests pass: tokenizer/Unicode round-trip, model forward/backward plus C++ export shapes, and SFT prompt masking.
- A tiny CPU pretraining smoke run completed and exported best/final artifacts.
- A tiny CPU SFT smoke run completed and exported a C++-compatible checkpoint.
- The config reader and Chat CLI received compile/syntax checks in isolation.

These are software smoke tests, not a completed Kaggle run or a trained-quality evaluation. The GitHub Actions C++ build is the source of truth for the full clean-repository build; check its run status before calling the remote build green.

## Remaining engineering work

1. Run the small two-GPU Kaggle smoke command in training/README.md, verify both devices participate, and record peak memory, tokens/second and validation loss.
2. Run a real random-init pretraining experiment, then SFT on a separately curated instruction dataset.
3. Test the exported checkpoint end-to-end in the C++ CLI and compare a fixed set of prompt logits against the PyTorch model within a documented tolerance.
4. Optimize native BPE training for large corpora; the current trainer recomputes pair counts after every merge, so use a measured, bounded tokenizer sample first.
5. Build CUDA inference and batched prefill only after the CPU reference path remains numerically correct.
6. Implement and train the BOLT vision path as a separate measured multimodal stage.
