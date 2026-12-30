# Numi-BOLT

Numi-BOLT is Numination's original C++20 decoder-only language-model runtime. One shared language backbone is intended to power Numination Chat and Numi Coder. Its training pipeline uses PyTorch for GPU autograd and multi-GPU execution, then exports a checkpoint that the C++ runtime loads.

All model weights are initialized from a reproducible random seed. The project does not load third-party pretrained weights, adapters, teacher checkpoints or tokenizer vocabularies.

## Model design

- Causal Transformer decoder with RMSNorm, interleaved RoPE, grouped-query attention and SwiGLU.
- One model for Chat and Coder; product behavior is selected by system instructions and tools.
- Native Byte-Level BPE tokenizer trained from the project's own corpus.
- SafeTensors checkpoint loading, incremental decoding and KV cache in the C++ runtime.

These describe the implementation and engineering target. They do not claim benchmark quality or production readiness.

## Training on Kaggle with two GPUs

The training pipeline and complete commands are documented in training/README.md.

The required stages are:

1. Train the native BOLT tokenizer on a representative, cleaned corpus sample.
2. Pretrain from random initialization using causal next-token prediction.
3. Supervised-fine-tune the same backbone on high-quality assistant examples for Chat and Coder.
4. Evaluate held-out loss and task-specific prompts before selecting a checkpoint.

The pipeline uses torchrun with two processes for two-GPU training, mixed precision, AdamW, gradient accumulation, validation, checkpoints and resume support. Do not expect a short two-GPU run to match models trained on trillions of tokens. Begin with the small experiment in the training guide, measure memory and throughput, then scale cautiously.

## Training artifacts and C++ compatibility

The exporter writes these files together:

- model.safetensors — weights using the exact tensor names expected by the C++ SafeTensors loader.
- config.json — flat model configuration read by numi::load_model_config().
- numi_tokenizer.json — the exact native tokenizer artifact used during training.
- manifest.json — tokenizer and weight SHA-256 hashes, tensor count and initialization policy.
- last.pt — resumable PyTorch model and optimizer state, stored separately from the inference export.

PyTorch linear matrices are transposed during export because the C++ runtime uses [input_dim, output_dim] layout. Tied embeddings do not export a separate lm_head tensor. The exporter does not guess tensor names or shapes.

## Build and test the C++ runtime

Requires CMake 3.20+ and a C++20 compiler.

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --parallel 2
    ctest --test-dir build --output-on-failure

Train the native tokenizer from a UTF-8 corpus file:

    ./build/numi_tokenizer_train CORPUS.txt numi_tokenizer.json 8192 2

Run a trained checkpoint:

    ./build/numi_chat CONFIG.json MODEL.safetensors numi_tokenizer.json

The CLI supports /coder, /chat, /reset and /exit. The current C++ inference kernels are CPU-based; the two Kaggle GPUs accelerate training, not this inference executable. CUDA inference and optimized batched prefill remain future work.

## Research references

The following public projects are references for training workflows and systems engineering only:

- https://github.com/karpathy/nanochat
- https://github.com/huggingface/smollm
- https://github.com/allenai/OLMo-core
- https://github.com/ggml-org/ggml
- https://github.com/ggml-org/llama.cpp

BOLT's model weights and tokenizer are trained independently. No pretrained artifacts from these projects are used.
