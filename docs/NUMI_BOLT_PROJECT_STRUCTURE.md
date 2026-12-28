# Numi-BOLT — estructura de módulos

Mapa objetivo del proyecto. Los módulos se implementarán gradualmente; que aparezcan aquí no significa que ya estén terminados.

```text
numi-bolt/
├── core/
│   ├── tensor/
│   ├── device/
│   ├── memory/
│   ├── compute/
│   ├── kernels/
│   └── allocator/
├── autograd/
│   ├── operations/
│   ├── gradients/
│   └── graph/
├── tokenizer/
│   ├── tokenizer.hpp
│   ├── tokenizer.cpp
│   ├── example.cpp
│   ├── tests/
│   └── data/
├── embeddings/
│   ├── word/
│   ├── position/
│   └── learned/
├── transformer/
│   ├── decoder/
│   ├── encoder/
│   ├── attention/
│   ├── normalization/
│   ├── feed_forward/
│   ├── layers/
│   ├── blocks/
│   └── cache/
├── attention/
│   ├── gqa/
│   ├── mha/
│   ├── local/
│   ├── global/
│   ├── rope/
│   └── masks/
├── optimizers/
│   ├── adamw/
│   ├── sgd/
│   └── schedulers/
├── inference/
│   ├── engine/
│   ├── sampling/
│   ├── generation/
│   ├── batching/
│   └── streaming/
├── training/
│   ├── config/
│   ├── checkpoints/
│   ├── metrics/
│   ├── losses/
│   ├── precision/
│   ├── distributed/
│   └── evaluation/
├── models/
│   ├── numi_bolt/
│   ├── config/
│   ├── weights/
│   └── registry/
├── multimodal/
│   ├── vision/
│   ├── audio/
│   ├── video/
│   └── fusion/
├── vision/
│   ├── encoder/
│   ├── patches/
│   ├── ocr/
│   ├── objects/
│   └── diagrams/
├── memory/
│   ├── short_term/
│   ├── long_term/
│   ├── retrieval/
│   └── storage/
├── api/
│   ├── routes/
│   ├── middleware/
│   └── types/
├── formats/
│   ├── gguf/
│   ├── safetensors/
│   └── conversion/
├── quantization/
│   ├── int8/
│   ├── int4/
│   └── calibration/
├── runtime/
│   ├── backend/
│   ├── cpu/
│   ├── gpu/
│   ├── scheduler/
│   └── workers/
├── integrations/
│   ├── numination_chat/
│   ├── numination_coder/
│   └── huggingface/
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── performance/
│   └── regression/
├── benchmarks/
│   ├── inference/
│   └── training/
├── docs/
│   ├── architecture/
│   ├── development/
│   └── formats/
├── scripts/
│   ├── build/
│   ├── training/
│   ├── conversion/
│   └── testing/
├── configs/
│   ├── model/
│   ├── runtime/
│   └── training/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── tokenized/
│   └── evaluation/
├── logs/
├── checkpoints/
└── exports/
```

## Estado de implementación

- El repositorio ya contiene una base C++20.
- El tokenizador añadido es una versión mínima por palabras completas.
- El tokenizador todavía no implementa Unigram ni segmentación en subpalabras.
- Los módulos del mapa son una organización objetivo, no componentes terminados.
