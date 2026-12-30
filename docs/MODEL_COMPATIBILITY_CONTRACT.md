# Numi-BOLT model and checkpoint compatibility contract

This is the shared contract between the PyTorch training pipeline and the C++20 inference runtime. It is now consumed by the training exporter and the C++ config loader. It must be changed in both places together.

All trainable weights and the native tokenizer are learned from Numination's own approved training corpus. Do not load third-party model weights, tokenizer vocabularies, adapters or teacher checkpoints.

## 1. Model configuration

The initial Kaggle experiment defaults are intentionally small:

| Field | Initial default |
|---|---:|
| Architecture | Decoder-only causal Transformer, pre-norm |
| vocab_size | Exact size of the trained numi_tokenizer_v1 vocabulary |
| hidden_size | 512 |
| intermediate_size | 1408 |
| num_layers | 8 |
| num_attention_heads | 8 |
| num_key_value_heads | 2 |
| max_sequence_length | 1024 |
| rms_epsilon | 0.00001 |
| rope_theta | 10000.0 |
| rope_pairing | interleaved |
| tie_word_embeddings | true |
| Projection biases | none |
| Feed-forward | SwiGLU |
| Attention | Dense causal grouped-query attention |

The CLI can override dimensions. Never change dimensions between a resumed run and its checkpoint. The actual vocabulary size is read from the native tokenizer artifact; it is not guessed from the target vocabulary size passed to the tokenizer trainer.

## 2. Runtime config.json schema

The exporter writes a flat JSON object with these required fields:

- model_type: numi_bolt
- initialization: random
- pretrained_weights: false
- vocab_size
- hidden_size
- intermediate_size
- num_layers
- num_attention_heads
- num_key_value_heads
- max_sequence_length
- rms_epsilon
- rope_theta
- rope_pairing: interleaved or split_half
- tie_word_embeddings: boolean

The config loader rejects other model types, non-random initialization, pretrained_weights=true, missing fields and invalid dimensions. Training-specific metadata such as seed, attention description, matrix layout and tokenizer format may also appear; unknown metadata fields are ignored by the C++ reader.

## 3. Tokenizer artifact

The format is numi_tokenizer_v1 using byte_level_bpe. The native trainer is tokenizer/tokenizer.cpp and the artifact is numi_tokenizer.json.

- Every byte 0..255 has a base token, so arbitrary byte sequences are representable.
- Special tokens are reserved before byte tokens. With the default distinct special strings the order is BOS, EOS, PAD, UNK, MASK, SEP, CLS, followed by byte tokens 0..255.
- Learned merges follow in training order. Token IDs must never be reordered after training.
- The artifact stores format, version, algorithm, vocabulary entries as [id, [bytes...]], and merges as [left_id, right_id].
- The tokenizer is reversible for ordinary text when BOS/EOS insertion is disabled.
- The Python NumiTokenizer reads this exact artifact and applies the same merge-rank/leftmost-tie behavior as the C++ tokenizer.

The exporter copies the exact tokenizer artifact used for training and records its SHA-256 in manifest.json. The model vocab_size must equal the tokenizer's actual vocabulary length. BOS and EOS IDs used by SFT and inference must come from that artifact, not hard-coded IDs.

## 4. SafeTensors checkpoint

The exporter writes one model.safetensors file in F32. The runtime reader can convert F32, F16, BF16 and F64 to its internal float32 representation.

Required names:

| C++ parameter | SafeTensors name |
|---|---|
| Token embedding | embedding.weight |
| Final RMSNorm | final_norm.weight |
| Attention norm | layers.{layer}.attention_norm.weight |
| Query projection | layers.{layer}.wq.weight |
| Key projection | layers.{layer}.wk.weight |
| Value projection | layers.{layer}.wv.weight |
| Attention output projection | layers.{layer}.wo.weight |
| FFN norm | layers.{layer}.ffn_norm.weight |
| SwiGLU gate | layers.{layer}.w_gate.weight |
| SwiGLU up | layers.{layer}.w_up.weight |
| SwiGLU down | layers.{layer}.w_down.weight |
| Separate LM head | lm_head.weight, only when embeddings are untied |

The C++ runtime stores matrices in [input_dim, output_dim] layout and evaluates x.matmul(weight). PyTorch nn.Linear.weight is [output_dim, input_dim]. The exporter must transpose every linear matrix, including q/k/v/o and gate/up/down. It must not transpose embedding.weight or norm vectors.

With tie_word_embeddings=true, omit lm_head.weight. The runtime derives the output projection by transposing embedding.weight. With tie_word_embeddings=false, export lm_head.weight in [hidden_size, vocab_size] layout after transposition.

## 5. Export manifest

manifest.json records:
- model_type, initialization and pretrained_weights policy
- filenames of config, weights and tokenizer
- SHA-256 of model.safetensors and numi_tokenizer.json
- tensor_count and matrix layout
- the path to this contract

A checkpoint is compatible only when config, weights and tokenizer come from the same training run and all dimensions and IDs agree. Do not combine a checkpoint with a tokenizer from another run.

## 6. Validation before release

Before promoting a model:
1. Verify manifest hashes.
2. Load config.json and model.safetensors with the C++ runtime.
3. Verify tokenizer length equals config.vocab_size and BOS/EOS IDs match training.
4. Compare PyTorch and C++ logits on identical short token sequences, recording numerical tolerance and dtype.
5. Run Chat and Coder prompts from a held-out evaluation set.
