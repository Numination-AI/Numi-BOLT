# Tokenizer de Numi-BOLT

Tokenizador de **Byte-Level BPE entrenable desde cero** en C++20. Aprende su
propio vocabulario a partir de un corpus proporcionado por el usuario, sin
depender de vocabularios, modelos base ni checkpoints de terceros.

Opera a nivel de byte (0..255), por lo que cualquier secuencia de bytes es
representable y `decode(encode(texto)) == texto` (reversibilidad) con la
configuración por defecto. Soporta UTF-8, español, emoji, símbolos, saltos de
línea, tabulaciones y todos los bytes.

Incluye:
- `tokenizer.hpp` / `tokenizer.cpp`: API pública (`train`, `load`, `save`,
  `encode`, `decode`, `encode_batch`, `decode_batch`, `token_to_id`,
  `id_to_token`, `vocab_size`, tokens especiales, `validate`).
- `example.cpp`: ilustración de entrenamiento + codificación + decodificación.
- `data/` y `tests/`: destinados a corpus y pruebas del tokenizer.

No es Unigram, WordPiece ni SentencePiece, y no afirma compatibilidad con
modelos entrenados hasta que el training owner confirme el contrato de
exportación (`docs/MODEL_COMPATIBILITY_CONTRACT.md`).
