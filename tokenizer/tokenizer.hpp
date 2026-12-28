#pragma once

// numi::Tokenizer — Byte-Level BPE entrenable desde cero.
//
// Es un componente independiente de numi_core y del Transformer. No depende
// de pesos, vocabulos ni checkpoints de terceros. Todo el vocabulario se
// aprende a partir de un corpus proporcionado por el usuario.
//
// El algoritmo es Byte-Level BPE: el texto se representa como bytes (0..255),
// se aprenden fusiones de pares de tokens adyacentes y el vocabulario resultante
// es capaz de representar cualquier secuencia de bytes sin usar un UNK generico.
// Por lo tanto decode(encode(texto)) == texto para entrada UTF-8 valida
// (reversibilidad byte a byte).
//
// Estados:
//   - sin entrenar: vocab_size() == 0, encode/decode lancen std::logic_error.
//   - entrenado: vocabulario estable y determinista para las mismas entradas.
//
// Ninguna parte de esto asume que el modelo neuronal fue entrenado con este
// tokenizer; la compatibilidad real la confirma el training owner.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace numi {

enum class TokenizerAlgorithm {
    byte_level_bpe, // unico algoritmo implementado
};

// Configuracion de entrenamiento y comportamiento del tokenizer.
// Todos los campos tienen un propósito real; no hay campos decorativos.
struct TokenizerConfig {
    TokenizerAlgorithm algorithm = TokenizerAlgorithm::byte_level_bpe;
    std::size_t vocab_size = 8192;        // tamano objetivo del vocabulario
    std::size_t min_frequency = 2;        // frecuencia minima para aprender una fusion
    bool add_bos = false;                 // anteponer BOS al codificar
    bool add_eos = false;                 // anteponer EOS al codificar
    bool skip_special_tokens = false;     // omitir tokens especiales al decodificar
    // Tokens especiales configurables (IDs reservados al principio del vocabulario).
    std::string bos_token = "<|bos|>";
    std::string eos_token = "<|eos|>";
    std::string pad_token = "<|pad|>";
    std::string unk_token = "<|unk|>";
    std::string mask_token = "<|mask|>";
    std::string sep_token = "<|sep|>";
    std::string cls_token = "<|cls|>";
};

// Resultado de decodificacion por lote.
struct DecodedBatch {
    std::vector<std::string> texts;
};

// Tokenizer de Byte-Level BPE.
class Tokenizer {
public:
    // Crea un tokenizer sin entrenar. No util para inferencia hasta train()
    // o load().
    Tokenizer();

    explicit Tokenizer(TokenizerConfig config);

    // Entrena el tokenizer a partir de un corpus de textos (UTF-8).
    // Determinista para las mismas entradas y configuracion.
    // Lanza std::invalid_argument si el corpus esta vacio o la configuracion
    // es invalida.
    void train(const std::vector<std::string>& corpus, const TokenizerConfig& config);

    // Guarda el artefacto serializado (numi_tokenizer.json).
    // Lanza std::runtime_error si no esta entrenado o no se puede escribir.
    void save(const std::filesystem::path& path) const;

    // Carga un artefacto previamente guardado.
    // Lanza std::runtime_error si el archivo esta corrupto, es incompatible
    // o falta informacion requerida.
    void load(const std::filesystem::path& path);

    // Devuelve true despues de train() o load() exitosos.
    [[nodiscard]] bool is_trained() const noexcept { return trained_; }

    [[nodiscard]] std::size_t vocab_size() const noexcept { return id_to_token_.size(); }
    [[nodiscard]] const TokenizerConfig& config() const noexcept { return config_; }

    // Convierte un token textual a su ID. Devuelve unk_id() si no esta en el
    // vocabulario (solo puede pasar para tokens de varios bytes no aprendidos
    // como fusion; los bytes sueltos siempre estan presentes).
    [[nodiscard]] std::size_t token_to_id(const std::string& token) const;

    // Convierte un ID a su token textual. std::nullopt si el ID esta fuera
    // de rango.
    [[nodiscard]] std::optional<std::string> id_to_token(std::size_t id) const;

    [[nodiscard]] std::size_t bos_id() const noexcept;
    [[nodiscard]] std::size_t eos_id() const noexcept;
    [[nodiscard]] std::size_t pad_id() const noexcept;
    [[nodiscard]] std::size_t unk_id() const noexcept;
    [[nodiscard]] std::size_t mask_id() const noexcept;
    [[nodiscard]] std::size_t sep_id() const noexcept;
    [[nodiscard]] std::size_t cls_id() const noexcept;

    [[nodiscard]] bool is_special_token(const std::string& token) const;
    [[nodiscard]] bool is_special_id(std::size_t id) const noexcept;

    // Codifica un texto en IDs. Siempre produce IDs validos (ningun byte se
    // pierde). Lanza std::logic_error si no esta entrenado.
    [[nodiscard]] std::vector<std::size_t> encode(const std::string& text) const;

    // Decodifica IDs en texto. Lanza std::logic_error si no esta entrenado
    // o std::out_of_range si algun ID esta fuera de rango.
    [[nodiscard]] std::string decode(const std::vector<std::size_t>& ids) const;

    // Codificacion y decodificacion por lote. Los resultados conservan el
    // orden de entrada. Una entrada invalida en el lote hace fallar todo el
    // lote (sin resultados parciales silenciosos).
    [[nodiscard]] std::vector<std::vector<std::size_t>> encode_batch(
        const std::vector<std::string>& texts) const;
    [[nodiscard]] std::vector<std::string> decode_batch(
        const std::vector<std::vector<std::size_t>>& batches) const;

    // Valida la consistencia interna del vocabulario (IDs estables, sin
    // duplicados, tokens especiales presentes). Lanza std::runtime_error
    // si algo esta inconsistente.
    void validate() const;

private:
    TokenizerConfig config_;
    bool trained_ = false;

    // id -> bytes del token; index 0.. son los IDs reales.
    std::vector<std::string> id_to_token_;
    // token (bytes) -> id.
    std::unordered_map<std::string, std::size_t> token_to_id_;
    // Fisiones aprendidas en orden: merges_[r] = (a,b) produce result_id_[r].
    std::vector<std::pair<std::size_t, std::size_t>> merges_;
    std::vector<std::size_t> result_id_;
    // Par (a,b) -> rank r (orden de aprendizaje; menor = aplicado primero).
    std::map<std::pair<std::size_t, std::size_t>, std::size_t> pair_rank_;

    std::size_t bos_id_ = 0, eos_id_ = 0, pad_id_ = 0, unk_id_ = 0;
    std::size_t mask_id_ = 0, sep_id_ = 0, cls_id_ = 0;
    // ID del token que representa al byte 0 (despues de los tokens especiales).
    std::size_t byte_base_ = 0;

    void build_special_tokens();
    void add_token(const std::string& bytes);
    std::size_t token_id(const std::string& token) const;

    // BPE
    std::vector<std::size_t> bytes_to_ids(const std::string& text) const;
    std::string apply_merges(const std::vector<std::size_t>& ids) const;
    std::vector<std::size_t> bpe_encode_ids(const std::vector<std::size_t>& initial) const;

    // Serializacion (formato propio numi_tokenizer_v1, JSON minimalista).
    void write_artifact(std::filesystem::path path) const;
    void read_artifact(const std::filesystem::path& path);
};

} // namespace numi
