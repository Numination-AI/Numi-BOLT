#include "tokenizer/tokenizer.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) { std::cerr << "FAILED: " << message << '\n'; std::exit(EXIT_FAILURE); }
}
template <typename Exception, typename Fn>
void require_throws(Fn&& fn, const char* message) {
    bool thrown = false;
    try { fn(); } catch (const Exception&) { thrown = true; }
    require(thrown, message);
}

// Entrena un tokenizer rapido sobre un corpus pequeño y devuelve el resultado.
numi::Tokenizer quick_train(const std::vector<std::string>& corpus,
                            const numi::TokenizerConfig& config) {
    numi::Tokenizer tok;
    tok.train(corpus, config);
    return tok;
}

numi::Tokenizer quick_train(const std::vector<std::string>& corpus,
                            std::size_t vocab_size = 300) {
    numi::TokenizerConfig config;
    config.vocab_size = vocab_size;
    config.min_frequency = 2;
    return quick_train(corpus, config);
}

void test_untrained_state() {
    numi::Tokenizer tok;
    require(!tok.is_trained(), "tokenizer nuevo no esta entrenado");
    require(tok.vocab_size() == 0, "vocab size cero sin entrenar");
    require_throws<std::logic_error>([&] { (void)tok.encode("hola"); },
                                     "encode sin entrenar lanza");
    require_throws<std::logic_error>([&] { (void)tok.decode({0}); },
                                     "decode sin entrenar lanza");
    require_throws<std::logic_error>([&] { (void)tok.validate(); },
                                     "validate sin entrenar lanza");
}

void test_training_and_vocab() {
    const std::vector<std::string> corpus = {"hola mundo", "hola adios",
                                             "mundo cruel", "cruel mundo"};
    auto tok = quick_train(corpus);
    require(tok.is_trained(), "tokenizer entrenado tras train()");
    require(tok.vocab_size() > 256, "vocab incluye bytes base y fusiones");
    require(tok.vocab_size() <= 300, "vocab respeta el tamano objetivo");

    // Los bytes base estan siempre presentes y no se mapean a unk.
    for (std::size_t b = 0; b < 256; ++b) {
        std::string byte(1, static_cast<char>(b));
        auto ids = tok.encode(byte);
        require(!ids.empty() && ids[0] != tok.unk_id() && tok.decode(ids) == byte,
                "cada byte tiene su propio id y es reversible");
    }
}

void test_ids_stable_and_deterministic() {
    const std::vector<std::string> corpus = {"hola mundo", "adios mundo",
                                             "hola adios cruel"};
    numi::TokenizerConfig config;
    config.vocab_size = 120;
    config.min_frequency = 2;
    numi::Tokenizer a, b;
    a.train(corpus, config);
    b.train(corpus, config);
    require(a.vocab_size() == b.vocab_size(), "entrenamiento determinista: tamano");
    require(a.encode("hola mundo") == b.encode("hola mundo"),
            "entrenamiento determinista: encode igual");
    // Un mismo token produce los mismos ids en entrenamientos deterministas.
    for (const std::string t : {"hola", "mundo", "adios", "cruel"})
        require(a.encode(t) == b.encode(t), "encode estable para token");
}

void test_reversibility_ascii() {
    auto tok = quick_train({"hola mundo", "adios cruel"});
    const std::vector<std::string> texts = {
        "", " ", "  ", "hola", "hola mundo", "adios, cruel mundo!",
        "líneas\ncon\nsaltos", "tabs\taquí", "puntuación: ¿qué? sí.",
        "123 456 7.89", "EspACIOS   múltiples",
    };
    for (const std::string& t : texts) {
        auto ids = tok.encode(t);
        auto back = tok.decode(ids);
        require(back == t, ("reversibilidad ASCII: " + t).c_str());
    }
}

void test_reversibility_unicode() {
    auto tok = quick_train({"café niño mañana", "日本語 テスト",
                            "emoji 🚀🔥😀", "ñ Ñ á é í ó ú ü"});
    const std::vector<std::string> texts = {
        "café", "niño", "mañana", "日本語", "テスト",
        "🚀", "🔥😀", "ñÑáéíóú", "café niño 🚀 fin",
        "αβγδε", "谢谢", "👨‍👩‍👧‍👦",  // emoji con ZWJ (varios code points)
    };
    for (const std::string& t : texts) {
        auto ids = tok.encode(t);
        auto back = tok.decode(ids);
        require(back == t, ("reversibilidad Unicode: " + t).c_str());
    }
}

void test_encode_never_loses_bytes() {
    // Incluso bytes invalidos como UTF-8 se preservan a nivel de byte.
    std::string raw;
    for (int b = 0; b < 256; ++b) raw.push_back(static_cast<char>(b));
    auto tok = quick_train({raw});
    auto ids = tok.encode(raw);
    auto back = tok.decode(ids);
    require(back == raw, "todos los bytes 0..255 son reversibles");
}

void test_special_tokens() {
    numi::TokenizerConfig config;
    config.vocab_size = 200;
    config.min_frequency = 2;
    config.bos_token = "<|bos|>";
    config.eos_token = "<|eos|>";
    config.pad_token = "<|pad|>";
    config.unk_token = "<|unk|>";
    numi::Tokenizer tok;
    tok.train({"hola mundo", "adios"}, config);

    require(tok.is_special_token("<|bos|>"), "bos es token especial");
    require(tok.is_special_id(tok.bos_id()), "bos id es especial");
    require(tok.token_to_id("<|bos|>") == tok.bos_id(), "token_to_id de bos");
    require(tok.id_to_token(tok.bos_id()).has_value() &&
                *tok.id_to_token(tok.bos_id()) == "<|bos|>",
            "id_to_token de bos");
    require(!tok.is_special_token("hola"), "hola no es token especial");
    require(tok.vocab_size() > tok.bos_id() + 1, "hay ids no especiales");
    require(!tok.is_special_id(tok.vocab_size() - 1),
            "el ultimo id no es token especial");
}

void test_add_bos_eos() {
    numi::TokenizerConfig config;
    config.vocab_size = 200;
    config.min_frequency = 2;
    config.add_bos = true;
    config.add_eos = true;
    auto tok = quick_train({"hola mundo"}, config);
    auto ids = tok.encode("hola mundo");
    require(!ids.empty() && ids.front() == tok.bos_id(), "antepone BOS");
    require(!ids.empty() && ids.back() == tok.eos_id(), "antepone EOS");
    // Decodificar con skip_special_tokens elimina los especiales.
    numi::TokenizerConfig cfg2 = config;
    cfg2.skip_special_tokens = true;
    numi::Tokenizer tok2;
    tok2.train({"hola mundo"}, cfg2);
    auto ids2 = tok2.encode("hola mundo");
    auto back = tok2.decode(ids2);
    require(back == "hola mundo", "decode sin especiales recupera texto");
}

void test_unk_for_unlearned_multibyte() {
    auto tok = quick_train({"hola"}, 60); // vocab pequeno: pocas fusiones
    // "hola" puede o no estar como fusion; un string multibyte no aprendido
    // devuelve unk_id, nunca se pierde.
    std::size_t u = tok.token_to_id("xyzwqwertyuiop");
    require(u == tok.unk_id() || u < tok.vocab_size(),
            "token_to_id devuelve unk o id valido, nunca falla");
}

void test_empty_string() {
    auto tok = quick_train({"hola"});
    auto ids = tok.encode("");
    require(ids.empty(), "texto vacio produce ids vacios");
    require(tok.decode({}) == "", "decode vacio produce texto vacio");
}

void test_batch() {
    auto tok = quick_train({"hola mundo", "adios cruel", "test"});
    std::vector<std::string> texts = {"hola mundo", "", "adios cruel"};
    auto batches = tok.encode_batch(texts);
    require(batches.size() == 3, "batch respeta cantidad de entradas");
    for (std::size_t i = 0; i < texts.size(); ++i)
        require(tok.decode(batches[i]) == texts[i],
                "batch decode round-trip");
    auto decoded = tok.decode_batch(batches);
    require(decoded.size() == 3, "decode_batch respeta cantidad");
    for (std::size_t i = 0; i < texts.size(); ++i)
        require(decoded[i] == texts[i], "decode_batch round-trip");
}

void test_save_load_roundtrip() {
    const std::vector<std::string> corpus = {"hola mundo", "adios cruel",
                                             "mundo feliz"};
    auto orig = quick_train(corpus, 150);
    const std::string path =
        std::string(std::filesystem::temp_directory_path()) +
        "/numi_tok_roundtrip.json";
    orig.save(path);

    numi::Tokenizer loaded;
    loaded.load(path);
    require(loaded.is_trained(), "tokenizer cargado esta entrenado");
    require(loaded.vocab_size() == orig.vocab_size(),
            "vocab size preservado tras carga");
    require(loaded.encode("hola mundo") == orig.encode("hola mundo"),
            "encode igual tras carga");
    require(loaded.decode(orig.encode("adios cruel")) == "adios cruel",
            "decode igual tras carga");
    require(loaded.bos_id() == orig.bos_id(), "ids especiales preservados");
    loaded.validate();
    std::filesystem::remove(path);
}

void test_corrupt_artifact_rejected() {
    const std::string path =
        std::string(std::filesystem::temp_directory_path()) +
        "/numi_tok_corrupt.json";
    {
        std::ofstream out(path, std::ios::binary);
        out << "esto no es json valido {{{";
    }
    numi::Tokenizer tok;
    require_throws<std::runtime_error>(
        [&] { tok.load(path); }, "archivo corrupto lanza");
    std::filesystem::remove(path);
}

void test_config_validation() {
    numi::Tokenizer tok;
    require_throws<std::invalid_argument>(
        [&] { tok.train({}, numi::TokenizerConfig{}); },
        "corpus vacio rechazado");
    numi::TokenizerConfig bad;
    bad.vocab_size = 0;
    require_throws<std::invalid_argument>(
        [&] { tok.train({"hola"}, bad); },
        "vocab_size cero rechazado");
}

} // namespace

int main() {
    try {
        test_untrained_state();
        test_training_and_vocab();
        test_ids_stable_and_deterministic();
        test_reversibility_ascii();
        test_reversibility_unicode();
        test_encode_never_loses_bytes();
        test_special_tokens();
        test_add_bos_eos();
        test_unk_for_unlearned_multibyte();
        test_empty_string();
        test_batch();
        test_save_load_roundtrip();
        test_corrupt_artifact_rejected();
        test_config_validation();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "Tokenizer tests passed\n";
    return EXIT_SUCCESS;
}
