// Ejemplo 2: carga de tokenizer y codificacion/decodificacion.
//
// Carga un artefacto numi_tokenizer.json previamente entrenado, codifica un
// texto, imprime los IDs y los tokens, y decodifica comprobando
// reversibilidad (add_bos/add_eos desactivados por defecto).
//
// Compile con:
//   g++ -std=c++20 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -I . -I tokenizer
//   tokenizer/tokenizer.cpp examples/tokenizer_codec.cpp -o tokenizer_codec

#include "tokenizer.hpp"

#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const std::string artifact_path =
        (argc > 1) ? argv[1] : std::string("numi_tokenizer.json");

    numi::Tokenizer tokenizer;
    tokenizer.load(artifact_path);

    std::vector<std::string> texts = {
        "hola mundo",
        "café niño mañana",
        "emoji 🚀🔥",
        "líneas\nsaltos\ttabs",
    };

    for (const std::string& text : texts) {
        const auto ids = tokenizer.encode(text);
        const std::string decoded = tokenizer.decode(ids);

        std::cout << "texto: " << text << '\n';
        std::cout << "  IDs:";
        for (const auto id : ids) std::cout << ' ' << id;
        std::cout << '\n';
        std::cout << "  tokens:";
        for (const auto id : ids) {
            auto t = tokenizer.id_to_token(id);
            std::cout << ' ' << (t ? *t : std::string("?"));
        }
        std::cout << '\n';
        std::cout << "  decodificado: " << decoded << '\n';
        std::cout << "  reversible: " << (decoded == text ? "sí" : "no") << '\n';
    }
    return 0;
}
