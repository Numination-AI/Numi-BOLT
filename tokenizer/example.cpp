// Demo del tokenizer de Numi-BOLT (Byte-Level BPE).
// Entrena sobre un corpus mínimo, codifica y decodifica, comprobando
// reversibilidad. No está integrado en CMake; es solo una ilustración.
//
// Compile con:
//   g++ -std=c++20 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -I . -I tokenizer
//   tokenizer/tokenizer.cpp tokenizer/example.cpp -o example

#include "tokenizer.hpp"

#include <iostream>
#include <string>
#include <vector>

int main() {
    numi::TokenizerConfig config;
    config.vocab_size = 300;
    config.min_frequency = 2;

    numi::Tokenizer tokenizer;
    tokenizer.train({"Hola mundo", "Hola Numi", "mundo BOLT"}, config);

    const std::string input = "Hola mundo BOLT";
    const auto ids = tokenizer.encode(input);
    const std::string texto = tokenizer.decode(ids);

    std::cout << "IDs:";
    for (const auto id : ids) std::cout << ' ' << id;
    std::cout << "\nTexto: " << texto << '\n';
    std::cout << "Reversible: " << (texto == input ? "sí" : "no") << '\n';
    std::cout << "Vocabulario: " << tokenizer.vocab_size() << '\n';
    return 0;
}
