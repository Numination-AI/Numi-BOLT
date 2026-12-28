// Ejemplo 1: entrenamiento de un tokenizer Byte-Level BPE desde cero.
//
// Lee un corpus de texto (un documento por línea, o un archivo único),
// entrena el tokenizer, guarda el artefacto numi_tokenizer.json e imprime
// estadísticas. No utiliza vocabulos ni modelos de terceros.
//
// Compile con:
//   g++ -std=c++20 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -I . -I tokenizer
//   tokenizer/tokenizer.cpp examples/tokenizer_train.cpp -o tokenizer_train

#include "tokenizer.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const std::string corpus_path =
        (argc > 1) ? argv[1] : std::string("corpus.txt");
    const std::string output_path =
        (argc > 2) ? argv[2] : std::string("numi_tokenizer.json");

    std::vector<std::string> corpus;
    {
        std::ifstream in(corpus_path);
        if (!in) {
            // Corpus de demostración si no se provee archivo.
            corpus = {
                "hola mundo",
                "hola numi",
                "mundo bolt",
                "numi bolt es un motor",
                "hola mundo bolt",
            };
        } else {
            std::string line;
            while (std::getline(in, line)) {
                if (!line.empty()) corpus.push_back(line);
            }
        }
    }

    numi::TokenizerConfig config;
    config.vocab_size = 512;
    config.min_frequency = 2;
    config.bos_token = "<|bos|>";
    config.eos_token = "<|eos|>";
    config.unk_token = "<|unk|>";

    numi::Tokenizer tokenizer;
    tokenizer.train(corpus, config);
    tokenizer.validate();
    tokenizer.save(output_path);

    std::cout << "entrenamiento completado\n";
    std::cout << "documentos: " << corpus.size() << '\n';
    std::cout << "vocabulario: " << tokenizer.vocab_size() << '\n';
    std::cout << "artefacto: " << output_path << '\n';
    std::cout << "BOS id: " << tokenizer.bos_id()
              << " EOS id: " << tokenizer.eos_id()
              << " UNK id: " << tokenizer.unk_id() << '\n';

    // Comprobacion de reversibilidad sobre el propio corpus.
    std::size_t ok = 0;
    for (const std::string& doc : corpus) {
        if (tokenizer.decode(tokenizer.encode(doc)) == doc) ++ok;
    }
    std::cout << "reversibles: " << ok << "/" << corpus.size() << '\n';
    return 0;
}
