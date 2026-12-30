// Train the repository's native Byte-Level BPE tokenizer from a UTF-8 text file.
// Usage: numi_tokenizer_train CORPUS.txt OUTPUT.json [vocab_size] [min_frequency]
#include "tokenizer.hpp"

#include <charconv>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

std::size_t parse_size(const char* value, const char* name) {
    std::size_t parsed = 0;
    const std::string input(value);
    const auto result = std::from_chars(input.data(), input.data() + input.size(), parsed);
    if (result.ec != std::errc{} || result.ptr != input.data() + input.size() || parsed == 0)
        throw std::invalid_argument(std::string(name) + " must be a positive integer");
    return parsed;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3 || argc > 5) {
            std::cerr << "Usage: " << argv[0]
                      << " CORPUS.txt OUTPUT.json [vocab_size] [min_frequency]\n";
            return 2;
        }

        const std::string corpus_path = argv[1];
        const std::string output_path = argv[2];
        const std::size_t vocab_size = argc >= 4 ? parse_size(argv[3], "vocab_size") : 8192;
        const std::size_t min_frequency = argc >= 5 ? parse_size(argv[4], "min_frequency") : 2;

        std::ifstream input(corpus_path, std::ios::binary);
        if (!input) throw std::runtime_error("cannot open corpus: " + corpus_path);

        std::vector<std::string> corpus;
        std::string line;
        while (std::getline(input, line)) {
            if (!line.empty()) corpus.push_back(line);
        }
        if (corpus.empty()) throw std::runtime_error("corpus has no non-empty lines");

        numi::TokenizerConfig config;
        config.vocab_size = vocab_size;
        config.min_frequency = min_frequency;
        config.add_bos = false;
        config.add_eos = false;
        config.skip_special_tokens = false;

        numi::Tokenizer tokenizer;
        tokenizer.train(corpus, config);
        tokenizer.validate();
        tokenizer.save(output_path);

        std::size_t reversible = 0;
        for (const auto& document : corpus) {
            if (tokenizer.decode(tokenizer.encode(document)) == document) ++reversible;
        }
        std::cout << "Tokenizer training complete\n"
                  << "Documents: " << corpus.size() << '\n'
                  << "Vocabulary: " << tokenizer.vocab_size() << '\n'
                  << "BOS id: " << tokenizer.bos_id() << ", EOS id: " << tokenizer.eos_id() << '\n'
                  << "Round trips: " << reversible << '/' << corpus.size() << '\n'
                  << "Artifact: " << output_path << '\n';
        return reversible == corpus.size() ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "numi_tokenizer_train: " << error.what() << '\n';
        return 1;
    }
}
