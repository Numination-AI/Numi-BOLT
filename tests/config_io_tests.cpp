#include "numi/config_io.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

int main() {
    const auto path = std::filesystem::temp_directory_path() / "numi_bolt_test_config.json";
    {
        std::ofstream out(path);
        out << R"({
          "model_type":"numi_bolt",
          "initialization":"random",
          "pretrained_weights":false,
          "vocab_size":8192,
          "hidden_size":512,
          "intermediate_size":1408,
          "num_layers":8,
          "num_attention_heads":8,
          "num_key_value_heads":2,
          "max_sequence_length":1024,
          "rms_epsilon":0.00001,
          "rope_theta":10000.0,
          "rope_pairing":"interleaved",
          "tie_word_embeddings":true
        })";
    }
    try {
        const auto config = numi::load_model_config(path);
        std::filesystem::remove(path);
        if (config.vocab_size != 8192 || config.hidden_size != 512 || config.num_layers != 8 ||
            config.max_sequence_length != 1024 || !config.tie_word_embeddings)
            throw std::runtime_error("config loader returned incorrect dimensions");
        std::cout << "config IO tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::filesystem::remove(path);
        std::cerr << "config IO test failed: " << error.what() << '\n';
        return 1;
    }
}
