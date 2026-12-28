// Ejemplo mínimo de uso real del subsistema Reasoning de Numi-BOLT.
//
// Carga un checkpoint sintético SafeTensors, genera con `generate_with_effort()`
// en los niveles none / low / max, e imprime los ids generados y las métricas.
// Es una prueba de integración con pesos deterministas, no compatibilidad con un
// modelo real.
//
// Compile con:
//   g++ -std=c++20 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -I include -I tokenizer
//   src/tensor.cpp src/rope.cpp src/attention.cpp src/kv_cache.cpp src/config.cpp
//   src/transformer.cpp src/sampling.cpp src/reasoning.cpp src/weight_loader.cpp
//   src/inference.cpp examples/reasoning_example.cpp -o reasoning_example

#include "numi/inference.hpp"
#include "numi/reasoning.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

void append_u64_le(std::vector<std::uint8_t>& out, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
}
void append_u32_le(std::vector<std::uint8_t>& out, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
}
std::vector<std::uint8_t> f32_bytes(const std::vector<float>& values) {
    std::vector<std::uint8_t> out;
    for (const float value : values) {
        std::uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        append_u32_le(out, bits);
    }
    return out;
}

void add_tensor(std::string& header, std::vector<std::uint8_t>& data, std::size_t& offset,
                const std::string& name, const std::vector<std::size_t>& shape,
                const std::vector<float>& values) {
    header += ",\"" + name + "\":{\"dtype\":\"F32\",\"shape\":[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i) header += ",";
        header += std::to_string(shape[i]);
    }
    const std::size_t byte_size = values.size() * sizeof(float);
    const std::size_t end = offset + byte_size;
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(end) + "]}";
    const std::vector<std::uint8_t> bytes = f32_bytes(values);
    data.insert(data.end(), bytes.begin(), bytes.end());
    offset = end;
}

std::vector<std::uint8_t> build_checkpoint(const std::vector<std::pair<std::string,
    std::vector<float>>>& tensors,
    const std::vector<std::vector<std::size_t>>& shapes) {
    std::string header = "{\"__metadata__\":{}";
    std::vector<std::uint8_t> data;
    std::size_t offset = 0;
    for (std::size_t i = 0; i < tensors.size(); ++i)
        add_tensor(header, data, offset, tensors[i].first, shapes[i], tensors[i].second);
    header += "}";
    std::vector<std::uint8_t> bytes;
    append_u64_le(bytes, static_cast<std::uint64_t>(header.size()));
    bytes.insert(bytes.end(), header.begin(), header.end());
    bytes.insert(bytes.end(), data.begin(), data.end());
    return bytes;
}

} // namespace

int main() {
    using numi::DecoderWeights;
    using numi::GenerationConfig;
    using numi::Model;
    using numi::ModelConfig;
    using numi::ModelWeightNames;
    using numi::ReasoningConfig;
    using numi::ReasoningEffort;
    using numi::ReasoningOptions;
    using numi::TransformerWeights;
    using numi::generate_with_effort;

    ModelConfig config;
    config.vocab_size = 11;
    config.hidden_size = 8;
    config.intermediate_size = 16;
    config.num_layers = 2;
    config.num_attention_heads = 2;
    config.num_key_value_heads = 1;
    config.max_sequence_length = 16;
    config.tie_word_embeddings = true;
    config.validate();

    const std::size_t hidden = config.hidden_size;
    const std::size_t intermediate = config.intermediate_size;
    const std::size_t kv_width = config.num_key_value_heads * config.head_dim();

    const auto embedding = numi::Tensor::random_normal({config.vocab_size, hidden}, 0.1F, 100);
    const auto final_norm = numi::Tensor({hidden}, std::vector<float>(hidden, 1.0F));
    std::vector<DecoderWeights> layers;
    for (std::size_t layer = 0; layer < config.num_layers; ++layer) {
        const std::uint64_t seed = 200 + 10 * layer;
        layers.push_back(DecoderWeights{
            numi::Tensor({hidden}, std::vector<float>(hidden, 1.0F)),
            numi::Tensor::random_normal({hidden, hidden}, 0.1F, seed),
            numi::Tensor::random_normal({hidden, kv_width}, 0.1F, seed + 1),
            numi::Tensor::random_normal({hidden, kv_width}, 0.1F, seed + 2),
            numi::Tensor::random_normal({hidden, hidden}, 0.1F, seed + 3),
            numi::Tensor({hidden}, std::vector<float>(hidden, 1.0F)),
            numi::Tensor::random_normal({hidden, intermediate}, 0.1F, seed + 4),
            numi::Tensor::random_normal({hidden, intermediate}, 0.1F, seed + 5),
            numi::Tensor::random_normal({intermediate, hidden}, 0.1F, seed + 6),
        });
    }

    ModelWeightNames names;
    std::vector<std::pair<std::string, std::vector<float>>> tensors;
    std::vector<std::vector<std::size_t>> shapes;
    auto add = [&](const std::string& name, const numi::Tensor& t) {
        tensors.emplace_back(name, t.values());
        shapes.push_back(t.shape());
    };
    add(names.embedding, embedding);
    add(names.final_norm, final_norm);
    for (std::size_t layer = 0; layer < config.num_layers; ++layer) {
        const auto& w = layers[layer];
        const std::string base = "layers." + std::to_string(layer) + ".";
        add(base + "attention_norm.weight", w.attention_norm_weight);
        add(base + "wq.weight", w.wq);
        add(base + "wk.weight", w.wk);
        add(base + "wv.weight", w.wv);
        add(base + "wo.weight", w.wo);
        add(base + "ffn_norm.weight", w.ffn_norm_weight);
        add(base + "w_gate.weight", w.w_gate);
        add(base + "w_up.weight", w.w_up);
        add(base + "w_down.weight", w.w_down);
    }

    const std::filesystem::path checkpoint =
        std::filesystem::temp_directory_path() / "numi_reasoning_example.safetensors";
    {
        std::vector<std::uint8_t> bytes = build_checkpoint(tensors, shapes);
        std::ofstream out(checkpoint, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }

    Model model = Model::load(checkpoint, config);

    ReasoningOptions options;
    options.answer_length = 4;
    options.seed = 7;

    const auto run_level = [&](ReasoningEffort effort, const char* label) {
        ReasoningConfig cfg = numi::reasoning_config_for(effort);
        const auto result = generate_with_effort(model.transformer(), {1, 2}, cfg, options);
        std::cout << label << " -> ids:";
        for (const auto id : result.token_ids) std::cout << ' ' << id;
        std::cout << " | passes=" << result.report.passes_used << "/" << result.report.passes_planned
                  << " internal_tokens=" << result.report.internal_tokens_generated
                  << " completed=" << result.report.completed << '\n';
    };

    run_level(ReasoningEffort::none, "none");
    run_level(ReasoningEffort::low, "low");
    run_level(ReasoningEffort::max, "max");

    std::cout << "reasoning example finished (synthetic weights, not a real model)\n";
    return 0;
}
