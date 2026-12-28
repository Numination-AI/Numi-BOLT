// Minimal end-to-end usage of the Numi-BOLT inference API.
//
// Builds a tiny synthetic SafeTensors checkpoint from deterministic weights,
// loads it with Model::load, and generates token ids with KV-cache reuse.
// This exercises the real weight loader and generation path end to end. It is
// a smoke check with synthetic (untrained) weights, not a claim of
// compatibility with a trained model.
//
// Compile with:
//   g++ -std=c++20 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -I include -I tokenizer
//   src/tensor.cpp src/rope.cpp src/attention.cpp src/kv_cache.cpp src/config.cpp
//   src/transformer.cpp src/sampling.cpp src/reasoning.cpp src/weight_loader.cpp
//   src/inference.cpp examples/minimal_usage.cpp -o minimal_usage

#include "numi/inference.hpp"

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

// Appends one tensor to a SafeTensors file being assembled. `offset` is the
// current data-region offset and is advanced by the tensor's byte size.
void add_tensor(std::string& header, std::vector<std::uint8_t>& data,
                std::size_t& offset, const std::string& name,
                const std::vector<std::size_t>& shape,
                const std::vector<float>& values) {
    if (!header.empty() && header.back() != '{') header += ",";
    header += "\"" + name + "\":{\"dtype\":\"F32\",\"shape\":[";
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

std::vector<std::uint8_t> build_checkpoint_bytes(const std::vector<std::pair<std::string,
    std::vector<float>>>& tensors,
    const std::vector<std::vector<std::size_t>>& shapes) {
    // Header: {"__metadata__":{},"name":{...},"name2":{...}}
    std::string header = "{\"__metadata__\":{}";
    std::vector<std::uint8_t> data;
    std::size_t offset = 0;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        add_tensor(header, data, offset, tensors[i].first, shapes[i], tensors[i].second);
    }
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
    using numi::Model;
    using numi::ModelConfig;
    using numi::ModelWeightNames;
    using numi::GenerationConfig;
    using numi::TransformerWeights;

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

    // Deterministic synthetic weights.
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

    // Assemble SafeTensors bytes with the default name contract.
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
        std::filesystem::temp_directory_path() / "numi_minimal_usage.safetensors";
    {
        std::vector<std::uint8_t> bytes = build_checkpoint_bytes(tensors, shapes);
        std::ofstream out(checkpoint, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }

    // Load the checkpoint and generate with KV-cache reuse.
    Model model = Model::load(checkpoint, config);
    std::cout << "loaded model: vocab=" << model.config().vocab_size
              << " hidden=" << model.config().hidden_size
              << " layers=" << config.num_layers << '\n';

    GenerationConfig cfg;
    cfg.max_new_tokens = 5;
    cfg.eos_token_id = 3;
    cfg.greedy = true;
    const auto generated = model.generate({1, 2}, cfg);
    std::cout << "generated ids:";
    for (const auto id : generated) std::cout << ' ' << id;
    std::cout << '\n';

    // Sampled generation (non-greedy) with the same KV-cache path.
    GenerationConfig sampled;
    sampled.max_new_tokens = 5;
    sampled.greedy = false;
    sampled.sampling.seed = 7;
    const auto sampled_ids = model.generate({1, 2}, sampled);
    std::cout << "sampled ids:";
    for (const auto id : sampled_ids) std::cout << ' ' << id;
    std::cout << '\n';

    std::cout << "end-to-end usage example finished\n";
    return 0;
}
