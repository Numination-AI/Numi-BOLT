#include "numi/kv_cache.hpp"

#include <stdexcept>
#include <utility>
#include <vector>

namespace numi {

KvCache::KvCache(std::size_t num_layers, std::size_t max_sequence_length)
    : num_layers_(num_layers), max_sequence_length_(max_sequence_length) {
    if (num_layers == 0) throw std::invalid_argument("KV cache requires at least one layer");
    if (max_sequence_length == 0) throw std::invalid_argument("KV cache capacity must be non-zero");
    if (num_layers > layers_.max_size()) throw std::invalid_argument("KV cache layer count overflow");
    layers_.resize(num_layers);
}

void KvCache::check_layer(std::size_t layer) const {
    if (layer >= num_layers_) throw std::invalid_argument("KV cache layer out of range");
}

void KvCache::append(std::size_t layer, const Tensor& key_row, const Tensor& value_row) {
    check_layer(layer);
    if (key_row.rank() != 2 || key_row.shape()[0] != 1 || value_row.shape() != key_row.shape())
        throw std::invalid_argument("KV cache rows must be matching [1, width] tensors");
    Layer& target = layers_[layer];
    if (target.keys.size() >= max_sequence_length_)
        throw std::invalid_argument("KV cache capacity exceeded");
    if (!target.keys.empty() && target.keys.back().shape() != key_row.shape())
        throw std::invalid_argument("KV cache row width changed for a layer");
    target.keys.push_back(key_row);
    target.values.push_back(value_row);
}

Tensor KvCache::assemble(const std::vector<Tensor>& rows) const {
    const std::size_t width = rows.front().shape()[1];
    std::vector<float> values;
    values.reserve(rows.size() * width);
    for (const Tensor& row : rows) values.insert(values.end(), row.values().begin(), row.values().end());
    return Tensor({rows.size(), width}, std::move(values));
}

Tensor KvCache::keys(std::size_t layer) const {
    check_layer(layer);
    if (layers_[layer].keys.empty()) throw std::invalid_argument("KV cache layer is empty");
    return assemble(layers_[layer].keys);
}

Tensor KvCache::values(std::size_t layer) const {
    check_layer(layer);
    if (layers_[layer].values.empty()) throw std::invalid_argument("KV cache layer is empty");
    return assemble(layers_[layer].values);
}

std::size_t KvCache::length(std::size_t layer) const {
    check_layer(layer);
    return layers_[layer].keys.size();
}

void KvCache::reset() {
    for (Layer& layer : layers_) {
        layer.keys.clear();
        layer.values.clear();
    }
}

} // namespace numi
