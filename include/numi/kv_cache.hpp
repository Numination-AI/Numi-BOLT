#pragma once

#include "numi/tensor.hpp"

#include <cstddef>
#include <vector>

namespace numi {

// Per-layer cache of key/value rows for incremental decoding. Rows are
// appended one position at a time; keys(layer)/values(layer) assemble the
// stored rows into a single [length, width] tensor for attention().
// Throws std::invalid_argument on a zero layer/capacity count, an
// out-of-range layer, inconsistent row widths, or appending past capacity.
class KvCache {
public:
    KvCache(std::size_t num_layers, std::size_t max_sequence_length);

    void append(std::size_t layer, const Tensor& key_row, const Tensor& value_row);
    [[nodiscard]] Tensor keys(std::size_t layer) const;
    [[nodiscard]] Tensor values(std::size_t layer) const;
    [[nodiscard]] std::size_t length(std::size_t layer) const;
    [[nodiscard]] std::size_t max_sequence_length() const noexcept { return max_sequence_length_; }
    [[nodiscard]] std::size_t num_layers() const noexcept { return num_layers_; }
    void reset();

private:
    struct Layer {
        std::vector<Tensor> keys;
        std::vector<Tensor> values;
    };
    void check_layer(std::size_t layer) const;
    [[nodiscard]] Tensor assemble(const std::vector<Tensor>& rows) const;

    std::size_t num_layers_;
    std::size_t max_sequence_length_;
    std::vector<Layer> layers_;
};

} // namespace numi
