#include "numi/tensor.hpp"

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace numi {

std::size_t Tensor::element_count(std::span<const std::size_t> shape) {
    if (shape.empty()) throw std::invalid_argument("tensor shape cannot be empty");
    std::size_t count = 1;
    for (const auto dimension : shape) {
        if (dimension == 0) throw std::invalid_argument("tensor dimensions must be non-zero");
        if (count > std::numeric_limits<std::size_t>::max() / dimension)
            throw std::overflow_error("tensor element count overflow");
        count *= dimension;
    }
    return count;
}

Tensor::Tensor(std::vector<std::size_t> shape, std::vector<float> values)
    : shape_(std::move(shape)), values_(std::move(values)) {
    if (element_count(shape_) != values_.size())
        throw std::invalid_argument("tensor data size does not match shape");
}

Tensor Tensor::zeros(std::vector<std::size_t> shape) {
    const auto count = element_count(shape);
    return Tensor(std::move(shape), std::vector<float>(count, 0.0F));
}

Tensor Tensor::random_normal(std::vector<std::size_t> shape, float standard_deviation, std::uint64_t seed) {
    if (!(standard_deviation > 0.0F) || !std::isfinite(standard_deviation))
        throw std::invalid_argument("standard deviation must be finite and positive");
    const auto count = element_count(shape);
    std::mt19937_64 generator(seed);
    std::normal_distribution<float> distribution(0.0F, standard_deviation);
    std::vector<float> values(count);
    for (auto& value : values) value = distribution(generator);
    return Tensor(std::move(shape), std::move(values));
}

const std::vector<std::size_t>& Tensor::shape() const noexcept { return shape_; }
const std::vector<float>& Tensor::values() const noexcept { return values_; }
std::size_t Tensor::size() const noexcept { return values_.size(); }
std::size_t Tensor::rank() const noexcept { return shape_.size(); }

float Tensor::at(std::size_t row, std::size_t column) const {
    if (rank() != 2 || row >= shape_[0] || column >= shape_[1])
        throw std::out_of_range("tensor matrix index out of range");
    return values_[row * shape_[1] + column];
}

float& Tensor::at(std::size_t row, std::size_t column) {
    if (rank() != 2 || row >= shape_[0] || column >= shape_[1])
        throw std::out_of_range("tensor matrix index out of range");
    return values_[row * shape_[1] + column];
}

Tensor Tensor::matmul(const Tensor& other) const {
    if (rank() != 2 || other.rank() != 2 || shape_[1] != other.shape_[0])
        throw std::invalid_argument("matmul requires compatible rank-2 tensors");
    Tensor output = Tensor::zeros({shape_[0], other.shape_[1]});
    for (std::size_t row = 0; row < shape_[0]; ++row)
        for (std::size_t inner = 0; inner < shape_[1]; ++inner) {
            const float left = at(row, inner);
            for (std::size_t column = 0; column < other.shape_[1]; ++column)
                output.at(row, column) += left * other.at(inner, column);
        }
    return output;
}

Tensor Tensor::add(const Tensor& other) const {
    if (shape_ != other.shape_) throw std::invalid_argument("addition requires identical tensor shapes");
    std::vector<float> result(values_.size());
    for (std::size_t i = 0; i < values_.size(); ++i) result[i] = values_[i] + other.values_[i];
    return Tensor(shape_, std::move(result));
}

Tensor Tensor::rms_norm(float epsilon) const {
    if (!(epsilon > 0.0F) || !std::isfinite(epsilon))
        throw std::invalid_argument("RMSNorm epsilon must be finite and positive");
    const std::size_t width = shape_.back();
    const std::size_t rows = values_.size() / width;
    std::vector<float> result(values_.size());
    for (std::size_t row = 0; row < rows; ++row) {
        double square_sum = 0.0;
        const std::size_t offset = row * width;
        for (std::size_t col = 0; col < width; ++col) {
            const double value = values_[offset + col];
            square_sum += value * value;
        }
        const float inverse_rms = 1.0F / std::sqrt(static_cast<float>(square_sum / width) + epsilon);
        for (std::size_t col = 0; col < width; ++col)
            result[offset + col] = values_[offset + col] * inverse_rms;
    }
    return Tensor(shape_, std::move(result));
}

} // namespace numi
