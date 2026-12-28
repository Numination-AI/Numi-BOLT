#include "numi/tensor.hpp"

#include <algorithm>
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
    for (const float value : values_)
        if (!std::isfinite(value))
            throw std::invalid_argument("tensor values must be finite");
}

Tensor Tensor::zeros(std::vector<std::size_t> shape) {
    const auto count = element_count(shape);
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(float))
        throw std::overflow_error("tensor allocation size overflow");
    return Tensor(std::move(shape), std::vector<float>(count, 0.0F));
}

Tensor Tensor::random_normal(std::vector<std::size_t> shape, float standard_deviation, std::uint64_t seed) {
    if (!(standard_deviation > 0.0F) || !std::isfinite(standard_deviation))
        throw std::invalid_argument("standard deviation must be finite and positive");
    const auto count = element_count(shape);
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(float))
        throw std::overflow_error("tensor allocation size overflow");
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

Tensor Tensor::transpose() const {
    if (rank() != 2) throw std::invalid_argument("transpose requires a rank-2 tensor");
    std::vector<float> result(values_.size());
    for (std::size_t row = 0; row < shape_[0]; ++row)
        for (std::size_t column = 0; column < shape_[1]; ++column)
            result[column * shape_[0] + row] = values_[row * shape_[1] + column];
    return Tensor({shape_[1], shape_[0]}, std::move(result));
}

Tensor Tensor::matmul(const Tensor& other) const {
    if (rank() != 2 || other.rank() != 2 || shape_[1] != other.shape_[0])
        throw std::invalid_argument("matmul requires compatible rank-2 tensors");
    Tensor output = Tensor::zeros({shape_[0], other.shape_[1]});
    const std::size_t rows = shape_[0];
    const std::size_t inner_dim = shape_[1];
    const std::size_t columns = other.shape_[1];
    const float* left_data = values_.data();
    const float* right_data = other.values_.data();
    float* output_data = output.values_.data();
    for (std::size_t row = 0; row < rows; ++row) {
        float* output_row = output_data + row * columns;
        const float* left_row = left_data + row * inner_dim;
        for (std::size_t inner = 0; inner < inner_dim; ++inner) {
            const float left = left_row[inner];
            const float* right_row = right_data + inner * columns;
            for (std::size_t column = 0; column < columns; ++column)
                output_row[column] += left * right_row[column];
        }
    }
    return output;
}

Tensor Tensor::add(const Tensor& other) const {
    if (shape_ != other.shape_) throw std::invalid_argument("addition requires identical tensor shapes");
    std::vector<float> result(values_.size());
    for (std::size_t i = 0; i < values_.size(); ++i) result[i] = values_[i] + other.values_[i];
    return Tensor(shape_, std::move(result));
}

Tensor Tensor::multiply(const Tensor& other) const {
    if (shape_ != other.shape_) throw std::invalid_argument("multiplication requires identical tensor shapes");
    std::vector<float> result(values_.size());
    for (std::size_t i = 0; i < values_.size(); ++i) result[i] = values_[i] * other.values_[i];
    return Tensor(shape_, std::move(result));
}

Tensor Tensor::silu() const {
    std::vector<float> result(values_.size());
    for (std::size_t i = 0; i < values_.size(); ++i) {
        const double x = values_[i];
        result[i] = static_cast<float>(x / (1.0 + std::exp(-x)));
    }
    return Tensor(shape_, std::move(result));
}

Tensor Tensor::subtract(const Tensor& other) const {
    if (shape_ != other.shape_) throw std::invalid_argument("subtraction requires identical tensor shapes");
    std::vector<float> result(values_.size());
    for (std::size_t i = 0; i < values_.size(); ++i) result[i] = values_[i] - other.values_[i];
    return Tensor(shape_, std::move(result));
}

Tensor Tensor::scale(float factor) const {
    if (!std::isfinite(factor)) throw std::invalid_argument("scale factor must be finite");
    std::vector<float> result(values_.size());
    for (std::size_t i = 0; i < values_.size(); ++i) result[i] = values_[i] * factor;
    return Tensor(shape_, std::move(result));
}

Tensor Tensor::rms_norm(float epsilon) const {
    if (!(epsilon > 0.0F) || !std::isfinite(epsilon))
        throw std::invalid_argument("RMSNorm epsilon must be finite and positive");
    if (shape_.empty())
        throw std::invalid_argument("tensor shape cannot be empty");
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
        const double mean_square = square_sum / static_cast<double>(width);
        const double inverse_rms = 1.0 / std::sqrt(mean_square + static_cast<double>(epsilon));
        for (std::size_t col = 0; col < width; ++col)
            result[offset + col] = static_cast<float>(values_[offset + col] * inverse_rms);
    }
    return Tensor(shape_, std::move(result));
}

Tensor Tensor::rms_norm(const Tensor& weight, float epsilon) const {
    const Tensor normalized = rms_norm(epsilon);
    if (weight.rank() != 1 || weight.shape_[0] != shape_.back())
        throw std::invalid_argument("RMSNorm weight must have shape {last dimension}");
    std::vector<float> result(values_.size());
    const std::size_t width = shape_.back();
    for (std::size_t i = 0; i < result.size(); ++i)
        result[i] = normalized.values_[i] * weight.values_[i % width];
    return Tensor(shape_, std::move(result));
}

Tensor Tensor::softmax() const {
    if (shape_.empty()) throw std::invalid_argument("tensor shape cannot be empty");
    const std::size_t width = shape_.back();
    const std::size_t rows = values_.size() / width;
    std::vector<float> result(values_.size());
    for (std::size_t row = 0; row < rows; ++row) {
        const std::size_t offset = row * width;
        double maximum = values_[offset];
        for (std::size_t col = 1; col < width; ++col)
            maximum = std::max(maximum, static_cast<double>(values_[offset + col]));
        double sum = 0.0;
        for (std::size_t col = 0; col < width; ++col)
            sum += std::exp(static_cast<double>(values_[offset + col]) - maximum);
        for (std::size_t col = 0; col < width; ++col)
            result[offset + col] =
                static_cast<float>(std::exp(static_cast<double>(values_[offset + col]) - maximum) / sum);
    }
    return Tensor(shape_, std::move(result));
}

} // namespace numi
