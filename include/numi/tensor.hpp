#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace numi {

// Dense, contiguous, row-major float tensor with value semantics (copies
// own independent storage). Invariants: shape is non-empty with no zero
// dimensions, values().size() is the product of shape, and every value is
// finite. Element (row, column) is values()[row * shape()[1] + column].
//
// A moved-from tensor may be observed (shape/values/size/rank report the
// emptied storage) and assigned to, but computations on it throw:
// std::out_of_range from at(), std::invalid_argument from the operations.
class Tensor {
public:
    // Throws std::invalid_argument (bad shape, size mismatch, non-finite
    // value) and std::overflow_error (element count overflow).
    Tensor(std::vector<std::size_t> shape, std::vector<float> values);
    // Same shape validation as the constructor; random_normal also requires
    // a finite, positive standard deviation. The seed makes the result
    // reproducible for a given shape and standard deviation.
    [[nodiscard]] static Tensor zeros(std::vector<std::size_t> shape);
    [[nodiscard]] static Tensor random_normal(std::vector<std::size_t> shape,
                                              float standard_deviation,
                                              std::uint64_t seed);

    [[nodiscard]] const std::vector<std::size_t>& shape() const noexcept;
    // Read-only view of the storage, valid while this tensor is unchanged.
    [[nodiscard]] const std::vector<float>& values() const noexcept;
    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] std::size_t rank() const noexcept;

    // Rank-2 only. Throws std::out_of_range otherwise or out of bounds.
    [[nodiscard]] float at(std::size_t row, std::size_t column) const;

    // Rank-2 only. Throws std::invalid_argument otherwise.
    [[nodiscard]] Tensor transpose() const;
    // Rank-2 only, no broadcasting; result shape is {rows, other.columns}.
    // Throws std::invalid_argument on incompatible shapes.
    [[nodiscard]] Tensor matmul(const Tensor& other) const;
    // Requires identical shapes, no broadcasting.
    // Throws std::invalid_argument otherwise.
    [[nodiscard]] Tensor add(const Tensor& other) const;
    // Elementwise product; requires identical shapes, no broadcasting.
    // Throws std::invalid_argument otherwise.
    [[nodiscard]] Tensor multiply(const Tensor& other) const;
    // SiLU activation, x / (1 + exp(-x)), computed in double.
    [[nodiscard]] Tensor silu() const;
    // Elementwise difference; requires identical shapes, no broadcasting.
    // Throws std::invalid_argument otherwise.
    [[nodiscard]] Tensor subtract(const Tensor& other) const;
    // Multiplies every element by a scalar. Throws std::invalid_argument
    // unless the scalar is finite.
    [[nodiscard]] Tensor scale(float factor) const;
    // x / sqrt(mean(x^2) + epsilon), per row over the last dimension,
    // accumulated in double. Throws std::invalid_argument unless epsilon
    // is finite and positive.
    [[nodiscard]] Tensor rms_norm(float epsilon = 1.0e-5F) const;
    // rms_norm with a learned per-column gain: weight must have shape
    // {last dimension}. Throws std::invalid_argument on a shape mismatch
    // or an invalid epsilon.
    [[nodiscard]] Tensor rms_norm(const Tensor& weight, float epsilon = 1.0e-5F) const;
    // Softmax over the last dimension, numerically stable (row maximum
    // subtracted before exponentiating) and accumulated in double.
    // Throws std::invalid_argument on an empty (moved-from) shape.
    [[nodiscard]] Tensor softmax() const;

private:
    std::vector<std::size_t> shape_;
    std::vector<float> values_;
    [[nodiscard]] static std::size_t element_count(std::span<const std::size_t> shape);
};

} // namespace numi
