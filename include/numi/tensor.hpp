#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace numi {

class Tensor {
public:
    Tensor(std::vector<std::size_t> shape, std::vector<float> values);
    static Tensor zeros(std::vector<std::size_t> shape);
    static Tensor random_normal(std::vector<std::size_t> shape, float standard_deviation, std::uint64_t seed);

    [[nodiscard]] const std::vector<std::size_t>& shape() const noexcept;
    [[nodiscard]] const std::vector<float>& values() const noexcept;
    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] std::size_t rank() const noexcept;
    [[nodiscard]] float at(std::size_t row, std::size_t column) const;
    float& at(std::size_t row, std::size_t column);
    [[nodiscard]] Tensor matmul(const Tensor& other) const;
    [[nodiscard]] Tensor add(const Tensor& other) const;
    [[nodiscard]] Tensor rms_norm(float epsilon = 1.0e-5F) const;

private:
    std::vector<std::size_t> shape_;
    std::vector<float> values_;
    [[nodiscard]] static std::size_t element_count(std::span<const std::size_t> shape);
};

} // namespace numi
