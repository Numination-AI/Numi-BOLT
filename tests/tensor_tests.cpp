#include "numi/tensor.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void require(bool condition, const char* message) {
    if (!condition) { std::cerr << "FAILED: " << message << '\n'; std::exit(EXIT_FAILURE); }
}
void test_seeded_initialization() {
    const auto a = numi::Tensor::random_normal({4, 8}, 0.02F, 1234);
    const auto b = numi::Tensor::random_normal({4, 8}, 0.02F, 1234);
    const auto c = numi::Tensor::random_normal({4, 8}, 0.02F, 4321);
    require(a.values() == b.values(), "same seed reproduces weights");
    require(a.values() != c.values(), "different seeds change weights");
}
void test_matmul() {
    const numi::Tensor a({2, 3}, {1, 2, 3, 4, 5, 6});
    const numi::Tensor b({3, 2}, {7, 8, 9, 10, 11, 12});
    const auto c = a.matmul(b);
    require(c.shape() == std::vector<std::size_t>({2, 2}), "matmul shape");
    require(std::abs(c.at(0, 0) - 58.0F) < 1.0e-5F, "matmul first value");
    require(std::abs(c.at(1, 1) - 154.0F) < 1.0e-5F, "matmul last value");
}
void test_rms_norm() {
    const numi::Tensor input({2, 3}, {1, 2, 3, -2, 0, 2});
    const auto output = input.rms_norm();
    require(output.shape() == input.shape(), "RMSNorm preserves shape");
    for (const float value : output.values()) require(std::isfinite(value), "RMSNorm is finite");
}
}
int main() {
    try { test_seeded_initialization(); test_matmul(); test_rms_norm(); }
    catch (const std::exception& error) { std::cerr << error.what() << '\n'; return EXIT_FAILURE; }
    std::cout << "Numi-BOLT core tests passed\n";
    return EXIT_SUCCESS;
}
