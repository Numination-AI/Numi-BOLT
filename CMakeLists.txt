cmake_minimum_required(VERSION 3.20)
project(numi_bolt VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(numi_core src/tensor.cpp src/rope.cpp src/attention.cpp src/kv_cache.cpp
                      src/config.cpp src/transformer.cpp src/sampling.cpp src/reasoning.cpp
                      src/weight_loader.cpp src/inference.cpp src/config_io.cpp)
target_include_directories(numi_core PUBLIC include)
target_compile_features(numi_core PUBLIC cxx_std_20)

if(MSVC)
  target_compile_options(numi_core PRIVATE /W4 /permissive-)
else()
  target_compile_options(numi_core PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()

enable_testing()
add_executable(numi_core_tests tests/tensor_tests.cpp)
target_link_libraries(numi_core_tests PRIVATE numi_core)
add_test(NAME numi_core_tests COMMAND numi_core_tests)

add_executable(numi_weight_loader_tests tests/weight_loader_tests.cpp)
target_link_libraries(numi_weight_loader_tests PRIVATE numi_core)
add_test(NAME numi_weight_loader_tests COMMAND numi_weight_loader_tests)

add_executable(numi_config_io_tests tests/config_io_tests.cpp)
target_link_libraries(numi_config_io_tests PRIVATE numi_core)
add_test(NAME numi_config_io_tests COMMAND numi_config_io_tests)

add_library(numi_tokenizer tokenizer/tokenizer.cpp)
target_include_directories(numi_tokenizer PUBLIC tokenizer)
target_compile_features(numi_tokenizer PUBLIC cxx_std_20)

add_executable(numi_tokenizer_train examples/tokenizer_train.cpp)
target_link_libraries(numi_tokenizer_train PRIVATE numi_tokenizer)

add_executable(numi_tokenizer_tests tests/tokenizer_tests.cpp)
target_link_libraries(numi_tokenizer_tests PRIVATE numi_tokenizer)
add_test(NAME numi_tokenizer_tests COMMAND numi_tokenizer_tests)

add_executable(numi_chat examples/chat.cpp)
target_link_libraries(numi_chat PRIVATE numi_core numi_tokenizer)
