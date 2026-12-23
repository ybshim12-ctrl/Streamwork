cmake_minimum_required(VERSION 3.21)
project(Streamwork VERSION 0.4.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(SW_CUDA_ARCHS "120" CACHE STRING "Target CUDA SM architectures (e.g. 86;89;90;120)")
find_package(CUDAToolkit REQUIRED)

add_library(streamwork STATIC
    src/runtime.cpp
    src/fitq_format.cpp
    src/safetensors.cpp
    src/tokenizer.cpp
    src/model_runner.cpp
    src/cuda_kernels.cu
)

set_target_properties(streamwork PROPERTIES
    CUDA_ARCHITECTURES "${SW_CUDA_ARCHS}"
    CUDA_SEPARABLE_COMPILATION ON
)

target_include_directories(streamwork PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(streamwork PUBLIC
    CUDA::cudart
    CUDA::cublasLt
)

add_executable(streamwork_server src/streamwork_main.cpp)
set_target_properties(streamwork_server PROPERTIES OUTPUT_NAME "streamwork")
target_link_libraries(streamwork_server PRIVATE streamwork)
target_compile_definitions(streamwork_server PRIVATE
    SW_DEFAULT_DASHBOARD_PATH="${CMAKE_CURRENT_SOURCE_DIR}/dashboard/index.html"
)

enable_testing()
add_executable(test_streamwork tests/test_streamwork.cpp)
target_link_libraries(test_streamwork PRIVATE streamwork)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../fitq-spec/vectors/rows.fitq")
    target_compile_definitions(test_streamwork PRIVATE
        SW_FITQ_VECTORS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../fitq-spec/vectors"
    )
endif()
if(EXISTS "/mnt/c/Users/USER/ComfyUI-Shared/models/text_encoders/qwen_0.6b_ace15.safetensors")
    target_compile_definitions(test_streamwork PRIVATE
        SW_COMFYUI_MODELS_DIR="/mnt/c/Users/USER/ComfyUI-Shared/models"
    )
endif()

add_test(NAME streamwork_gpu_tests COMMAND test_streamwork)
