cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED ROCM_PATH)
    if(DEFINED ENV{ROCM_PATH})
        set(ROCM_PATH "$ENV{ROCM_PATH}" CACHE PATH "Path to ROCm installation")
    elseif(EXISTS "$ENV{HOME}/rocm-10/install/bin/amdclang++")
        set(ROCM_PATH "$ENV{HOME}/rocm-10/install" CACHE PATH "Path to ROCm installation")
    else()
        set(ROCM_PATH "/opt/rocm" CACHE PATH "Path to ROCm installation")
    endif()
endif()
set(CMAKE_PREFIX_PATH "${ROCM_PATH}" ${CMAKE_PREFIX_PATH})
set(CMAKE_CXX_COMPILER "${ROCM_PATH}/bin/amdclang++" CACHE FILEPATH "" FORCE)
set(CMAKE_HIP_COMPILER "${ROCM_PATH}/bin/amdclang++" CACHE FILEPATH "" FORCE)
set(CMAKE_HIP_ARCHITECTURES "gfx1101;gfx1200" CACHE STRING "Target AMD GPU architectures")

project(museglimmer-hip LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(hip REQUIRED)

set(WEB_UI_HTML "${CMAKE_CURRENT_SOURCE_DIR}/web/index.html")
set(WEB_UI_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/web_ui_html.hpp")
add_custom_command(
    OUTPUT "${WEB_UI_HEADER}"
    COMMAND ${CMAKE_COMMAND}
        "-DINPUT_FILE=${WEB_UI_HTML}"
        "-DOUTPUT_FILE=${WEB_UI_HEADER}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_web_ui.cmake"
    DEPENDS "${WEB_UI_HTML}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_web_ui.cmake"
    COMMENT "Embedding web/index.html into ${WEB_UI_HEADER}"
    VERBATIM
)

add_executable(museglimmer-hip
    src/main.cpp
    src/json.cpp
    src/safetensors.cpp
    src/tokenizer.cpp
    src/model.cpp
    src/dflash2.cpp
    src/vision.cpp
    src/pinned_copy.cpp
    src/engine.cpp
    src/server.cpp
    "${WEB_UI_HEADER}"
    src/kernels/probe.hip
    src/kernels/fq4_gemm.hip
    src/kernels/glimmer_ops.hip
    src/kernels/dflash2_ops.hip
    src/kernels/vision_ops.hip
)

target_include_directories(museglimmer-hip PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_BINARY_DIR}/generated
    ${ROCM_PATH}/include
)

target_compile_options(museglimmer-hip PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
    $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wall -Wextra -isystem ${ROCM_PATH}/include>
)

target_link_libraries(museglimmer-hip PRIVATE hip::host pthread jpeg png)
set_target_properties(museglimmer-hip PROPERTIES
    BUILD_RPATH "${ROCM_PATH}/lib"
    INSTALL_RPATH "${ROCM_PATH}/lib"
)
