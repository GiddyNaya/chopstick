# libchopstick_llama.so: a small JNI layer over llama.cpp's C API (include/llama.h), with
# llama.cpp and ggml linked in statically (CPU backend only).
cmake_minimum_required(VERSION 3.22.1)
project(chopstick_llama LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# The llama.cpp release this layer was written against. It uses the llama_batch_ext /
# llama_process / llama_memory_* API, so tags much older than this will not compile.
set(LLAMA_CPP_TAG "b13465" CACHE STRING "llama.cpp tag to fetch")
set(LLAMA_CPP_DIR "" CACHE PATH "An existing llama.cpp checkout to build instead of fetching")
# -march for ggml on arm64. dotprod + fp16 (ARMv8.2, phones since about 2019) is what Phonon's
# library needs too. Empty = baseline ARMv8.0, slower.
set(CHOPSTICK_ARM_ARCH "armv8.2-a+dotprod+fp16" CACHE STRING "ggml -march on arm64")

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_CCACHE OFF CACHE BOOL "" FORCE)
if(ANDROID_ABI STREQUAL "arm64-v8a" AND CHOPSTICK_ARM_ARCH)
    set(GGML_CPU_ARM_ARCH "${CHOPSTICK_ARM_ARCH}" CACHE STRING "" FORCE)
endif()

if(LLAMA_CPP_DIR)
    message(STATUS "llama.cpp: using checkout ${LLAMA_CPP_DIR}")
    set(LLAMA_SRC "${LLAMA_CPP_DIR}")
else()
    include(FetchContent)
    # The release tarball, not a git clone: CMake's shallow clone still fetches the tip of every
    # branch of the repository, which is hundreds of megabytes.
    FetchContent_Declare(llama_cpp
        URL https://github.com/ggml-org/llama.cpp/archive/refs/tags/${LLAMA_CPP_TAG}.tar.gz)
    FetchContent_GetProperties(llama_cpp)
    if(NOT llama_cpp_POPULATED)
        message(STATUS "llama.cpp: fetching ${LLAMA_CPP_TAG}")
        FetchContent_Populate(llama_cpp)
    endif()
    set(LLAMA_SRC "${llama_cpp_SOURCE_DIR}")
endif()
add_subdirectory("${LLAMA_SRC}" llama.cpp EXCLUDE_FROM_ALL)

add_library(chopstick_llama SHARED chopstick_llama.cpp)
target_link_libraries(chopstick_llama PRIVATE llama log)
# Only the JNI entry points are exported.
target_compile_options(chopstick_llama PRIVATE -fvisibility=hidden -Wall -Wextra)
# --strip-all: debug variants are not stripped by the Android Gradle plugin, and llama.cpp's
# symbols are 55 MB.
target_link_options(chopstick_llama PRIVATE -Wl,--exclude-libs,ALL -Wl,-z,max-page-size=16384 -Wl,--strip-all)
