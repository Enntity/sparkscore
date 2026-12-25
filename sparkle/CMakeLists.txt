# SPDX-License-Identifier: Apache-2.0
# Out-of-tree Glitter Sparkle plugin for SparkScore (d3-ultra 27B NVFP4/FP8 + 27-layer ViT).
# Builds against an installed Glitter core SDK (`find_package(Glitter REQUIRED)`).
cmake_minimum_required(VERSION 3.22)
project(sparkscore_sparkle VERSION 0.2.0 LANGUAGES CXX)

find_package(Glitter REQUIRED)
if(GLITTER_HAS_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
endif()

find_package(ZLIB QUIET)
find_package(JPEG QUIET)

set(SPARKSCORE_SOURCES
  pack_store.cpp
  vision.cpp
  sparkscore.cpp
  server.cpp
  sparkle_sparkscore.cpp
)
if(GLITTER_HAS_CUDA)
  list(APPEND SPARKSCORE_SOURCES
    kernels_dense.cu
    kernels/w4a4_sm121.cu
    kernels/prefill_fp8_tc.cu
    nemotron.cu
    kernels_gdn.cu
    kernels_attn.cu
    kernels_elem.cu
    kernels_pack.cu
    kernels_vision.cu
  )
endif()

glitter_add_external_sparkle(sparkscore IEEE_CUDA ${SPARKSCORE_SOURCES})
target_include_directories(glitter_sparkle_sparkscore PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")

if(GLITTER_HAS_CUDA)
  target_link_libraries(glitter_sparkle_sparkscore PRIVATE CUDA::cublasLt CUDA::cuda_driver)
endif()
if(ZLIB_FOUND)
  target_compile_definitions(glitter_sparkle_sparkscore PRIVATE GLITTER_HAS_ZLIB=1)
  target_link_libraries(glitter_sparkle_sparkscore PRIVATE ZLIB::ZLIB)
else()
  target_compile_definitions(glitter_sparkle_sparkscore PRIVATE GLITTER_HAS_ZLIB=0)
endif()
if(JPEG_FOUND)
  target_compile_definitions(glitter_sparkle_sparkscore PRIVATE GLITTER_HAS_JPEG=1)
  target_link_libraries(glitter_sparkle_sparkscore PRIVATE JPEG::JPEG)
else()
  target_compile_definitions(glitter_sparkle_sparkscore PRIVATE GLITTER_HAS_JPEG=0)
endif()

install(TARGETS glitter_sparkle_sparkscore
  LIBRARY DESTINATION "${GLITTER_SPARKLE_INSTALL_DIR}"
)
