cmake_minimum_required(VERSION 3.14)
project(ChromaCrusher 
    VERSION 4.0.0
    DESCRIPTION "Production-grade color quantization with runtime SIMD dispatch"
    LANGUAGES C CXX
)

# ============================================================================
# Options
# ============================================================================

option(CC_BUILD_EXAMPLES "Build example programs" ON)
option(CC_BUILD_TESTS "Build test suite" ON)
option(CC_BUILD_BENCHMARKS "Build benchmarks" ON)
option(CC_ENABLE_OPENMP "Enable OpenMP parallelization" ON)
option(CC_USE_OKLAB "Use Oklab color space instead of YCbCr" OFF)
option(CC_ENABLE_DITHER "Enable Stucki dithering" ON)
option(CC_ENABLE_ALPHA "Enable alpha channel support" OFF)
option(CC_FIXED_POINT_DITHER "Use fixed-point arithmetic for dithering" OFF)
option(CC_INSTALL "Install headers and CMake config" ON)

# ============================================================================
# C/C++ Standards
# ============================================================================

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ============================================================================
# Compiler Detection
# ============================================================================

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
    set(CC_COMPILER_GCC_LIKE TRUE)
elseif(CMAKE_C_COMPILER_ID MATCHES "MSVC|Intel")
    set(CC_COMPILER_MSVC_LIKE TRUE)
endif()

# ============================================================================
# Architecture Detection
# ============================================================================

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64|i[3-6]86")
    set(CC_ARCH_X86 TRUE)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
    set(CC_ARCH_ARM TRUE)
endif()

# ============================================================================
# Compiler Flags
# ============================================================================

if(CC_COMPILER_GCC_LIKE)
    # General optimization flags
    add_compile_options(
        -O3
        -ffast-math
        -fomit-frame-pointer
        -funroll-loops
    )
    
    # Architecture-specific flags
    if(CC_ARCH_X86)
        add_compile_options(-march=native)
    elseif(CC_ARCH_ARM)
        add_compile_options(-march=native)
    endif()
    
    # Warnings
    add_compile_options(
        -Wall
        -Wextra
        -Wpedantic
        -Wno-unused-parameter
    )
    
elseif(CC_COMPILER_MSVC_LIKE)
    add_compile_options(
        /O2
        /fp:fast
        /W3
    )
endif()

# ============================================================================
# OpenMP
# ============================================================================

if(CC_ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_C_FOUND)
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
    endif()
endif()

# ============================================================================
# Configuration Header
# ============================================================================

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/CCConfig.h.in
    ${CMAKE_CURRENT_BINARY_DIR}/include/CCConfig.h
)

# ============================================================================
# Interface Library (Header-only)
# ============================================================================

add_library(ChromaCrusher INTERFACE)
add_library(CC::ChromaCrusher ALIAS ChromaCrusher)

target_include_directories(ChromaCrusher INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# Compile definitions based on options
target_compile_definitions(ChromaCrusher INTERFACE
    $<$<BOOL:${CC_USE_OKLAB}>:CC_USE_OKLAB=1>
    $<$<BOOL:${CC_ENABLE_DITHER}>:CC_ENABLE_DITHER=1>
    $<$<BOOL:${CC_ENABLE_ALPHA}>:CC_ENABLE_ALPHA=1>
    $<$<BOOL:${CC_FIXED_POINT_DITHER}>:CC_FIXED_POINT_DITHER=1>
)

# Link math library on Unix
if(UNIX AND NOT APPLE)
    target_link_libraries(ChromaCrusher INTERFACE m)
endif()

# ============================================================================
# Examples
# ============================================================================

if(CC_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

# ============================================================================
# Tests
# ============================================================================

if(CC_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# ============================================================================
# Benchmarks
# ============================================================================

if(CC_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

# ============================================================================
# Installation
# ============================================================================

if(CC_INSTALL)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)
    
    # Install headers
    install(DIRECTORY include/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )
    
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/include/CCConfig.h
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )
    
    # Install CMake config
    configure_package_config_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/ChromaCrusherConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/ChromaCrusherConfig.cmake
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ChromaCrusher
    )
    
    write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/ChromaCrusherConfigVersion.cmake
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    
    install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/ChromaCrusherConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/ChromaCrusherConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ChromaCrusher
    )
    
    # Export targets
    install(TARGETS ChromaCrusher
        EXPORT ChromaCrusherTargets
    )
    
    install(EXPORT ChromaCrusherTargets
        FILE ChromaCrusherTargets.cmake
        NAMESPACE CC::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ChromaCrusher
    )
endif()

# ============================================================================
# Summary
# ============================================================================

message(STATUS "")
message(STATUS "ChromaCrusher Configuration:")
message(STATUS "  Version: ${PROJECT_VERSION}")
message(STATUS "  Build examples: ${CC_BUILD_EXAMPLES}")
message(STATUS "  Build tests: ${CC_BUILD_TESTS}")
message(STATUS "  Build benchmarks: ${CC_BUILD_BENCHMARKS}")
message(STATUS "  OpenMP: ${CC_ENABLE_OPENMP}")
message(STATUS "  Oklab: ${CC_USE_OKLAB}")
message(STATUS "  Dither: ${CC_ENABLE_DITHER}")
message(STATUS "  Alpha: ${CC_ENABLE_ALPHA}")
message(STATUS "  Fixed-point dither: ${CC_FIXED_POINT_DITHER}")
message(STATUS "  Install: ${CC_INSTALL}")
message(STATUS "")
