# Benchmarks CMakeLists.txt

add_executable(bench_quantize bench_quantize.c)
target_link_libraries(bench_quantize ChromaCrusher)

set_target_properties(bench_quantize
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)
