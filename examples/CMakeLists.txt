# Examples CMakeLists.txt

# Basic C example
add_executable(basic_quantize basic_quantize.c)
target_link_libraries(basic_quantize ChromaCrusher)

# K-means comparison
add_executable(kmeans_comparison kmeans_comparison.c)
target_link_libraries(kmeans_comparison ChromaCrusher)

# Temporal coherence
add_executable(temporal_coherence temporal_coherence.c)
target_link_libraries(temporal_coherence ChromaCrusher)

# C++ example
add_executable(cpp_example cpp_example.cpp)
target_link_libraries(cpp_example ChromaCrusher)

# Set output directory
set_target_properties(
    basic_quantize
    kmeans_comparison
    temporal_coherence
    cpp_example
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)
