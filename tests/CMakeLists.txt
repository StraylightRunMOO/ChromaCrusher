# Tests CMakeLists.txt

add_executable(test_quantize test_quantize.c)
target_link_libraries(test_quantize ChromaCrusher)

set_target_properties(test_quantize
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

add_test(NAME quantize_tests COMMAND test_quantize)
