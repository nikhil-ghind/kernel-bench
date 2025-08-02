# Dependency-free assert-based tests (no gtest) so they build anywhere the core
# library does.
add_executable(kbench_tests test_protocol.cpp test_reference.cpp test_main.cpp)
target_link_libraries(kbench_tests PRIVATE kbench_core)
add_test(NAME kbench_tests COMMAND kbench_tests)
