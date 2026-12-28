cmake_minimum_required(VERSION 3.16)

project(ebsd_cpp_restoration LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(GTest REQUIRED)

add_executable(hello hello.cpp)

add_executable(opencv_check opencv_check.cpp)
target_include_directories(
    opencv_check PRIVATE ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(opencv_check PRIVATE ${OpenCV_LIBS})

add_library(ebsd_core src/stats.cpp)
target_include_directories(
    ebsd_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(ebsd_core PUBLIC ${OpenCV_LIBS})
target_compile_options(
    ebsd_core PRIVATE -Wall -Wextra -Wpedantic
)

add_executable(image_stats src/image_stats.cpp)
target_link_libraries(image_stats PRIVATE ebsd_core)

enable_testing()
add_test(NAME opencv_smoke_test COMMAND opencv_check)

add_executable(test_stats tests/test_stats.cpp)
target_link_libraries(
    test_stats PRIVATE ebsd_core GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(test_stats)
# Rotation core
target_sources(ebsd_core PRIVATE src/rotation.cpp)

add_executable(rotation_check src/rotation_check.cpp)
target_link_libraries(rotation_check PRIVATE ebsd_core)

add_executable(test_rotation tests/test_rotation.cpp)
target_link_libraries(
    test_rotation PRIVATE ebsd_core GTest::gtest_main
)
gtest_discover_tests(test_rotation)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(
    NAME rotation_python_cpp_parity
    COMMAND
        ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/python/check_rotation_parity.py
        --exe $<TARGET_FILE:rotation_check>
)

# Masked orientation metrics
target_sources(ebsd_core PRIVATE src/orientation_metrics.cpp)

add_executable(
    test_orientation_metrics
    tests/test_orientation_metrics.cpp
)

target_link_libraries(
    test_orientation_metrics PRIVATE ebsd_core GTest::gtest_main
)

gtest_discover_tests(test_orientation_metrics)
