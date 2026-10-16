cmake_minimum_required(VERSION 3.24)
project(panorama_stitcher VERSION 0.1.0 LANGUAGES CXX)

include(CTest)
option(PANORAMA_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
set(PANORAMA_REFERENCE_PYTHON "" CACHE FILEPATH "Optional Python with NumPy and Pillow for independent real-image verification")

add_library(panorama_core src/image.cpp src/filters.cpp)
target_include_directories(panorama_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(panorama_core PUBLIC cxx_std_20)
set_target_properties(panorama_core PROPERTIES CXX_EXTENSIONS OFF)

# Image file codecs are isolated from the algorithm library.
add_library(panorama_codecs STATIC src/codecs.cpp)
target_include_directories(panorama_codecs SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb")
target_link_libraries(panorama_codecs PUBLIC panorama_core)

add_executable(panorama_step01 src/step01.cpp)
target_link_libraries(panorama_step01 PRIVATE panorama_codecs)

set(panorama_targets panorama_core panorama_codecs panorama_step01)
if(BUILD_TESTING)
    add_executable(panorama_tests tests/test_core.cpp)
    target_link_libraries(panorama_tests PRIVATE panorama_codecs)
    list(APPEND panorama_targets panorama_tests)
    foreach(test_name IN ITEMS image grayscale borders correlation gaussian sobel laplacian invalid io)
        add_test(NAME "core.${test_name}" COMMAND panorama_tests "${test_name}")
    endforeach()
    foreach(photo IN ITEMS astronaut camera coffee)
        add_test(NAME "real.${photo}" COMMAND panorama_step01
            "${CMAKE_CURRENT_SOURCE_DIR}/data/real/${photo}.png"
            "${CMAKE_CURRENT_BINARY_DIR}/test-artifacts/${photo}" --sigma 1.6)
    endforeach()
    if(PANORAMA_REFERENCE_PYTHON)
        add_test(NAME reference.real_images COMMAND "${PANORAMA_REFERENCE_PYTHON}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tools/verify_step01.py"
            --binary $<TARGET_FILE:panorama_step01>
            --output "${CMAKE_CURRENT_BINARY_DIR}/reference-evidence")
        set_tests_properties(reference.real_images PROPERTIES TIMEOUT 180)
    endif()
endif()

foreach(target IN LISTS panorama_targets)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
        if(PANORAMA_ENABLE_SANITIZERS)
            target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
            target_link_options(${target} PRIVATE -fsanitize=address,undefined)
        endif()
    elseif(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive-)
    endif()
endforeach()
