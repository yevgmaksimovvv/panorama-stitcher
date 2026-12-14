cmake_minimum_required(VERSION 3.20)
project(MissingFrameLab LANGUAGES CXX)

find_package(OpenCV CONFIG REQUIRED COMPONENTS core imgproc imgcodecs features2d calib3d)
find_package(nlohmann_json CONFIG REQUIRED)

get_filename_component(DEFAULT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(PANORAMA_ROOT "${DEFAULT_ROOT}" CACHE PATH "Existing panorama-stitcher checkout")
set(PANORAMA_NATIVE_BUILD "${PANORAMA_ROOT}/build/release" CACHE PATH "Matching panorama-stitcher library directory")
if(NOT EXISTS "${PANORAMA_NATIVE_BUILD}/libpanorama_core.a" OR
   NOT EXISTS "${PANORAMA_NATIVE_BUILD}/libpanorama_native_render.a" OR
   NOT EXISTS "${PANORAMA_NATIVE_BUILD}/libpanorama_codecs.a")
  message(FATAL_ERROR "Set PANORAMA_ROOT and PANORAMA_NATIVE_BUILD to a checkout and its built native libraries")
endif()

add_executable(missing_frame_lab main.cpp auto_calibration.cpp damage_repair.cpp optical_support.cpp ring_trajectory.cpp)
target_compile_features(missing_frame_lab PRIVATE cxx_std_20)
target_compile_options(missing_frame_lab PRIVATE -Wall -Wextra -Wpedantic)
target_include_directories(missing_frame_lab PRIVATE "${PANORAMA_ROOT}/include")
target_link_libraries(missing_frame_lab PRIVATE
  "${PANORAMA_NATIVE_BUILD}/libpanorama_codecs.a"
  "${PANORAMA_NATIVE_BUILD}/libpanorama_core.a"
  opencv_core opencv_imgproc opencv_imgcodecs opencv_features2d opencv_calib3d nlohmann_json::nlohmann_json)

add_executable(damage_fixture damage_fixture.cpp)
target_compile_features(damage_fixture PRIVATE cxx_std_20)
target_compile_options(damage_fixture PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(damage_fixture PRIVATE opencv_core opencv_imgproc opencv_imgcodecs nlohmann_json::nlohmann_json)

add_library(opencv_inpaint_port STATIC
  "${PANORAMA_ROOT}/third_party/opencv-inpaint/inpaint.cpp"
  "${PANORAMA_ROOT}/third_party/opencv-inpaint/shift_map.cpp")
target_compile_features(opencv_inpaint_port PRIVATE cxx_std_20)
target_include_directories(opencv_inpaint_port PUBLIC "${PANORAMA_ROOT}/third_party/opencv-inpaint")
target_link_libraries(opencv_inpaint_port PUBLIC opencv_core PRIVATE opencv_imgproc)

add_executable(missing_frame_preview preview_main.cpp preview_fill.cpp)
target_compile_features(missing_frame_preview PRIVATE cxx_std_20)
target_compile_options(missing_frame_preview PRIVATE -Wall -Wextra -Wpedantic)
target_include_directories(missing_frame_preview PRIVATE "${PANORAMA_ROOT}/include")
target_link_libraries(missing_frame_preview PRIVATE
  "${PANORAMA_NATIVE_BUILD}/libpanorama_core.a"
  opencv_inpaint_port opencv_core opencv_imgproc opencv_imgcodecs nlohmann_json::nlohmann_json)

add_executable(curved_fixture curved_fixture.cpp)
target_compile_features(curved_fixture PRIVATE cxx_std_20)
target_link_libraries(curved_fixture PRIVATE opencv_core opencv_imgproc opencv_imgcodecs)
add_executable(gallery_seam seam.cpp)
target_compile_features(gallery_seam PRIVATE cxx_std_20)
target_link_libraries(gallery_seam PRIVATE opencv_core opencv_imgcodecs)

include(CTest)
if(BUILD_TESTING)
  add_test(NAME missing_frame.curve_holdout
    COMMAND "${CMAKE_COMMAND}" "-DGENERATOR=$<TARGET_FILE:curved_fixture>"
            "-DPREVIEW=$<TARGET_FILE:missing_frame_preview>"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/test_curve.cmake")
endif()
