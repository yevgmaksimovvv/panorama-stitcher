cmake_minimum_required(VERSION 3.24)
project(panorama_cube_tiles LANGUAGES CXX)

find_package(OpenCV 4.12.0 EXACT CONFIG REQUIRED COMPONENTS core imgproc imgcodecs)

add_executable(panorama_cube_tiles cube_tiles.cpp)
target_compile_features(panorama_cube_tiles PRIVATE cxx_std_17)
target_link_libraries(panorama_cube_tiles PRIVATE opencv_imgcodecs opencv_imgproc opencv_core)
