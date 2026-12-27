include(third_party/verify_opencv.cmake)
# Do not silently replace an explicitly selected package with another installation.
set(panorama_opencv_search)
if(OpenCV_DIR)
    set(panorama_opencv_search PATHS "${OpenCV_DIR}" NO_DEFAULT_PATH)
elseif(NOT "$ENV{OpenCV_DIR}" STREQUAL "")
    set(panorama_opencv_search PATHS "$ENV{OpenCV_DIR}" NO_DEFAULT_PATH)
endif()
find_package(OpenCV 4.12.0 EXACT CONFIG REQUIRED COMPONENTS core imgproc features2d calib3d
    ${panorama_opencv_search})
if(NOT OpenCV_VERSION STREQUAL "4.12.0" OR OpenCV_VERSION_STATUS)
    message(FATAL_ERROR "Expected OpenCV 4.12.0, found ${OpenCV_VERSION}${OpenCV_VERSION_STATUS}")
endif()
find_package(Eigen3 3.4 QUIET NO_MODULE)
add_library(panorama_fisheye_local_features STATIC
    third_party/opencv-features/sift.cpp
    third_party/opencv-features/sift_buffer.cpp
    third_party/opencv-features/mask_geometry.cpp
    third_party/opencv-features/float_l2_match.cpp)
target_compile_features(panorama_fisheye_local_features PUBLIC cxx_std_20)
target_include_directories(panorama_fisheye_local_features PUBLIC third_party/opencv-features)
target_include_directories(panorama_fisheye_local_features SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS})
target_link_libraries(panorama_fisheye_local_features PRIVATE opencv_imgproc)
if(PANORAMA_ENABLE_SANITIZERS)
    target_compile_definitions(panorama_fisheye_local_features PRIVATE OPENCV_ENABLE_MEMORY_SANITIZER=1)
endif()
add_library(panorama_fisheye_opencv_exposure STATIC
    src/fisheye_floor_gain.cpp third_party/opencv-exposure/exposure_compensate.cpp)
target_link_libraries(panorama_fisheye_opencv_exposure PRIVATE panorama_core opencv_imgproc)
target_include_directories(panorama_fisheye_opencv_exposure PUBLIC third_party/opencv-exposure)
target_include_directories(panorama_fisheye_opencv_exposure SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
if(Eigen3_FOUND)
    target_link_libraries(panorama_fisheye_opencv_exposure PRIVATE Eigen3::Eigen)
    target_compile_definitions(panorama_fisheye_opencv_exposure PRIVATE HAVE_EIGEN=1)
endif()
target_compile_definitions(panorama_fisheye_opencv_exposure INTERFACE PANORAMA_HAVE_OPENCV_EXPOSURE=1)
target_link_libraries(panorama_fisheye_verification PRIVATE panorama_fisheye_opencv_exposure)
add_library(panorama_fisheye_opencv_blending STATIC third_party/opencv-blending/blenders.cpp)
target_compile_features(panorama_fisheye_opencv_blending PRIVATE cxx_std_20)
target_include_directories(panorama_fisheye_opencv_blending PUBLIC third_party/opencv-blending)
target_include_directories(panorama_fisheye_opencv_blending SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS})
target_link_libraries(panorama_fisheye_opencv_blending PRIVATE opencv_imgproc)
target_compile_definitions(panorama_fisheye_opencv_blending INTERFACE PANORAMA_HAVE_OPENCV_BLENDING=1)
target_link_libraries(panorama_fisheye_verification PRIVATE panorama_fisheye_opencv_blending)
target_link_libraries(panorama_verify_fisheye_render PRIVATE panorama_fisheye_opencv_blending)
if(BUILD_TESTING)
    add_test(NAME opencv_reference.port_integrity
        COMMAND "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_opencv_ports.cmake")
    target_link_libraries(panorama_fisheye_rotation_tests PRIVATE panorama_fisheye_opencv_exposure)
    add_test(NAME fisheye_rotation.floor_gain COMMAND panorama_fisheye_rotation_tests floor_gain)
    add_test(NAME spherical_composition.full_multiband_precision
        COMMAND panorama_verify_fisheye_render --verify-full-multiband-precision)
    add_test(NAME spherical_composition.factory_direct_fallback
        COMMAND panorama_verify_fisheye_render --verify-factory-direct-fallback)
    add_executable(panorama_factory_gravity_tests tests/test_factory_gravity.cpp)
    target_compile_features(panorama_factory_gravity_tests PRIVATE cxx_std_20)
    target_include_directories(panorama_factory_gravity_tests PRIVATE src)
    target_link_libraries(panorama_factory_gravity_tests PRIVATE opencv_core)
    add_test(NAME spherical_composition.factory_gravity COMMAND panorama_factory_gravity_tests)
endif()
add_library(panorama_fisheye_ground STATIC src/fisheye_ground.cpp)
target_compile_features(panorama_fisheye_ground PUBLIC cxx_std_20)
target_include_directories(panorama_fisheye_ground PUBLIC src)
target_link_libraries(panorama_fisheye_ground PUBLIC panorama_core PRIVATE panorama_codecs panorama_fisheye_selection
    panorama_fisheye_opencv_exposure panorama_fisheye_local_features opencv_imgproc)
target_include_directories(panorama_fisheye_ground SYSTEM PRIVATE third_party/stb ${OpenCV_INCLUDE_DIRS})

add_library(panorama_fisheye_ground_cli STATIC src/fisheye_ground_cli.cpp)
target_link_libraries(panorama_fisheye_ground_cli PRIVATE panorama_fisheye_ground panorama_codecs)
add_executable(panorama_probe_fisheye_feature_charts src/fisheye_command_main.cpp src/fisheye_ground_tool.cpp)
target_compile_definitions(panorama_probe_fisheye_feature_charts PRIVATE PANORAMA_FISHEYE_COMMAND=ground_tool)
# Put both static users of imgproc before it, without importing exposure
# definitions or include paths into the command-line tool.
target_link_libraries(panorama_probe_fisheye_feature_charts PRIVATE panorama_fisheye_ground_cli
    panorama_fisheye_ground panorama_codecs panorama_fisheye_local_features
    $<LINK_ONLY:panorama_fisheye_opencv_exposure> opencv_imgproc)

add_library(panorama_fisheye_stages STATIC src/fisheye_stages.cpp)
target_link_libraries(panorama_fisheye_stages PUBLIC panorama_fisheye_review_core
    panorama_fisheye_verification panorama_fisheye_ground)

find_package(OpenSSL QUIET COMPONENTS Crypto)
add_executable(panorama_fisheye src/fisheye_pipeline.cpp src/fisheye_nadir_view.cpp src/fisheye_factory.cpp
    src/fisheye_factory_orientation.cpp src/fisheye_factory_geometry.cpp src/fisheye_duplicate_audit.cpp
    src/fisheye_factory_qoocam.cpp src/fisheye_registered_contour.cpp
    src/fisheye_factory_plane_fit.cpp src/fisheye_factory_plane_motion.cpp src/fisheye_factory_plane_selection.cpp
    src/fisheye_source_line_horizon.cpp third_party/opencv-seams/seam_pair.cpp)
target_include_directories(panorama_fisheye PRIVATE third_party/opencv-seams)
# Put the static stage implementations before their shared codec and OpenCV dependencies.
target_link_libraries(panorama_fisheye PRIVATE panorama_fisheye_stages panorama_fisheye_review_core
    panorama_fisheye_verification panorama_fisheye_ground panorama_codecs panorama_fisheye_local_features
    $<LINK_ONLY:panorama_fisheye_opencv_blending> $<LINK_ONLY:panorama_fisheye_opencv_exposure>
    opencv_calib3d opencv_features2d opencv_imgproc)
if(OpenSSL_FOUND)
    target_sources(panorama_fisheye PRIVATE src/fisheye_mixed_calibration.cpp src/fisheye_mixed_export.cpp
        src/fisheye_reduced_export.cpp)
    target_link_libraries(panorama_fisheye PRIVATE OpenSSL::Crypto)
    target_compile_definitions(panorama_fisheye PRIVATE PANORAMA_HAVE_MIXED_CALIBRATION=1)
endif()
target_include_directories(panorama_fisheye SYSTEM PRIVATE third_party/stb ${OpenCV_INCLUDE_DIRS})
if(BUILD_TESTING)
    add_test(NAME fisheye_cli.options COMMAND "${CMAKE_COMMAND}"
        "-DCLI=$<TARGET_FILE:panorama_fisheye>" "-DFIXTURE=$<TARGET_FILE:panorama_fisheye_cli_fixture>"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_fisheye_cli.cmake")
    add_test(NAME fisheye_cli.guarded_multiband COMMAND "${CMAKE_COMMAND}"
        "-DCLI=$<TARGET_FILE:panorama_fisheye>" "-DFIXTURE=$<TARGET_FILE:panorama_fisheye_cli_fixture>"
        "-DHAVE_MIXED=${OpenSSL_FOUND}" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_guarded_multiband.cmake")
    add_executable(panorama_fisheye_stage_tests tests/test_fisheye_stages.cpp)
    target_link_libraries(panorama_fisheye_stage_tests PRIVATE panorama_fisheye_stages Threads::Threads)
    add_test(NAME fisheye_stages.isolation COMMAND "${CMAKE_COMMAND}"
        "-DFIXTURE=$<TARGET_FILE:panorama_fisheye_cli_fixture>" "-DSTAGES=$<TARGET_FILE:panorama_fisheye_stage_tests>"
        "-DREVIEW=$<TARGET_FILE:panorama_fisheye_review>" "-DVERIFY=$<TARGET_FILE:panorama_verify_fisheye_render>"
        "-DGROUND=$<TARGET_FILE:panorama_probe_fisheye_feature_charts>"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_fisheye_stages.cmake")
    add_executable(panorama_fisheye_ground_tests tests/test_fisheye_ground.cpp)
    target_link_libraries(panorama_fisheye_ground_tests PRIVATE panorama_fisheye_ground panorama_codecs)
    add_test(NAME fisheye_ground.selection COMMAND panorama_fisheye_ground_tests)
    add_test(NAME fisheye_ground.ring_with_poles COMMAND panorama_probe_fisheye_feature_charts --verify-ring-with-poles)
    add_test(NAME fisheye_ground.acquired_taps COMMAND panorama_probe_fisheye_feature_charts --verify-acquired-ground-taps)
    add_test(NAME fisheye_ground.line_profiles COMMAND panorama_probe_fisheye_feature_charts --verify-ground-lines)
    add_test(NAME fisheye_ground.local_features COMMAND panorama_probe_fisheye_feature_charts --verify-local-features)
endif()
