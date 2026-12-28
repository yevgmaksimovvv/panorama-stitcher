add_executable(panorama_dense_normal_tests tests/test_dense_normal.cpp)
target_link_libraries(panorama_dense_normal_tests PRIVATE panorama_core)
add_test(NAME dense_normal.contract COMMAND panorama_dense_normal_tests)
add_executable(panorama_rotation_camera_bundle_tests tests/test_rotation_camera_bundle.cpp)
add_executable(panorama_division_lens_tests tests/test_division_lens.cpp)
add_executable(panorama_projective_lens_tests tests/test_projective_lens.cpp)
target_link_libraries(panorama_projective_lens_tests PRIVATE panorama_core)
add_executable(panorama_projective_local_features_tests tests/test_projective_local_features.cpp)
target_link_libraries(panorama_projective_local_features_tests PRIVATE panorama_codecs)
add_test(NAME projective_local_features.photo COMMAND panorama_projective_local_features_tests photo "${CMAKE_CURRENT_SOURCE_DIR}/data/real/astronaut.png")
add_test(NAME projective_local_features.cohort COMMAND panorama_projective_local_features_tests cohort)
add_test(NAME projective_local_features.adoption COMMAND panorama_projective_local_features_tests adoption "${CMAKE_CURRENT_SOURCE_DIR}/data/real/astronaut.png")
add_executable(panorama_reference_binding_tests tests/test_reference_image_binding.cpp)
target_link_libraries(panorama_reference_binding_tests PRIVATE panorama_codecs)
add_test(NAME reference_geometry.image_binding COMMAND panorama_reference_binding_tests)
add_executable(panorama_projective_lens_native_tests tests/test_projective_lens_native.cpp)
target_link_libraries(panorama_projective_lens_native_tests PRIVATE panorama_native_render_io)
foreach(case IN ITEMS zero binding)
    add_test(NAME "projective_lens_native.${case}" COMMAND panorama_projective_lens_native_tests "${CMAKE_CURRENT_SOURCE_DIR}/data/real/astronaut.png" "${case}")
endforeach()
add_executable(panorama_scene_geometry_tests tests/test_scene_geometry.cpp)
target_link_libraries(panorama_scene_geometry_tests PRIVATE panorama_native_render_io)
panorama_cases(scene_geometry panorama_scene_geometry_tests plane division leakage writer motions)
panorama_cases(projective_lens panorama_projective_lens_tests
    domain padding inverse jacobian fit plain degenerate bounds gauge budget)
add_executable(panorama_rotation_camera_selection_tests tests/test_rotation_camera_selection.cpp)
target_link_libraries(panorama_rotation_camera_selection_tests PRIVATE panorama_native_render_io)
panorama_cases(rotation_camera_selection panorama_rotation_camera_selection_tests
    pinhole division rule grouping order leakage refusal invalid writer review_refusal)
target_link_libraries(panorama_division_lens_tests PRIVATE panorama_core)
panorama_cases(division_lens panorama_division_lens_tests
    inverse derivative rays bundle_derivative recovery shared_recovery scale observability invalid)
add_executable(panorama_rotation_camera_initialization_tests tests/test_rotation_camera_initialization.cpp)
target_link_libraries(panorama_rotation_camera_initialization_tests PRIVATE panorama_native_render_io)
panorama_cases(rotation_camera_initialization panorama_rotation_camera_initialization_tests
    selection order budget invalid)
target_link_libraries(panorama_rotation_camera_bundle_tests PRIVATE panorama_core)
panorama_cases(rotation_camera_bundle panorama_rotation_camera_bundle_tests
    jacobian fit outliers degenerate increment budget invalid protection observability boundary)
add_executable(panorama_rotation_camera_tests tests/test_rotation_camera.cpp)
target_link_libraries(panorama_rotation_camera_tests PRIVATE panorama_core)
panorama_cases(rotation_camera panorama_rotation_camera_tests
    fit gauge roundtrip sphere cheirality negative zoom polar_oracle coverage horizon invalid)
add_executable(panorama_verify_rotation_camera_images tests/verify_rotation_camera_images.cpp)
target_link_libraries(panorama_verify_rotation_camera_images PRIVATE panorama_native_render_io panorama_sha256 panorama_test_pairs)
target_include_directories(panorama_verify_rotation_camera_images SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb")
add_executable(panorama_rotation_camera_pipeline_tests tests/test_rotation_camera_pipeline.cpp)
target_link_libraries(panorama_rotation_camera_pipeline_tests PRIVATE panorama_series_app panorama_native_render_io panorama_sha256 panorama_test_pairs)
target_include_directories(panorama_rotation_camera_pipeline_tests SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb")
add_test(NAME rotation_camera_bundle.real_photo_pipeline COMMAND panorama_rotation_camera_pipeline_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/data/real/astronaut.png" "${CMAKE_CURRENT_BINARY_DIR}/camera-bundle-photo-pipeline")
add_test(NAME rotation_camera_bundle.real_photo_spatial COMMAND panorama_rotation_camera_pipeline_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/data/real/astronaut.png" "${CMAKE_CURRENT_BINARY_DIR}/camera-spatial-photo-pipeline" --spatial-gradient)
add_test(NAME rotation_camera_bundle.real_photo_division COMMAND panorama_rotation_camera_pipeline_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/data/real/astronaut.png" "${CMAKE_CURRENT_BINARY_DIR}/camera-division-photo-pipeline" --division)
add_test(NAME rotation_camera_selection.real_photo_automatic COMMAND panorama_rotation_camera_pipeline_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/data/real/astronaut.png" "${CMAKE_CURRENT_BINARY_DIR}/camera-automatic-photo-pipeline" --division --auto-family)
add_test(NAME rotation_camera.real_photo_zoom COMMAND panorama_verify_rotation_camera_images --test-controlled
    "${CMAKE_CURRENT_SOURCE_DIR}/data/real/astronaut.png" "${CMAKE_CURRENT_BINARY_DIR}/camera-photo-controls")
add_test(NAME rotation_camera.real_photo_antipodal COMMAND panorama_verify_rotation_camera_images --test-controlled
    "${CMAKE_CURRENT_SOURCE_DIR}/data/real/astronaut.png" "${CMAKE_CURRENT_BINARY_DIR}/camera-photo-controls" --mirror)
