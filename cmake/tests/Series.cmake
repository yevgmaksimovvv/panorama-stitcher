add_executable(panorama_series_graph_tests tests/test_series_graph.cpp)
add_executable(panorama_series_canvas_tests tests/test_series_canvas.cpp)
target_link_libraries(panorama_series_canvas_tests PRIVATE panorama_core)
panorama_cases(series_canvas panorama_series_canvas_tests translation holes gauge interpolation perspective invalid)
add_executable(panorama_series_pipeline_tests tests/test_series_pipeline.cpp)
add_executable(panorama_series_cli_tests tests/test_series_cli.cpp)
target_link_libraries(panorama_series_cli_tests PRIVATE panorama_series_app)
add_test(NAME series_pipeline.cli COMMAND panorama_series_cli_tests "${CMAKE_CURRENT_BINARY_DIR}/series-cli-contract")
add_executable(panorama_series_mesh_pipeline_tests tests/test_series_mesh_pipeline.cpp)
target_include_directories(panorama_series_mesh_pipeline_tests PRIVATE tests)
target_link_libraries(panorama_series_mesh_pipeline_tests PRIVATE panorama_series_app)
add_test(NAME series_pipeline.native_mesh_real_crops COMMAND panorama_series_mesh_pipeline_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/data/real/camera.png" "${CMAKE_CURRENT_BINARY_DIR}/native-mesh-real-crops")
add_test(NAME series_pipeline.projective_area_real_crops COMMAND panorama_series_mesh_pipeline_tests --area
    "${CMAKE_CURRENT_SOURCE_DIR}/data/real/camera.png" "${CMAKE_CURRENT_BINARY_DIR}/projective-area-real-crops")
add_executable(panorama_mixed_quality_pipeline_tests tests/test_mixed_quality_pipeline.cpp)
target_include_directories(panorama_mixed_quality_pipeline_tests SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb")
target_link_libraries(panorama_mixed_quality_pipeline_tests PRIVATE panorama_series_app panorama_native_render_io panorama_series_colour_io panorama_series_composition_io)
add_executable(panorama_evaluate_published_geometry tests/evaluate_published_geometry.cpp)
target_link_libraries(panorama_evaluate_published_geometry PRIVATE panorama_codecs panorama_test_pairs)
add_test(NAME native_geometry.published_evaluator_self_test COMMAND panorama_evaluate_published_geometry --self-test)
foreach(photo IN ITEMS camera astronaut)
    add_test(NAME "series_pipeline.mixed_quality_${photo}" COMMAND panorama_mixed_quality_pipeline_tests
        "${CMAKE_CURRENT_SOURCE_DIR}/data/real/${photo}.png" "${CMAKE_CURRENT_BINARY_DIR}/mixed-quality-${photo}")
    set_tests_properties("series_pipeline.mixed_quality_${photo}" PROPERTIES TIMEOUT 1800)
endforeach()
add_test(NAME series_pipeline.mixed_quality_colour_refusal COMMAND panorama_mixed_quality_pipeline_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/data/real/coffee.png" "${CMAKE_CURRENT_BINARY_DIR}/mixed-quality-colour-refusal"
    --expect-colour-refusal)
set_tests_properties(series_pipeline.mixed_quality_colour_refusal PROPERTIES TIMEOUT 1800)
foreach(photo IN ITEMS camera astronaut coffee)
    add_test(NAME "series_pipeline.mixed_quality_geometry_refusal_${photo}" COMMAND panorama_mixed_quality_pipeline_tests
        "${CMAKE_CURRENT_SOURCE_DIR}/data/real/${photo}.png" "${CMAKE_CURRENT_BINARY_DIR}/mixed-quality-geometry-refusal-${photo}"
        --expect-geometry-refusal)
    set_tests_properties("series_pipeline.mixed_quality_geometry_refusal_${photo}" PROPERTIES TIMEOUT 1800)
endforeach()
add_executable(panorama_colour_holdout_tests tests/test_colour_holdout.cpp)
target_link_libraries(panorama_colour_holdout_tests PRIVATE panorama_series_composition)
foreach(control IN ITEMS consistent contradiction)
    add_test(NAME "series_pipeline.known_geometry_colour_${control}"
        COMMAND panorama_colour_holdout_tests "${control}")
endforeach()
foreach(photo IN ITEMS camera coffee astronaut)
    add_test(NAME "series_composition.jpeg_quality_${photo}" COMMAND panorama_mixed_quality_pipeline_tests
        "${CMAKE_CURRENT_SOURCE_DIR}/data/real/${photo}.png" "${CMAKE_CURRENT_BINARY_DIR}/jpeg-quality-${photo}"
        --quality-only)
endforeach()
target_link_libraries(panorama_series_pipeline_tests PRIVATE panorama_core)
panorama_cases(series_pipeline panorama_series_pipeline_tests resume budget cumulative refused invalid gauge)
add_executable(panorama_series_direct_tests tests/test_series_direct.cpp)
target_link_libraries(panorama_series_direct_tests PRIVATE panorama_codecs panorama_reference)
panorama_cases(series_direct panorama_series_direct_tests
    patch_oracle patch_invalid exact convergence luminance_equivalence pyramid_support_graph gradient invalid_budget
    native_budget footprint_convergence gradient_field_convergence gradient_field_gradient)
add_test(NAME series_direct.pyramid_real_camera COMMAND panorama_series_direct_tests pyramid_real
    "${CMAKE_CURRENT_SOURCE_DIR}/data/real/camera.png")
foreach(photo IN ITEMS coffee astronaut)
    add_test(NAME "series_direct.pyramid_real_${photo}" COMMAND panorama_series_direct_tests pyramid_real
        "${CMAKE_CURRENT_SOURCE_DIR}/data/real/${photo}.png")
endforeach()
add_executable(panorama_direct_footprint_tests tests/test_direct_footprint.cpp)
add_executable(panorama_gradient_patch_tests tests/test_gradient_patch.cpp)
target_link_libraries(panorama_gradient_patch_tests PRIVATE panorama_core)
panorama_cases(gradient_patch panorama_gradient_patch_tests identity jacobian flat_and_contrast invalid)
target_link_libraries(panorama_direct_footprint_tests PRIVATE panorama_core)
panorama_cases(direct_footprint panorama_direct_footprint_tests identity jacobian invalid)
add_executable(panorama_series_update_tests tests/test_series_update_guard.cpp)
target_link_libraries(panorama_series_update_tests PRIVATE panorama_core)
panorama_cases(series_update panorama_series_update_tests
    positive no_gain local_image quantiles coverage raw_support footprints directions invalid images nonlinear
    mapped_patch)
add_executable(panorama_series_refinement_tests tests/test_series_refinement.cpp)
target_link_libraries(panorama_series_refinement_tests PRIVATE panorama_core panorama_reference)
panorama_cases(series_refinement panorama_series_refinement_tests
    exact convergence robust oracle projective_oracle invalid budget image_centres image_bounds grid_matching
    grid_unknown)
target_link_libraries(panorama_series_graph_tests PRIVATE panorama_core)
panorama_cases(series_graph panorama_series_graph_tests
    consistent wrong_edge ambiguous disconnected tree_only budget images invalid)
add_executable(panorama_verify_series_pipeline tests/verify_series_pipeline.cpp)
target_link_libraries(panorama_verify_series_pipeline PRIVATE panorama_series_app panorama_reference panorama_sha256 panorama_test_pairs)
target_include_directories(panorama_verify_series_pipeline PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_compile_definitions(panorama_verify_series_pipeline PRIVATE SERIES_PIPELINE_COFFEE_SHA="${PANORAMA_COFFEE_SHA}")
add_test(NAME series_pipeline.reference.controlled COMMAND panorama_verify_series_pipeline
    "${CMAKE_CURRENT_SOURCE_DIR}/data/real" "${CMAKE_CURRENT_BINARY_DIR}/series-pipeline-control")
add_test(NAME series_pipeline.reference.degraded COMMAND panorama_verify_series_pipeline
    "${CMAKE_CURRENT_SOURCE_DIR}/data/real" "${CMAKE_CURRENT_BINARY_DIR}/series-pipeline-degraded" --degraded)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/series/local/graf/img6.ppm")
    add_test(NAME series_pipeline.reference.real_series COMMAND panorama_verify_series_pipeline
        "${CMAKE_CURRENT_SOURCE_DIR}/data/series/local" "${CMAKE_CURRENT_BINARY_DIR}/series-pipeline-real" --graf)
    set_tests_properties(series_pipeline.reference.real_series PROPERTIES TIMEOUT 3600)
endif()
add_executable(panorama_verify_series_update_control tests/verify_series_update_control.cpp)
add_executable(panorama_verify_series_direct_control tests/verify_series_direct_control.cpp)
target_link_libraries(panorama_verify_series_direct_control PRIVATE panorama_test_evidence panorama_codecs panorama_reference panorama_sha256 panorama_test_pairs)
target_compile_definitions(panorama_verify_series_direct_control PRIVATE SERIES_DIRECT_COFFEE_SHA="${PANORAMA_COFFEE_SHA}")
add_test(NAME series_direct.reference.real_photo COMMAND panorama_verify_series_direct_control
    "${CMAKE_CURRENT_SOURCE_DIR}/data/real/coffee.png" "${CMAKE_CURRENT_BINARY_DIR}/series-direct-control")
add_test(NAME series_direct.reference.projective_photo COMMAND panorama_verify_series_direct_control
    "${CMAKE_CURRENT_SOURCE_DIR}/data/real/coffee.png" "${CMAKE_CURRENT_BINARY_DIR}/series-direct-projective-control" --projective)
add_test(NAME series_direct.reference.foreshortened_photo COMMAND panorama_verify_series_direct_control
    "${CMAKE_CURRENT_SOURCE_DIR}/data/real/coffee.png" "${CMAKE_CURRENT_BINARY_DIR}/series-direct-foreshortened-control" --foreshortened)
target_link_libraries(panorama_verify_series_update_control PRIVATE panorama_test_evidence panorama_codecs panorama_reference panorama_sha256)
target_compile_definitions(panorama_verify_series_update_control PRIVATE SERIES_CONTROL_COFFEE_SHA="${PANORAMA_COFFEE_SHA}")
add_test(NAME series_update.real_photo COMMAND panorama_verify_series_update_control
    "${CMAKE_CURRENT_SOURCE_DIR}/data/real/coffee.png" "${CMAKE_CURRENT_BINARY_DIR}/series-update-control")
add_executable(panorama_verify_series_graph tests/verify_series_graph.cpp)
target_link_libraries(panorama_verify_series_graph PRIVATE panorama_test_evidence panorama_codecs panorama_visuals panorama_reference panorama_sha256 panorama_test_pairs)
target_include_directories(panorama_verify_series_graph PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/series/local/graf/img6.ppm")
    add_test(NAME series_graph.reference.real_series COMMAND panorama_verify_series_graph
        "${CMAKE_CURRENT_SOURCE_DIR}/data/series/local" "${CMAKE_CURRENT_BINARY_DIR}/series-graph-evidence")
    set_tests_properties(series_graph.reference.real_series PROPERTIES TIMEOUT 3600)
else()
    message(STATUS "Six-view series data absent: series_graph.reference.real_series is NOT registered")
endif()
