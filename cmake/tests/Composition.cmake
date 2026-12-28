add_executable(panorama_verify_guided_refinement tests/verify_guided_refinement.cpp)
target_link_libraries(panorama_verify_guided_refinement PRIVATE panorama_codecs panorama_visuals panorama_reference panorama_sha256)
target_compile_definitions(panorama_verify_guided_refinement PRIVATE GUIDED_COFFEE_SHA="${PANORAMA_COFFEE_SHA}")
add_test(NAME alignment.guided_extent_real_photo COMMAND panorama_verify_guided_refinement
    "${CMAKE_CURRENT_SOURCE_DIR}/data/real/coffee.png" "${CMAKE_CURRENT_BINARY_DIR}/guided-extent-control")
add_test(NAME alignment.guided_fractional_real_photo COMMAND panorama_verify_guided_refinement
    "${CMAKE_CURRENT_SOURCE_DIR}/data/real/coffee.png" "${CMAKE_CURRENT_BINARY_DIR}/guided-fractional-control" --fractional)
add_executable(panorama_verify_alignment tests/verify_alignment.cpp)
target_link_libraries(panorama_verify_alignment PRIVATE panorama_alignment_app panorama_test_evidence panorama_reference panorama_sha256 panorama_test_pairs)
target_include_directories(panorama_verify_alignment PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_compile_definitions(panorama_verify_alignment PRIVATE
    PANORAMA_VERIFIER_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    PANORAMA_VERIFIER_BUILD="$<CONFIG>" PANORAMA_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME alignment.reference.controlled COMMAND panorama_verify_alignment
    --data "${CMAKE_CURRENT_SOURCE_DIR}/data/real" --output "${CMAKE_CURRENT_BINARY_DIR}/alignment-controlled")
set_tests_properties(alignment.reference.controlled PROPERTIES TIMEOUT 1800)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local/graf/img4.ppm" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local/leuven/img2.ppm")
    add_test(NAME alignment.reference.real_pairs COMMAND panorama_verify_alignment --only-real
        --pairs "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local" --output "${CMAKE_CURRENT_BINARY_DIR}/alignment-real")
    set_tests_properties(alignment.reference.real_pairs PROPERTIES TIMEOUT 1800)
endif()
add_executable(panorama_composition_tests tests/test_composition.cpp)
target_link_libraries(panorama_composition_tests PRIVATE panorama_stitch_app panorama_reference panorama_test_pairs)
target_include_directories(panorama_composition_tests SYSTEM PRIVATE third_party/stb)
panorama_cases(composition panorama_composition_tests
    cut identity union exposure occlusion invalid foreground alpha cli highlights)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS data/pairs/composition-manifest.json)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/composition-manifest.json" COMPOSITION_MANIFEST)
foreach(field IN ITEMS id left right homography left_sha256 right_sha256 homography_sha256)
    string(JSON composition_${field} GET "${COMPOSITION_MANIFEST}" pair ${field})
endforeach()
configure_file(tests/composition_fixture.hpp.in generated/composition_fixture.hpp @ONLY)
add_executable(panorama_verify_composition tests/verify_composition.cpp)
target_link_libraries(panorama_verify_composition PRIVATE panorama_stitch_app panorama_test_evidence panorama_reference panorama_sha256 panorama_test_pairs)
target_include_directories(panorama_verify_composition PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_include_directories(panorama_verify_composition SYSTEM PRIVATE third_party/stb)
target_compile_definitions(panorama_verify_composition PRIVATE
    PANORAMA_VERIFIER_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    PANORAMA_VERIFIER_BUILD="$<CONFIG>" PANORAMA_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME composition.reference.controlled COMMAND panorama_verify_composition
    --data "${CMAKE_CURRENT_SOURCE_DIR}/data/real" --output "${CMAKE_CURRENT_BINARY_DIR}/composition-controlled")
set_tests_properties(composition.reference.controlled PROPERTIES TIMEOUT 1800)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local/graf/img4.ppm" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local/leuven/img2.ppm")
    add_test(NAME composition.reference.real_pairs COMMAND panorama_verify_composition --only-real
        --pairs "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local" --output "${CMAKE_CURRENT_BINARY_DIR}/composition-real")
    set_tests_properties(composition.reference.real_pairs PROPERTIES TIMEOUT 1800)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local/wall/img1.ppm" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local/wall/img2.ppm")
    add_test(NAME composition.reference.new_scene COMMAND panorama_verify_composition --only-new
        --pairs "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local" --output "${CMAKE_CURRENT_BINARY_DIR}/composition-new-scene")
    set_tests_properties(composition.reference.new_scene PROPERTIES TIMEOUT 1800)
else()
    message(STATUS "Additional wall scene missing: composition.reference.new_scene NOT REGISTERED")
endif()
add_executable(panorama_region_tests tests/test_regions.cpp)
target_link_libraries(panorama_region_tests PRIVATE panorama_codecs panorama_reference)
panorama_cases(regions panorama_region_tests chains canny rings segmentation association groupcut composition invalid)
add_executable(panorama_verify_regions tests/verify_regions.cpp)
target_link_libraries(panorama_verify_regions PRIVATE panorama_stitch_app panorama_test_evidence panorama_reference panorama_sha256 panorama_test_pairs)
target_compile_definitions(panorama_verify_regions PRIVATE
    PANORAMA_VERIFIER_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    PANORAMA_VERIFIER_BUILD="$<CONFIG>" PANORAMA_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local/graf/img4.ppm" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local/wall/img2.ppm" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local/leuven/img2.ppm")
    add_test(NAME regions.reference.real_pairs COMMAND panorama_verify_regions
        "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local" "${CMAKE_CURRENT_BINARY_DIR}/regions-evidence")
    set_tests_properties(regions.reference.real_pairs PROPERTIES TIMEOUT 1800)
endif()
add_executable(panorama_object_tests tests/test_objects.cpp)
target_link_libraries(panorama_object_tests PRIVATE panorama_codecs panorama_object_dataset)
panorama_cases(objects panorama_object_tests descriptor gradient learning boxes io proposals mask)
add_executable(panorama_verify_objects tests/verify_objects.cpp)
target_link_libraries(panorama_verify_objects PRIVATE panorama_codecs panorama_object_dataset panorama_object_metrics panorama_sha256)
add_test(NAME objects.metrics COMMAND panorama_verify_objects --self-test)
add_executable(panorama_reliability_tests tests/test_reliability.cpp)
target_link_libraries(panorama_reliability_tests PRIVATE panorama_codecs panorama_reference)
panorama_cases(reliability panorama_reliability_tests
    gates spatial empty degradation conflict bootstrap repeatability render invalid)
add_executable(panorama_verify_reliability tests/verify_reliability.cpp)
target_link_libraries(panorama_verify_reliability PRIVATE panorama_alignment_app panorama_test_evidence panorama_reference panorama_sha256 panorama_test_pairs)
target_include_directories(panorama_verify_reliability PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_compile_definitions(panorama_verify_reliability PRIVATE
    PANORAMA_VERIFIER_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    PANORAMA_VERIFIER_BUILD="$<CONFIG>" PANORAMA_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local/wall/img2.ppm" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local/graf/img4.ppm" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local/leuven/img2.ppm")
    add_test(NAME reliability.reference.real_pairs COMMAND panorama_verify_reliability
        "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local" "${CMAKE_CURRENT_BINARY_DIR}/reliability-evidence")
    set_tests_properties(reliability.reference.real_pairs PROPERTIES TIMEOUT 1800)
endif()
add_executable(panorama_source_quality_tests tests/test_source_quality.cpp)
target_link_libraries(panorama_source_quality_tests PRIVATE panorama_codecs panorama_reference)
target_compile_definitions(panorama_source_quality_tests PRIVATE PANORAMA_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
panorama_cases(source_quality panorama_source_quality_tests
    noise structure canonical_window holes composition invalid oracle comparison displacement render mapped_clipping
    integration)
add_executable(panorama_verify_source_quality tests/verify_source_quality.cpp)
target_link_libraries(panorama_verify_source_quality PRIVATE panorama_stitch_app panorama_test_evidence panorama_reference panorama_sha256 panorama_test_pairs)
target_include_directories(panorama_verify_source_quality PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_compile_definitions(panorama_verify_source_quality PRIVATE PANORAMA_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME source_quality.reference.controlled COMMAND panorama_verify_source_quality
    "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local" "${CMAKE_CURRENT_BINARY_DIR}/source-quality-controlled" --controlled)
set_tests_properties(source_quality.reference.controlled PROPERTIES TIMEOUT 1800)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local/wall/img2.ppm" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local/graf/img4.ppm" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local/leuven/img2.ppm")
    add_test(NAME source_quality.reference.real_pairs COMMAND panorama_verify_source_quality
        "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local" "${CMAKE_CURRENT_BINARY_DIR}/source-quality-evidence")
    set_tests_properties(source_quality.reference.real_pairs PROPERTIES TIMEOUT 1800)
endif()
add_executable(panorama_ranked_geometry_tests tests/test_ranked_geometry.cpp)
target_link_libraries(panorama_ranked_geometry_tests PRIVATE panorama_core)
panorama_cases(ranked_geometry panorama_ranked_geometry_tests ranked adversarial tied budget exhaustive invalid)
add_executable(panorama_adaptive_alignment_tests tests/test_adaptive_alignment.cpp)
target_link_libraries(panorama_adaptive_alignment_tests PRIVATE panorama_core)
panorama_cases(adaptive_alignment panorama_adaptive_alignment_tests
    ambiguous duplicate retained image_policy cumulative quality refusal budget)
add_executable(panorama_verify_adaptive tests/verify_adaptive_alignment.cpp)
target_link_libraries(panorama_verify_adaptive PRIVATE panorama_stitch_app panorama_test_evidence panorama_reference panorama_sha256 panorama_test_pairs)
target_include_directories(panorama_verify_adaptive PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_compile_definitions(panorama_verify_adaptive PRIVATE PANORAMA_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME adaptive_alignment.reference.controlled COMMAND panorama_verify_adaptive
    "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local" "${CMAKE_CURRENT_BINARY_DIR}/adaptive-controlled" --controlled)
set_tests_properties(adaptive_alignment.reference.controlled PROPERTIES TIMEOUT 3600)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local/wall/img2.ppm" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local/graf/img4.ppm" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local/leuven/img2.ppm")
    add_test(NAME adaptive_alignment.reference.real_pairs COMMAND panorama_verify_adaptive
        "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local" "${CMAKE_CURRENT_BINARY_DIR}/adaptive-evidence")
    set_tests_properties(adaptive_alignment.reference.real_pairs PROPERTIES TIMEOUT 3600)
endif()
