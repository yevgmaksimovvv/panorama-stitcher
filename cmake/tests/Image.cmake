add_executable(panorama_tests tests/test_core.cpp)
target_link_libraries(panorama_tests PRIVATE panorama_codecs)
foreach(test_name IN ITEMS image grayscale borders correlation gaussian sobel laplacian invalid io)
    add_test(NAME "core.${test_name}" COMMAND panorama_tests "${test_name}")
endforeach()
foreach(photo IN ITEMS astronaut camera coffee)
    add_test(NAME "real.${photo}" COMMAND panorama_step01
        "${CMAKE_CURRENT_SOURCE_DIR}/data/real/${photo}.png"
        "${CMAKE_CURRENT_BINARY_DIR}/test-artifacts/${photo}" --sigma 1.6)
endforeach()

# Parse fixture metadata at configure time; the C++ verifier hashes files at runtime.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS data/real/manifest.json)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/data/real/manifest.json" FIXTURE_MANIFEST)
string(JSON fixture_count LENGTH "${FIXTURE_MANIFEST}" images)
set(FIXTURE_ENTRIES "")
math(EXPR fixture_last "${fixture_count} - 1")
foreach(index RANGE 0 ${fixture_last})
    string(JSON fixture_name GET "${FIXTURE_MANIFEST}" images ${index} file)
    string(JSON fixture_hash GET "${FIXTURE_MANIFEST}" images ${index} sha256)
    if(fixture_name STREQUAL "coffee.png")
        set(PANORAMA_COFFEE_SHA "${fixture_hash}")
    endif()
    string(APPEND FIXTURE_ENTRIES "    Fixture{\"${fixture_name}\", \"${fixture_hash}\"},\n")
endforeach()
configure_file(tests/fixtures.hpp.in generated/fixtures.hpp @ONLY)

add_executable(panorama_photometry_tests tests/test_photometry.cpp)
target_link_libraries(panorama_photometry_tests PRIVATE panorama_codecs panorama_reference panorama_sha256)
target_compile_definitions(panorama_photometry_tests PRIVATE
    PANORAMA_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}" PANORAMA_COFFEE_SHA="${PANORAMA_COFFEE_SHA}")
foreach(test_name IN ITEMS direct reversed ordinary boundary offset quantiles refusal uncertainty channel_eligibility local_shape)
    add_test(NAME "photometry.${test_name}" COMMAND panorama_photometry_tests "${test_name}")
endforeach()
add_executable(panorama_radiometric_relation_tests experiments/radiometry/test_affine.cpp)
target_link_libraries(panorama_radiometric_relation_tests PRIVATE panorama_core)
add_test(NAME photometry.affine COMMAND panorama_radiometric_relation_tests)
add_executable(panorama_radiometric_photo_tests experiments/radiometry/test_real.cpp)
target_link_libraries(panorama_radiometric_photo_tests PRIVATE panorama_codecs panorama_reference panorama_sha256)
target_compile_definitions(panorama_radiometric_photo_tests PRIVATE RADIOMETRY_COFFEE_SHA="${PANORAMA_COFFEE_SHA}")
add_test(NAME photometry.relation_real_photo COMMAND panorama_radiometric_photo_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/data/real/coffee.png" "${CMAKE_CURRENT_BINARY_DIR}/radiometric-fit-evidence")
add_executable(panorama_verify_photometry tests/verify_photometry.cpp)
target_link_libraries(panorama_verify_photometry PRIVATE panorama_stitch_app panorama_test_evidence panorama_reference panorama_sha256)
target_compile_definitions(panorama_verify_photometry PRIVATE PANORAMA_COFFEE_SHA="${PANORAMA_COFFEE_SHA}")
add_test(NAME photometry.reference.integration COMMAND panorama_verify_photometry
    "${CMAKE_CURRENT_SOURCE_DIR}/data/real/coffee.png" "${CMAKE_CURRENT_BINARY_DIR}/photometry-evidence")
set_tests_properties(photometry.reference.integration PROPERTIES TIMEOUT 1800)

add_executable(panorama_verify_step01 tests/verify_step01.cpp)
target_include_directories(panorama_verify_step01 PRIVATE src "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_include_directories(panorama_verify_step01 SYSTEM PRIVATE third_party/stb)
target_link_libraries(panorama_verify_step01 PRIVATE panorama_step01_app panorama_test_evidence panorama_reference panorama_sha256)
target_compile_definitions(panorama_verify_step01 PRIVATE
    PANORAMA_VERIFIER_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
add_test(NAME reference.self COMMAND panorama_verify_step01 --self-test)
add_test(NAME reference.real_images COMMAND panorama_verify_step01
    --data "${CMAKE_CURRENT_SOURCE_DIR}/data/real"
    --output "${CMAKE_CURRENT_BINARY_DIR}/reference-evidence")
add_test(NAME cli.validation COMMAND panorama_verify_step01
    --io-test --data "${CMAKE_CURRENT_SOURCE_DIR}/data/real"
    --output "${CMAKE_CURRENT_BINARY_DIR}/cli-evidence")
set_tests_properties(reference.real_images PROPERTIES TIMEOUT 180)

add_executable(panorama_quality_tests tests/test_quality.cpp)
target_include_directories(panorama_quality_tests PRIVATE src)
target_link_libraries(panorama_quality_tests PRIVATE panorama_step02_app panorama_reference)
foreach(test_name IN ITEMS constant exposure windows validity invalid oracle cli)
    add_test(NAME "quality.${test_name}" COMMAND panorama_quality_tests "${test_name}")
endforeach()
foreach(photo IN ITEMS astronaut camera coffee)
    add_test(NAME "quality.real.${photo}" COMMAND panorama_step02
        "${CMAKE_CURRENT_SOURCE_DIR}/data/real/${photo}.png"
        "${CMAKE_CURRENT_BINARY_DIR}/quality-smoke/${photo}")
endforeach()
add_executable(panorama_verify_step02 tests/verify_quality.cpp)
target_include_directories(panorama_verify_step02 PRIVATE src "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(panorama_verify_step02 PRIVATE panorama_step02_app panorama_test_evidence panorama_reference panorama_sha256)
add_test(NAME quality.reference.real_images COMMAND panorama_verify_step02
    --data "${CMAKE_CURRENT_SOURCE_DIR}/data/real"
    --output "${CMAKE_CURRENT_BINARY_DIR}/quality-evidence")
set_tests_properties(quality.reference.real_images PROPERTIES TIMEOUT 300)

add_executable(panorama_harris_tests tests/test_harris.cpp)
target_include_directories(panorama_harris_tests PRIVATE src)
target_link_libraries(panorama_harris_tests PRIVATE panorama_step03_app panorama_reference)
foreach(test_name IN ITEMS constant edge corners translation nms ties oracle invalid cli)
    add_test(NAME "harris.${test_name}" COMMAND panorama_harris_tests "${test_name}")
endforeach()
foreach(photo IN ITEMS astronaut camera coffee)
    add_test(NAME "harris.real.${photo}" COMMAND panorama_step03
        "${CMAKE_CURRENT_SOURCE_DIR}/data/real/${photo}.png"
        "${CMAKE_CURRENT_BINARY_DIR}/harris-smoke/${photo}")
endforeach()
add_executable(panorama_verify_step03 tests/verify_harris.cpp)
target_include_directories(panorama_verify_step03 PRIVATE src "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(panorama_verify_step03 PRIVATE panorama_step03_app panorama_test_evidence panorama_reference panorama_sha256)
target_compile_definitions(panorama_verify_step03 PRIVATE
    PANORAMA_VERIFIER_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    PANORAMA_VERIFIER_BUILD="$<CONFIG>")
add_test(NAME harris.reference.real_images COMMAND panorama_verify_step03
    --data "${CMAKE_CURRENT_SOURCE_DIR}/data/real"
    --output "${CMAKE_CURRENT_BINARY_DIR}/harris-evidence")
set_tests_properties(harris.reference.real_images PROPERTIES TIMEOUT 600)
add_executable(panorama_matching_tests tests/test_matching.cpp)
target_include_directories(panorama_matching_tests PRIVATE src)
target_link_libraries(panorama_matching_tests PRIVATE panorama_step04_app panorama_reference panorama_test_pairs)
foreach(test_name IN ITEMS normalization affine borders ratio mutual ambiguity invalid oracle diagnostics cli)
    add_test(NAME "matching.${test_name}" COMMAND panorama_matching_tests "${test_name}")
endforeach()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS data/pairs/manifest.json)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/manifest.json" PAIR_MANIFEST)
string(JSON pair_count LENGTH "${PAIR_MANIFEST}" pairs)
math(EXPR pair_last "${pair_count}-1")
set(PAIR_ENTRIES "")
foreach(index RANGE 0 ${pair_last})
    foreach(field IN ITEMS id left right homography left_sha256 right_sha256 homography_sha256)
        string(JSON pair_${field} GET "${PAIR_MANIFEST}" pairs ${index} ${field})
    endforeach()
    string(APPEND PAIR_ENTRIES "    PairFixture{\"${pair_id}\",\"${pair_left}\",\"${pair_right}\",\"${pair_homography}\",\"${pair_left_sha256}\",\"${pair_right_sha256}\",\"${pair_homography_sha256}\"},\n")
endforeach()
configure_file(tests/pair_fixtures.hpp.in generated/pair_fixtures.hpp @ONLY)
add_executable(panorama_verify_step04 tests/verify_matching.cpp)
target_include_directories(panorama_verify_step04 PRIVATE src "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(panorama_verify_step04 PRIVATE panorama_step04_app panorama_test_evidence panorama_reference panorama_sha256 panorama_test_pairs)
target_compile_definitions(panorama_verify_step04 PRIVATE
    PANORAMA_VERIFIER_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    PANORAMA_VERIFIER_BUILD="$<CONFIG>")
add_test(NAME matching.reference.controlled COMMAND panorama_verify_step04
    --data "${CMAKE_CURRENT_SOURCE_DIR}/data/real" --output "${CMAKE_CURRENT_BINARY_DIR}/matching-controlled")
set_tests_properties(matching.reference.controlled PROPERTIES TIMEOUT 600)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local/graf/img1.ppm" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local/leuven/img2.ppm")
    add_test(NAME matching.reference.real_pairs COMMAND panorama_verify_step04 --only-real
        --pairs "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local" --output "${CMAKE_CURRENT_BINARY_DIR}/matching-real")
    set_tests_properties(matching.reference.real_pairs PROPERTIES TIMEOUT 600)
else()
    message(STATUS "Oxford/VGG local images missing: real-pair test NOT REGISTERED; see docs/step-04.md")
endif()
add_executable(panorama_verify_oriented tests/verify_oriented.cpp)
target_include_directories(panorama_verify_oriented PRIVATE src "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(panorama_verify_oriented PRIVATE panorama_step04_app panorama_oriented_app panorama_test_evidence panorama_reference panorama_sha256 panorama_test_pairs)
target_compile_definitions(panorama_verify_oriented PRIVATE
    PANORAMA_VERIFIER_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    PANORAMA_VERIFIER_BUILD="$<CONFIG>" PANORAMA_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
add_test(NAME oriented.reference.controlled COMMAND panorama_verify_oriented
    --data "${CMAKE_CURRENT_SOURCE_DIR}/data/real" --output "${CMAKE_CURRENT_BINARY_DIR}/oriented-controlled")
set_tests_properties(oriented.reference.controlled PROPERTIES TIMEOUT 900)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local/graf/img4.ppm" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local/leuven/img2.ppm")
    add_test(NAME oriented.reference.real_pairs COMMAND panorama_verify_oriented --only-real
        --pairs "${CMAKE_CURRENT_SOURCE_DIR}/data/pairs/local" --output "${CMAKE_CURRENT_BINARY_DIR}/oriented-real")
    set_tests_properties(oriented.reference.real_pairs PROPERTIES TIMEOUT 900)
endif()
add_executable(panorama_oriented_tests tests/test_oriented.cpp)
target_include_directories(panorama_oriented_tests PRIVATE src)
target_link_libraries(panorama_oriented_tests PRIVATE panorama_oriented_app panorama_reference panorama_test_pairs)
foreach(test_name IN ITEMS pyramid orientation rotation grouping oracle extraction invalid cli repeatability)
    add_test(NAME "oriented.${test_name}" COMMAND panorama_oriented_tests "${test_name}")
endforeach()
