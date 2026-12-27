add_executable(panorama_evidence_space tests/check_evidence_space.cpp)
target_compile_features(panorama_evidence_space PRIVATE cxx_std_20)
add_test(NAME environment.evidence_space.selftest COMMAND panorama_evidence_space --self-test)
add_test(NAME environment.evidence_space COMMAND panorama_evidence_space
    "${CMAKE_CURRENT_BINARY_DIR}" "${PANORAMA_EVIDENCE_MIN_FREE_BYTES}")
set_tests_properties(environment.evidence_space PROPERTIES FIXTURES_SETUP panorama_evidence_disk LABELS environment)
