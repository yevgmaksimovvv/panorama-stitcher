if(TARGET panorama_fisheye)
    set(smoke_source "-DFISHEYE=$<TARGET_FILE:panorama_fisheye>"
        "-DFIXTURE=$<TARGET_FILE:panorama_fisheye_cli_fixture>")
else()
    message(STATUS "OpenCV reference disabled: smoke tests use a synthetic result without panorama_fisheye")
    add_executable(panorama_view_cli_fixture tests/view_cli_fixture.cpp)
    target_link_libraries(panorama_view_cli_fixture PRIVATE panorama_codecs)
    set(smoke_source "-DFIXTURE=$<TARGET_FILE:panorama_view_cli_fixture>")
endif()
# CMake 3.24 scripts cannot return a custom exit code. Only match the
# wrapper's own first line. It captures all output from child processes.
set(smoke_skip "^SKIP spherical_smoke: ")
foreach(stage IN ITEMS cli server browser invalid_browser)
    add_test(NAME spherical_smoke.${stage} COMMAND "${CMAKE_COMMAND}"
        "-DSTAGE=${stage}" "-DCONFIG=$<CONFIG>" "-DSKIP_PATTERN=${smoke_skip}"
        "-DVIEW=$<TARGET_FILE:panorama_view>" ${smoke_source}
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_spherical_smoke.cmake")
endforeach()
set_tests_properties(spherical_smoke.cli PROPERTIES FIXTURES_SETUP spherical_export)
set_tests_properties(spherical_smoke.server spherical_smoke.browser spherical_smoke.invalid_browser
    PROPERTIES FIXTURES_REQUIRED spherical_export SKIP_REGULAR_EXPRESSION "${smoke_skip}")
get_directory_property(panorama_registered_tests TESTS)
foreach(test_name IN LISTS panorama_registered_tests)
    if(test_name MATCHES "\\.reference\\.|(^|\\.)real[_.]" AND NOT test_name MATCHES "^response_curve\\.")
        set_property(TEST "${test_name}" APPEND PROPERTY FIXTURES_REQUIRED panorama_evidence_disk)
    endif()
endforeach()
