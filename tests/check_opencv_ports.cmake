cmake_minimum_required(VERSION 3.24)

# Work on a private copy so a negative test never edits the checked-in ports.
set(vendor "${CMAKE_CURRENT_LIST_DIR}/../third_party")
string(RANDOM LENGTH 12 suffix)
set(copy "${CMAKE_CURRENT_BINARY_DIR}/opencv-check-${suffix}")
file(COPY "${vendor}/verify_opencv.cmake" "${vendor}/opencv-blending" "${vendor}/opencv-exposure"
          "${vendor}/opencv-features" "${vendor}/opencv-seams" DESTINATION "${copy}")
execute_process(COMMAND "${CMAKE_COMMAND}" -P "${copy}/verify_opencv.cmake"
    COMMAND_ERROR_IS_FATAL ANY)
file(APPEND "${copy}/opencv-features/sift.cpp" "\n// Test edit\n")
execute_process(COMMAND "${CMAKE_COMMAND}" -P "${copy}/verify_opencv.cmake"
    RESULT_VARIABLE status ERROR_VARIABLE error)
file(REMOVE_RECURSE "${copy}")
if(status EQUAL 0 OR NOT error MATCHES "SHA-256 mismatch" OR NOT error MATCHES "sift.cpp")
    message(FATAL_ERROR "Expected a SHA-256 mismatch for the edited sift.cpp copy. Got: ${error}")
endif()
