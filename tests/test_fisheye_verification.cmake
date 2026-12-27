cmake_minimum_required(VERSION 3.24)

string(RANDOM LENGTH 16 run)
set(root "${CMAKE_CURRENT_BINARY_DIR}/verify-fisheye-${run}")
file(MAKE_DIRECTORY "${root}")
set(rig "${root}/rig")
set(photos "${root}/input/a.png" "${root}/input/b.png")
execute_process(COMMAND "${FIXTURE}" "${root}/input" COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${REVIEW}" "${rig}" --aperture-seams ${photos} COMMAND_ERROR_IS_FATAL ANY)
set(command "${CLI}" "${rig}" --aperture "${rig}/aperture" --seams "${rig}/aperture/seams")
execute_process(COMMAND ${command} --render-rim-area "${root}/rim" ${photos} COMMAND_ERROR_IS_FATAL ANY)
list(APPEND command --verify-rim-area "${root}/rim" ${photos})
execute_process(COMMAND ${command} OUTPUT_VARIABLE report ERROR_VARIABLE diagnostics COMMAND_ERROR_IS_FATAL ANY)

# The driver reads the same originals, then changes one covered RGB value.
execute_process(COMMAND "${API}" "${root}" OUTPUT_VARIABLE api_report ERROR_VARIABLE api_diagnostics
                COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND ${command} OUTPUT_VARIABLE failed_report ERROR_VARIABLE error RESULT_VARIABLE code)
if(NOT code STREQUAL "1" OR NOT failed_report STREQUAL "" OR
   NOT error STREQUAL "Projected fisheye colour disagrees with the original RGB pixel\n")
    message(FATAL_ERROR "Unexpected response to damaged RGB: exit ${code}, ${failed_report} ${error}")
endif()
if(NOT api_report STREQUAL report OR NOT api_diagnostics STREQUAL "${diagnostics}${error}")
    message(FATAL_ERROR "Direct replay and command reports differ in ${root}")
endif()
file(REMOVE_RECURSE "${root}")
