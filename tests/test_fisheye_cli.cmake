cmake_minimum_required(VERSION 3.24)

# Run the actual executable in a fresh directory, even when two builds test concurrently.
string(RANDOM LENGTH 16 run)
set(root "${CMAKE_CURRENT_BINARY_DIR}/fisheye-cli-${run}")
file(MAKE_DIRECTORY "${root}")

execute_process(COMMAND "${CLI}" --help WORKING_DIRECTORY "${root}"
    RESULT_VARIABLE code OUTPUT_VARIABLE help)
if(NOT code STREQUAL "0" OR NOT help MATCHES "Usage: panorama_fisheye" OR
   NOT help MATCHES "--experiment-source-repair" OR NOT help MATCHES "--experiment-device-aperture")
    message(FATAL_ERROR "Incomplete fisheye usage: ${help}")
endif()

function(reject name option)
    set(dir "${root}/invalid/${name}")
    file(MAKE_DIRECTORY "${dir}")
    if(ARGC EQUAL 2)
        execute_process(COMMAND "${CLI}" --export "${option}" WORKING_DIRECTORY "${dir}"
            RESULT_VARIABLE code ERROR_VARIABLE error)
    else()
        # Quote the value explicitly so an empty string reaches argv.
        list(POP_FRONT ARGN value)
        execute_process(COMMAND "${CLI}" --export "${option}" "${value}" ${ARGN} WORKING_DIRECTORY "${dir}"
            RESULT_VARIABLE code ERROR_VARIABLE error)
    endif()
    file(GLOB children RELATIVE "${dir}" "${dir}/*")
    # Reject generic usage in place of a diagnosis of the offending argument.
    if(NOT code STREQUAL "2" OR NOT children STREQUAL "" OR
       NOT error MATCHES "${option}" OR error MATCHES "^panorama_fisheye: Usage:")
        message(SEND_ERROR "${name}: exit ${code}, created [${children}], stderr: ${error}")
    endif()
endfunction()

reject(boundary-without-coupling --experiment-boundary-seams expected missing.jpg)
reject(geometry-without-horizon --experiment-floor-seam-geometry --experiment-full-bearing-review
       --experiment-opencv-sift expected missing.jpg)
reject(packed-recovery --experiment-floor-seam-recovery --experiment-dual-fisheye expected missing.jpg)
reject(typo --sphere-wdith 1024 expected missing.jpg)
reject(unknown --unknown expected missing.jpg)
reject(short -x expected missing.jpg)
reject(invalid-width --sphere-width 1024px expected missing.jpg)
foreach(option IN ITEMS --sphere-width --experiment-device-aperture)
    reject(missing${option} ${option})
    reject(empty${option} ${option} "" expected missing.jpg)
    reject(before-flag${option} ${option} --sphere-width 1024 expected missing.jpg)
    reject(before-end${option} ${option} -- expected missing.jpg)
endforeach()

# A single leading dash in a reference path is valid. Bad input still creates the export failure report.
execute_process(COMMAND "${CLI}" --export --experiment-device-aperture -reference failed missing.jpg
    WORKING_DIRECTORY "${root}" RESULT_VARIABLE code ERROR_VARIABLE error)
if(NOT code STREQUAL "2" OR NOT EXISTS "${root}/failed/failure.json")
    message(FATAL_ERROR "Expected input failure after parsing -reference: ${error}")
endif()

# The recovery shortcut enables export and SIFT before the input is opened.
# Neighbourhood matching takes priority over both full-ring and automatic recovery.
function(check_failure name key expected)
    execute_process(COMMAND "${CLI}" ${ARGN} "${name}" missing.jpg
        WORKING_DIRECTORY "${root}/invalid" RESULT_VARIABLE code ERROR_VARIABLE error)
    set(dir "${root}/invalid/${name}")
    if(NOT code STREQUAL "2" OR EXISTS "${dir}/result" OR NOT EXISTS "${dir}/failure.json")
        message(FATAL_ERROR "${name}: expected a failed export, got ${code}: ${error}")
    endif()
    file(READ "${dir}/failure.json" failure)
    string(JSON status GET "${failure}" status)
    string(JSON value GET "${failure}" "${key}")
    if(NOT status STREQUAL "no_verified_export" OR NOT value STREQUAL expected)
        message(FATAL_ERROR "${name}: inconsistent failure report: ${failure}")
    endif()
endfunction()
check_failure(recovery feature_provider opencv_sift --experiment-floor-seam-recovery)
check_failure(overlap overlap_matcher opposing_fisheye_angular_neighbourhood --export
    --experiment-dual-fisheye --experiment-dual-optical-centres
    --experiment-dual-neighbourhood-sift --experiment-dual-overlap-sift)

execute_process(COMMAND "${FIXTURE}" --inputs WORKING_DIRECTORY "${root}" COMMAND_ERROR_IS_FATAL ANY)

function(export_pair output)
    execute_process(COMMAND "${CLI}" --export --sphere-width 1024 ${ARGN} WORKING_DIRECTORY "${root}"
        RESULT_VARIABLE code OUTPUT_VARIABLE log ERROR_VARIABLE error)
    file(GLOB children RELATIVE "${root}" "${root}/*")
    if(NOT code STREQUAL "0" OR NOT EXISTS "${root}/${output}/result/panorama.png")
        message(FATAL_ERROR "${output}: exit ${code}, contents [${children}]\n${log}\n${error}")
    endif()
    file(READ "${root}/${output}/result/status.json" status)
    string(JSON width GET "${status}" width)
    string(JSON views GET "${status}" located_views)
    if(NOT width EQUAL 1024 OR NOT views EQUAL 2)
        message(FATAL_ERROR "Unexpected export for ${output}: ${status}")
    endif()
    file(READ "${root}/${output}/result/export-report.json" report)
    foreach(key IN ITEMS status width height opaque_pixels partial_pixels transparent_pixels)
        string(JSON basis GET "${status}" "${key}")
        string(JSON selected GET "${report}" "${key}")
        if(NOT basis STREQUAL selected)
            message(FATAL_ERROR "${output}: inconsistent ${key}: ${report}")
        endif()
    endforeach()
    string(JSON image GET "${report}" image)
    string(JSON floor GET "${report}" floor_mode)
    if(NOT image STREQUAL "panorama.png" OR NOT floor STREQUAL "no_insert")
        message(FATAL_ERROR "${output}: unexpected image or floor selection: ${report}")
    endif()
endfunction()

export_pair(expected expected --inputs/a.png --inputs/b.png)
export_pair(--output -- --output --inputs)
file(GLOB children RELATIVE "${root}" "${root}/*")
if(NOT children STREQUAL "--inputs;--output;expected;failed;invalid")
    message(FATAL_ERROR "Unexpected files after export: ${children}")
endif()
foreach(name IN ITEMS panorama.png coverage.png export-coverage.png export-review.png source-map.png status.json export-report.json)
    file(SHA256 "${root}/expected/result/${name}" normal)
    file(SHA256 "${root}/--output/result/${name}" escaped)
    if(NOT normal STREQUAL escaped)
        message(FATAL_ERROR "End of options changed ${name}")
    endif()
endforeach()
file(REMOVE_RECURSE "${root}")
