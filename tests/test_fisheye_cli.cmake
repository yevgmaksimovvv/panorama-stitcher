cmake_minimum_required(VERSION 3.24)

# Run the actual executable in a fresh directory, even when two builds test concurrently.
string(RANDOM LENGTH 16 run)
set(root "${CMAKE_CURRENT_BINARY_DIR}/fisheye-cli-${run}")
file(MAKE_DIRECTORY "${root}")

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
    # The usage string lists every option. It is not a diagnosis of the offending argument.
    if(NOT code STREQUAL "2" OR NOT children STREQUAL "" OR
       NOT error MATCHES "${option}" OR error MATCHES "^panorama_fisheye: Usage:")
        message(SEND_ERROR "${name}: exit ${code}, created [${children}], stderr: ${error}")
    endif()
endfunction()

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
endfunction()

export_pair(expected expected --inputs/a.png --inputs/b.png)
export_pair(--output -- --output --inputs)
file(GLOB children RELATIVE "${root}" "${root}/*")
if(NOT children STREQUAL "--inputs;--output;expected;failed;invalid")
    message(FATAL_ERROR "Unexpected files after export: ${children}")
endif()
foreach(name IN ITEMS panorama.png coverage.png export-coverage.png source-map.png status.json)
    file(SHA256 "${root}/expected/result/${name}" normal)
    file(SHA256 "${root}/--output/result/${name}" escaped)
    if(NOT normal STREQUAL escaped)
        message(FATAL_ERROR "End of options changed ${name}")
    endif()
endforeach()
file(REMOVE_RECURSE "${root}")
