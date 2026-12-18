# Installs an FFCL build into a scratch prefix, then configures, builds and runs the consumer project next to this
# script against it. Run by ctest (InstallTest) with -P; every input is a -D on the command line.

foreach(variable FFCL_BUILD_DIR FFCL_SCRATCH_DIR FFCL_CONSUMER_DIR FFCL_CXX_COMPILER)
    if(NOT ${variable})
        message(FATAL_ERROR "RunInstallTest.cmake: ${variable} is not set")
    endif()
endforeach()

function(run_step description)
    execute_process(COMMAND ${ARGN} RESULT_VARIABLE result)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "InstallTest: ${description} failed (${result})")
    endif()
endfunction()

set(prefix "${FFCL_SCRATCH_DIR}/prefix")
set(consumer_build "${FFCL_SCRATCH_DIR}/consumer")
file(REMOVE_RECURSE "${FFCL_SCRATCH_DIR}")

set(cxx_flags "${FFCL_CXX_FLAGS}")
set(linker_flags "${FFCL_EXE_LINKER_FLAGS}")
if(FFCL_SANITIZE)
    string(APPEND cxx_flags " -fsanitize=${FFCL_SANITIZE}")
    string(APPEND linker_flags " -fsanitize=${FFCL_SANITIZE}")
endif()

run_step("installing the build" "${CMAKE_COMMAND}" --install "${FFCL_BUILD_DIR}" --prefix "${prefix}")
run_step("configuring the consumer"
         "${CMAKE_COMMAND}" -S "${FFCL_CONSUMER_DIR}" -B "${consumer_build}"
         "-DCMAKE_PREFIX_PATH=${prefix}"
         "-DCMAKE_CXX_COMPILER=${FFCL_CXX_COMPILER}"
         "-DCMAKE_CXX_FLAGS=${cxx_flags}"
         "-DCMAKE_EXE_LINKER_FLAGS=${linker_flags}"
         -DCMAKE_BUILD_TYPE=Release)
# A multi-configuration generator (Visual Studio, Xcode) puts the executable in a per-configuration
# subdirectory. `CMAKE_GENERATOR` is not set in `cmake -P` script mode, so the layout is discovered from
# the build directory rather than assumed.
run_step("building the consumer" "${CMAKE_COMMAND}" --build "${consumer_build}" --config Release)

file(GLOB_RECURSE consumer_candidates "${consumer_build}/*ffcl_install_consumer*")
list(FILTER consumer_candidates EXCLUDE REGEX "\\.(pdb|ilk|lib|exp)$")
list(LENGTH consumer_candidates n_candidates)
if(n_candidates EQUAL 0)
    message(FATAL_ERROR "InstallTest: the consumer executable was not produced in ${consumer_build}")
endif()
list(GET consumer_candidates 0 consumer_exe)
run_step("running the consumer" "${consumer_exe}")

# the build tree must not leak into the package: every path the installed targets name is under the prefix
file(GLOB targets_files "${prefix}/*/cmake/ffcl/ffclTargets*.cmake")
foreach(targets_file ${targets_files})
    file(READ "${targets_file}" targets_content)
    string(FIND "${targets_content}" "${FFCL_BUILD_DIR}" build_dir_position)
    if(NOT build_dir_position EQUAL -1)
        message(FATAL_ERROR "InstallTest: ${targets_file} names the build directory ${FFCL_BUILD_DIR}")
    endif()
endforeach()
if(NOT targets_files)
    message(FATAL_ERROR "InstallTest: no ffclTargets*.cmake under ${prefix}")
endif()
