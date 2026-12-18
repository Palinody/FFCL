cmake_minimum_required(VERSION 3.14)

# The version is what `find_package(ffcl 0.1)` checks against; bump it at a release. The package had no
# version until the install rules needed one.
project(ffcl VERSION 0.1.0 LANGUAGES CXX)

# =============================================================================
#  FFCL
#
#  The tree is split into four independent parts:
#
#    include/  src/   the library itself (header-only, src/ has one translation unit)
#    test/            fast functional unit tests (should stay well under a minute)
#    benchmark/       dataset-driven measurements of FFCL
#    benchmark_references/  the comparison against other libraries (own CMake project)
#
#  Each part builds in a build/ directory of its own:
#
#    library:     cmake -B build .                        && cmake --build build
#    install:     cmake --install build --prefix <dir>    (then find_package(ffcl) and ffcl::ffcl in your project)
#    unit tests:  cmake -B test/build -DMODE=gtest .      && cmake --build test/build && ctest --test-dir test/build
#    benchmark:   cmake -B benchmark/build -DMODE=benchmark . && cmake --build benchmark/build
#                 ./benchmark/build/ffcl_benchmark cell <key>   (one cell per run; see benchmark/README.md)
#
#  The comparison against other libraries is a separate project in benchmark_references/.
#
#  Build types: every type gets the standard, the warning set (warnings are errors) and OpenMP. Debug
#  adds -O0 -g -pg; the other types (Release, RelWithDebInfo, MinSizeRel) take the optimisation level
#  from CMake's per-configuration flags. RelWithDebInfo is the usual ROS 2 / colcon build type.
#  scripts/check-build-types.sh builds all four and checks their flags.
#
#  MSVC is supported through the same options, with the flags in their MSVC spelling (/W4 /WX,
#  /std:c++17, /openmp:llvm, /O2). The Windows CI job builds and runs the tests with it.
#
#  Options:
#    -DVERBOSE=true          print per-stage timings
#    -DTHREADS_ENABLED=true  parallelise the independent loops with OpenMP
#    -DFFCL_NATIVE_ARCH=ON   add -march=native (off by default: a binary built here must run on a
#                            Jetson or another robot computer, not only on the build host)
#    -DFFCL_SANITIZE=address,undefined  build the library, tests and benchmark with ASan and UBSan
#    -DFFCL_VALIDATE_INPUT=OFF  skip the non-finite sample and query checks and the integral
#                               distance-overflow checks (the caller guarantees both); the shape checks
#                               stay on
#    -DFFCL_INSTALL=OFF      no install rules (default: on when FFCL is the top-level project)
#
#  The `ffcl` target (also `ffcl::ffcl`) carries its usage requirements: a consumer that links it, in the same
#  build or through the installed package, gets the include directories, C++17, OpenMP and the
#  THREADS_ENABLED / VERBOSE / FFCL_VALIDATE_INPUT definitions.
# =============================================================================

# --- build type -------------------------------------------------------------
# The optimization flags below are only added for an explicit build type. When
# CMAKE_BUILD_TYPE is left empty (the common `cmake -B build .` invocation) no `-O` flag
# at all is passed to the compiler, which makes every benchmark run at -O0 and
# therefore 10-20x slower than it should be. Default to Release in that case.
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type (Release, Debug, ...)" FORCE)
    message("No CMAKE_BUILD_TYPE specified: defaulting to Release")
endif()

# --- options ---------------------------------------------------------------
option(VERBOSE "Print the per-stage timings (tree build, MST, full pipeline)" OFF)
option(THREADS_ENABLED "Parallelise the independent loops with OpenMP" OFF)
option(FFCL_NATIVE_ARCH "Add -march=native: the binary then only runs on the CPU it was built for" OFF)
option(FFCL_VALIDATE_INPUT "Reject non-finite coordinates and integral distance overflow with std::invalid_argument" ON)
# A project that adds FFCL with add_subdirectory or FetchContent does not install it unless it asks to.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(FFCL_INSTALL_DEFAULT ON)
else()
    set(FFCL_INSTALL_DEFAULT OFF)
endif()
option(FFCL_INSTALL "Generate the install rules and the ffcl CMake package" ${FFCL_INSTALL_DEFAULT})
set(FFCL_SANITIZE "" CACHE STRING "Sanitizers to build with, e.g. 'address,undefined'. Empty: none.")
# The optimisation level of a Release build. -O3 is the default (/O2 with MSVC); -Ofast is what this
# project used to ship and is kept reachable only so the cost of the change can be re-measured. Do not
# use -Ofast for a deployment build: it turns off IEEE NaN and infinity semantics (see the comment
# below).
if(MSVC)
    set(FFCL_OPTIMIZATION_FLAGS "/O2" CACHE STRING "Optimisation flags for Release builds")
else()
    set(FFCL_OPTIMIZATION_FLAGS "-O3" CACHE STRING "Optimisation flags for Release builds")
endif()

# The install destinations (CMAKE_INSTALL_INCLUDEDIR and friends) are needed by the target's
# INTERFACE_INCLUDE_DIRECTORIES, so they are set up before the target is defined.
include(GNUInstallDirs)

# --- compiler flags --------------------------------------------------------
# Every build type gets the standard and OpenMP here, and this project's own targets get the warning
# set below (ffcl_target_warnings). Debug adds -O0 -g -pg and no optimisation flags.
#
# The optimisation level is CMake's own per-configuration flag (Release -O3, RelWithDebInfo -O2 -g,
# MinSizeRel -Os, from CMAKE_CXX_FLAGS_<CONFIG>), so FFCL_OPTIMIZATION_FLAGS applies to Release only.
# A custom build type gets it too, because CMake knows no flags for one and would otherwise compile at
# -O0. RelWithDebInfo is the usual ROS 2 / colcon build type; before this split it fell through the
# if/elseif and was built without -std, without OpenMP and without the warnings.
#
# -O3, not -Ofast. -Ofast implies -ffinite-math-only, under which the compiler is allowed to assume
# that no value is NaN or infinite: std::isnan() and std::isfinite() are then folded to a constant and
# every NaN check in the caller silently stops working. Depth images and stereo disparities contain
# NaN routinely, so the default has to keep IEEE semantics. -O3 keeps the rest of the optimisation
# work; what it costs against -Ofast is measured in the README ("What the flags cost").
#
# -march=native is behind FFCL_NATIVE_ARCH and off by default. A binary built on a desktop with it
# does not run on an older or different CPU (a Jetson, a Graviton, a field laptop), which is the wrong
# default for a robot. Turning it on is a deployment decision: build on the target, or for its exact
# -march.
#
# The warning set is applied per target, not with add_compile_options, so the fetched googletest is
# compiled with its own flags and never with this project's -Werror.
#
# MSVC takes the same set in its own spelling: /W4 is the closest to -Wall -Wextra, /WX is -Werror, and
# /permissive- is the conformance mode the two-phase lookup and the SFINAE in the headers expect.
# -Wfloat-equal and -Wshadow have no MSVC equivalent; C4456 to C4459 report shadowing at /W4.
if(MSVC)
    set(FFCL_WARNING_FLAGS /W4 /WX /permissive- /utf-8)
    set(FFCL_STANDARD_FLAG /std:c++17)
    # The OpenMP flag is set on the target instead, see below: it has to replace the /openmp the
    # OpenMP::OpenMP_CXX target would add, not sit next to it.
else()
    set(FFCL_WARNING_FLAGS
        -Wall
        -Wextra
        -Werror
        -Wpedantic
        -Wfloat-equal
        -Wshadow
        -Wfatal-errors
    )
    set(FFCL_STANDARD_FLAG -std=c++17)
    # g++ 13 reports false positives in SmallVector::grow through the inlined buffer update: -Warray-bounds
    # on the copy source, then -Wstringop-overflow on the same memmove once the first is silenced. g++ 11,
    # 15 and 16 and both clangs are clean, so the suppressions are scoped to that version.
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 14)
        list(APPEND FFCL_WARNING_FLAGS -Wno-array-bounds -Wno-stringop-overflow)
    endif()
endif()

function(ffcl_target_warnings target)
    target_compile_options(${target} PRIVATE ${FFCL_WARNING_FLAGS})
endfunction()

# -pg is gprof, which MSVC has no equivalent for and which is not part of a Debug build's contract; the
# Debug build type is -O0 with debug info on both compilers.
if(MSVC)
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        message("Building in Debug mode")
        set(FFCL_BUILD_TYPE_FLAGS /Od /Zi)
    elseif(CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo" OR CMAKE_BUILD_TYPE STREQUAL "MinSizeRel")
        message("Building in ${CMAKE_BUILD_TYPE} mode: the optimisation level comes from CMake")
        set(FFCL_BUILD_TYPE_FLAGS "")
    else()
        message("Building in ${CMAKE_BUILD_TYPE} mode")
        set(FFCL_BUILD_TYPE_FLAGS ${FFCL_OPTIMIZATION_FLAGS})
    endif()
else()
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        message("Building in Debug mode")
        # -pg is gprof; Apple's linker has no gprof runtime, so the flag is left out there
        if(APPLE)
            set(FFCL_BUILD_TYPE_FLAGS -g -O0)
        else()
            set(FFCL_BUILD_TYPE_FLAGS -g -pg -O0)
        endif()
    elseif(CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo" OR CMAKE_BUILD_TYPE STREQUAL "MinSizeRel")
        message("Building in ${CMAKE_BUILD_TYPE} mode: the optimisation level comes from CMake")
        set(FFCL_BUILD_TYPE_FLAGS "")
    else()
        message("Building in ${CMAKE_BUILD_TYPE} mode")
        set(FFCL_BUILD_TYPE_FLAGS ${FFCL_OPTIMIZATION_FLAGS})
    endif()
endif()

add_compile_options(${FFCL_STANDARD_FLAG} ${FFCL_BUILD_TYPE_FLAGS})

find_package(OpenMP REQUIRED)

if(FFCL_NATIVE_ARCH)
    if(MSVC)
        message("Building for AVX2 (/arch:AVX2): the binary will not run on a CPU without it")
        add_compile_options(/arch:AVX2)
    else()
        message("Building for the host CPU (-march=native): the binary will not run on a different CPU")
        add_compile_options(-march=native)
    endif()
endif()

if(FFCL_SANITIZE)
    message("Building with sanitizers: ${FFCL_SANITIZE}")
    if(MSVC)
        # MSVC ships AddressSanitizer only, and it needs the debug info to symbolize a report
        if(NOT FFCL_SANITIZE STREQUAL "address")
            message(FATAL_ERROR "MSVC supports FFCL_SANITIZE=address only (got '${FFCL_SANITIZE}')")
        endif()
        add_compile_options(/fsanitize=address /Zi)
        add_link_options(/fsanitize=address)
    else()
        # -fno-sanitize-recover=all turns a UBSan report into an abort instead of a warning on stderr, so a
        # sanitizer finding fails a test instead of scrolling past in the log.
        add_compile_options(-fsanitize=${FFCL_SANITIZE} -fno-omit-frame-pointer -fno-sanitize-recover=all -g)
        add_link_options(-fsanitize=${FFCL_SANITIZE})
    endif()
endif()

if(VERBOSE)
    set(FFCL_VERBOSE_VALUE true)
else()
    set(FFCL_VERBOSE_VALUE false)
endif()

if(THREADS_ENABLED)
    set(FFCL_THREADS_ENABLED_VALUE true)
else()
    set(FFCL_THREADS_ENABLED_VALUE false)
endif()

if(FFCL_VALIDATE_INPUT)
    set(FFCL_VALIDATE_INPUT_VALUE 1)
else()
    set(FFCL_VALIDATE_INPUT_VALUE 0)
endif()

# =============================================================================
#  Code
# =============================================================================

set(HEADER_FILES
    include/ffcl.hpp
    include/ffcl/common.hpp
    include/ffcl/datastruct.hpp
    include/ffcl/search.hpp
    include/ffcl/dbscan.hpp
    include/ffcl/hdbscan.hpp
    include/ffcl/kmeans.hpp
    include/ffcl/kmedoids.hpp

    include/ffcl/kmeans/KMeans.hpp
    include/ffcl/kmeans/Lloyd.hpp
    include/ffcl/kmeans/Hamerly.hpp
    include/ffcl/kmeans/KMeansUtils.hpp
    include/ffcl/kmeans/KMeansPlusPlus.hpp

    include/ffcl/kmedoids/FasterMSC.hpp
    include/ffcl/kmedoids/FasterPAM.hpp
    include/ffcl/kmedoids/KMedoids.hpp
    include/ffcl/kmedoids/EagerSwapLoop.hpp
    include/ffcl/kmedoids/PAMUtils.hpp
    include/ffcl/kmedoids/PAMBuild.hpp

    include/ffcl/dbscan/DBSCAN.hpp
    include/ffcl/dbscan/GridDBSCAN.hpp
    include/ffcl/dbscan/Options.hpp
    include/ffcl/dbscan/TreeDBSCAN.hpp
    include/ffcl/hdbscan/HDBSCAN.hpp

    include/ffcl/search/SingleTreeTraverser.hpp
    include/ffcl/search/DualTreeTraverser.hpp
    include/ffcl/search/Traverser.hpp
    include/ffcl/search/ClosestPairOfSamples.hpp
    include/ffcl/search/buffer/StaticBuffer.hpp
    include/ffcl/search/buffer/Unsorted.hpp
    include/ffcl/search/buffer/WithMemory.hpp
    include/ffcl/search/buffer/WithUnionFind.hpp
    include/ffcl/search/buffer/EdgesBuffer.hpp

    include/ffcl/datastruct/tree/kdtree/KDTree.hpp
    include/ffcl/datastruct/tree/kdtree/KDNodeView.hpp
    include/ffcl/datastruct/tree/kdtree/KDTreeAlgorithms.hpp
    include/ffcl/datastruct/tree/kdtree/policy/AxisSelectionPolicy.hpp
    include/ffcl/datastruct/tree/kdtree/policy/SplittingRulePolicy.hpp

    include/ffcl/datastruct/tree/single_linkage_cluster_tree/SingleLinkageClusterTree.hpp
    include/ffcl/datastruct/tree/single_linkage_cluster_tree/SingleLinkageClusterNode.hpp
    include/ffcl/datastruct/tree/condensed_cluster_tree/CondensedClusterTree.hpp
    include/ffcl/datastruct/tree/LeafVisitor.hpp
    include/ffcl/datastruct/tree/condensed_cluster_tree/CondensedClusterNode.hpp

    include/ffcl/datastruct/graph/spanning_tree/BoruvkasAlgorithm.hpp
    include/ffcl/datastruct/graph/spanning_tree/MSTBuilder.hpp
    include/ffcl/datastruct/graph/spanning_tree/MinimumSpanningTree.hpp
    include/ffcl/datastruct/graph/spanning_tree/CoreDistances.hpp
    include/ffcl/datastruct/graph/spanning_tree/ComponentShortestEdges.hpp

    include/ffcl/datastruct/bounds/AABB.hpp
    include/ffcl/datastruct/bounds/AABBWithCentroid.hpp
    include/ffcl/datastruct/bounds/AABBSegmentsView.hpp
    include/ffcl/datastruct/bounds/Ball.hpp
    include/ffcl/datastruct/bounds/UnboundedBall.hpp
    include/ffcl/datastruct/bounds/StaticBound.hpp
    include/ffcl/datastruct/bounds/StaticBoundWithCentroid.hpp
    include/ffcl/datastruct/bounds/BoxDistances.hpp
    include/ffcl/datastruct/bounds/distances/MinDistance.hpp
    include/ffcl/datastruct/bounds/segment/LowerBoundAndUpperBound.hpp
    include/ffcl/datastruct/bounds/segment/LowerBoundAndLength.hpp
    include/ffcl/datastruct/bounds/segment/StaticSegment.hpp
    include/ffcl/datastruct/bounds/segment/distances/MinDistance.hpp

    include/ffcl/datastruct/matrix/PairwiseDistanceMatrix.hpp
    include/ffcl/datastruct/matrix/PairwiseDistanceMatrixDynamic.hpp
    include/ffcl/datastruct/vector/FeaturesVector.hpp
    include/ffcl/datastruct/vector/SmallVector.hpp
    include/ffcl/datastruct/vector/FeaturesMask.hpp
    include/ffcl/datastruct/UnionFind.hpp
    include/ffcl/datastruct/ConcurrentUnionFind.hpp
    include/ffcl/datastruct/Interval.hpp
    include/ffcl/datastruct/grid/SparseGrid.hpp
    include/ffcl/datastruct/grid/CellStencil.hpp
    include/ffcl/datastruct/grid/CellAdjacency.hpp
    include/ffcl/datastruct/grid/GridIndexer.hpp
    include/ffcl/datastruct/grid/Constants.hpp

    include/ffcl/range_image.hpp
    include/ffcl/range_segmentation.hpp
    include/ffcl/range_segmentation/RangeSegmentation.hpp
    include/ffcl/datastruct/range_image/RangeImage.hpp
    include/ffcl/datastruct/range_image/RangeGeometry.hpp
    include/ffcl/datastruct/range_image/SensorGeometry.hpp
    include/ffcl/datastruct/range_image/PinholeGeometry.hpp
    include/ffcl/datastruct/range_image/PixelStencil.hpp
    include/ffcl/datastruct/range_image/PixelNeighbourhood.hpp

    include/ffcl/common/Utils.hpp
    include/ffcl/common/Parallel.hpp
    include/ffcl/common/IteratorRange.hpp
    include/ffcl/common/Json.hpp
    include/ffcl/common/RapidJson.hpp
    include/ffcl/common/Timer.hpp
    include/ffcl/common/Constraints.hpp
    include/ffcl/common/Span.hpp
    include/ffcl/common/Mdspan.hpp
    include/ffcl/common/algorithms/Sorting.hpp
    include/ffcl/common/algorithms/NthNearest.hpp
    include/ffcl/common/algorithms/RestartDriver.hpp
    include/ffcl/common/math/Arithmetic.hpp
    include/ffcl/common/math/Comparison.hpp
    include/ffcl/common/math/Infinity.hpp
    include/ffcl/common/math/Finite.hpp
    include/ffcl/common/math/statistics/Statistics.hpp
    include/ffcl/common/math/heuristics/Distances.hpp
    include/ffcl/common/math/heuristics/SilhouetteMethod.hpp
    include/ffcl/common/math/linear_algebra/Transpose.hpp
    include/ffcl/common/math/linear_algebra/Translation.hpp
    include/ffcl/common/math/random/Distributions.hpp
    include/ffcl/common/math/random/Sampling.hpp
    include/ffcl/common/math/random/VosesAliasMethod.hpp
)

set(SOURCE_FILES
    # FFCL is header-only; this single translation unit gives the shared library target a linker
    # language and a real artifact.
    src/ffcl.cpp
)

include(GNUInstallDirs)

add_library(${PROJECT_NAME} SHARED ${HEADER_FILES} ${SOURCE_FILES})
if(MSVC)
    # The library exports one symbol, and MSVC only writes an import library for a SHARED target when
    # something is exported. Without this the DLL links but `ffcl.lib` never appears and every consumer
    # fails with LNK1181.
    set_target_properties(${PROJECT_NAME} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()
# The name a consumer links, the same whether FFCL is a subdirectory of its build or an installed package.
add_library(ffcl::ffcl ALIAS ${PROJECT_NAME})
# The usage requirements a consumer of the target inherits, in the same build (add_subdirectory, FetchContent)
# or through the installed package: the headers, C++17, OpenMP and the three switches the headers test. The
# vendored rapidjson is installed next to the headers, under ffcl/third_party, so it never shadows a system
# rapidjson.
target_include_directories(${PROJECT_NAME} PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                                  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_include_directories(${PROJECT_NAME} SYSTEM
                           PUBLIC $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/ffcl/third_party>)
target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_17)
target_compile_definitions(
    ${PROJECT_NAME}
    PUBLIC THREADS_ENABLED=${FFCL_THREADS_ENABLED_VALUE}
           VERBOSE=${FFCL_VERBOSE_VALUE}
           FFCL_VALIDATE_INPUT=${FFCL_VALIDATE_INPUT_VALUE}
)
if(MSVC)
    # /openmp:llvm is the LLVM implementation MSVC ships and links the runtime itself. The plain /openmp
    # of OpenMP::OpenMP_CXX stops at OpenMP 2.0, which has no collapse clause, and the transpose uses one;
    # the two flags together are a command-line conflict MSVC resolves by dropping one of them.
    target_compile_options(${PROJECT_NAME} PUBLIC /openmp:llvm)
else()
    target_link_libraries(${PROJECT_NAME} PUBLIC OpenMP::OpenMP_CXX)
endif()
ffcl_target_warnings(${PROJECT_NAME})

# Every public header must compile on its own terms: without the configuration macros the ffcl target defines
# (THREADS_ENABLED, VERBOSE, FFCL_VALIDATE_INPUT), with -Wundef and the project's warnings, with and without
# OpenMP. A header that compares an undefined macro would otherwise break a -Wundef -Werror build of a project
# that includes FFCL directly, and nothing else would notice: every other target gets the macros from the ffcl
# target. The source including every header is generated at configure time, so a new header is checked as well;
# configure_file only rewrites it when the list changes.
file(GLOB_RECURSE FFCL_PUBLIC_HEADERS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/include" CONFIGURE_DEPENDS
     "${CMAKE_CURRENT_SOURCE_DIR}/include/*.hpp")
list(SORT FFCL_PUBLIC_HEADERS)
set(FFCL_HEADER_CHECK_SOURCE "// Generated by CMakeLists.txt: every public header, without the configuration macros.\n")
foreach(header ${FFCL_PUBLIC_HEADERS})
    string(APPEND FFCL_HEADER_CHECK_SOURCE "#include \"${header}\"\n")
endforeach()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/HeaderMacroCheck.cpp.in" "${FFCL_HEADER_CHECK_SOURCE}")
configure_file("${CMAKE_CURRENT_BINARY_DIR}/HeaderMacroCheck.cpp.in" "${CMAKE_CURRENT_BINARY_DIR}/HeaderMacroCheck.cpp"
               COPYONLY)

foreach(variant serial openmp)
    add_library(ffcl_header_macro_check_${variant} OBJECT "${CMAKE_CURRENT_BINARY_DIR}/HeaderMacroCheck.cpp")
    target_include_directories(ffcl_header_macro_check_${variant} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    ffcl_target_warnings(ffcl_header_macro_check_${variant})
    target_compile_options(ffcl_header_macro_check_${variant} PRIVATE ${FFCL_STANDARD_FLAG})
    # MSVC has no -Wundef equivalent; the check is a GCC and clang one.
    if(NOT MSVC)
        target_compile_options(ffcl_header_macro_check_${variant} PRIVATE -Wundef)
    endif()
endforeach()
# Only the openmp variant links OpenMP, so _OPENMP is defined there and not in the serial one. The flag comes
# from the imported target rather than a raw -fopenmp, which is what every compiler spells its own way.
target_link_libraries(ffcl_header_macro_check_openmp PRIVATE OpenMP::OpenMP_CXX)

# =============================================================================
#  Install
# =============================================================================
# `cmake --install <build> --prefix <dir>` installs the headers, the vendored rapidjson (under
# include/ffcl/third_party), the library and a CMake package. A consumer then writes
#
#     find_package(ffcl REQUIRED)
#     target_link_libraries(my_target PRIVATE ffcl::ffcl)
#
# with <dir> in CMAKE_PREFIX_PATH. The package carries the usage requirements this build was configured with:
# the include directories, C++17, OpenMP and the values of THREADS_ENABLED, VERBOSE and FFCL_VALIDATE_INPUT;
# other values need another configure and install. The project has no version yet, so the package has no
# version file and `find_package(ffcl <version>)` does not find it.


# =============================================================================
#  Install / export
# =============================================================================
# `cmake --install <build> --prefix <dir>` writes the headers, the vendored rapidjson under
# include/ffcl/third_party, the library, the licence and a CMake package. A consumer then writes
# `find_package(ffcl CONFIG REQUIRED)` and links `ffcl::ffcl`, which carries the include path, C++17,
# OpenMP and the THREADS_ENABLED / VERBOSE / FFCL_VALIDATE_INPUT values of the installed build.
#
# The headers go in with install(DIRECTORY) rather than a header FILE_SET: a FILE_SET needs CMake 3.23,
# and Ubuntu 22.04 (ROS 2 Humble) ships 3.22.1, the oldest CMake this project is built with. The floor
# stays at 3.14.
#
# Off by default when FFCL is a subproject, so a FetchContent consumer installs its own tree and not
# FFCL's too.

add_library(${PROJECT_NAME}::${PROJECT_NAME} ALIAS ${PROJECT_NAME})

include(CMakePackageConfigHelpers)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(FFCL_INSTALL_DEFAULT ON)
else()
    set(FFCL_INSTALL_DEFAULT OFF)
endif()
option(FFCL_INSTALL "Generate the install and export rules" ${FFCL_INSTALL_DEFAULT})

if(FFCL_INSTALL)
    set(FFCL_CMAKE_INSTALL_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/ffcl)

    install(
        TARGETS ${PROJECT_NAME}
        EXPORT ffclTargets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
    # include/ffcl.hpp and include/ffcl/ in one rule; rapidjson is part of include/ffcl/third_party.
    # rapidjson's own .clang-format is a build-tree detail, not a header.
    install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} PATTERN ".clang-format" EXCLUDE)
    install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DOCDIR})

    install(EXPORT ffclTargets NAMESPACE ffcl:: DESTINATION ${FFCL_CMAKE_INSTALL_DIR})

    configure_package_config_file(
        cmake/ffclConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/ffclConfig.cmake
        INSTALL_DESTINATION ${FFCL_CMAKE_INSTALL_DIR}
    )
    write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/ffclConfigVersion.cmake
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    install(
        FILES ${CMAKE_CURRENT_BINARY_DIR}/ffclConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/ffclConfigVersion.cmake
        DESTINATION ${FFCL_CMAKE_INSTALL_DIR}
    )
endif()

# =============================================================================
#  Test
# =============================================================================
# Fast functional unit tests. Everything here must stay cheap: the dataset-driven
# accuracy and performance measurements live in benchmark/.

if(MODE STREQUAL "gtest")
    include(FetchContent)

    if(POLICY CMP0135)
        cmake_policy(SET CMP0135 NEW)
    endif()

    # A release tarball, pinned by hash. 1.17.0 needs C++17 and CMake 3.16, which Ubuntu 22.04 (ROS 2
    # Humble, CMake 3.22, g++ 11) has.
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/releases/download/v1.17.0/googletest-1.17.0.tar.gz
        URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c
    )

    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    # Mark the googletest headers as system headers for the test targets, so a warning in a gtest or
    # gmock macro expansion is not reported against this project's -Werror (FetchContent's SYSTEM
    # option needs CMake 3.25).
    foreach(gtest_target gtest gtest_main gmock gmock_main)
        get_target_property(gtest_include_dirs ${gtest_target} INTERFACE_INCLUDE_DIRECTORIES)
        set_target_properties(
            ${gtest_target} PROPERTIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${gtest_include_dirs}"
        )
    endforeach()

    enable_testing()

    # One target per test translation unit, named after the file. The directory layout under
    # test/src mirrors include/ffcl so a header and its test are always in the same relative place.
    set(FFCL_TEST_SOURCES
        test/src/common/UtilsTest.cpp
        test/src/common/MdspanTest.cpp
        test/src/common/SpanTest.cpp
        test/src/common/math/ArithmeticTest.cpp
        test/src/common/math/ComparisonTest.cpp
        test/src/common/math/InfinityTest.cpp
        test/src/common/math/FiniteFastMathTest.cpp
        test/src/common/IteratorRangeTest.cpp
        test/src/common/algorithms/SortingTest.cpp
        test/src/common/algorithms/NthNearestTest.cpp
        test/src/common/algorithms/RadixSortTest.cpp
        test/src/common/math/linear_algebra/TransposeTest.cpp
        test/src/common/math/linear_algebra/TranslationTest.cpp
        test/src/common/math/random/DistributionsTest.cpp
        test/src/common/math/random/EngineTest.cpp
        test/src/common/math/random/SamplingTest.cpp
        test/src/common/math/random/VosesAliasMethodTest.cpp
        test/src/common/math/statistics/StatisticsTest.cpp
        test/src/common/math/heuristics/DistancesTest.cpp
        test/src/common/math/heuristics/SilhouetteMethodTest.cpp

        test/src/datastruct/UnionFindTest.cpp
        test/src/datastruct/ConcurrentUnionFindTest.cpp
        test/src/datastruct/IntervalTest.cpp
        test/src/datastruct/vector/FeaturesVectorTest.cpp
        test/src/datastruct/vector/SmallVectorTest.cpp
        test/src/datastruct/vector/FeaturesMaskTest.cpp
        test/src/datastruct/matrix/PairwiseDistanceMatrixTest.cpp
        test/src/datastruct/bounds/distance/BoundsDistanceTest.cpp
        test/src/datastruct/grid/SparseGridTest.cpp
        test/src/datastruct/grid/CellStencilTest.cpp
        test/src/datastruct/grid/CellAdjacencyTest.cpp
        test/src/datastruct/grid/GridIndexerTest.cpp
        test/src/datastruct/range_image/PinholeGeometryTest.cpp
        test/src/datastruct/range_image/PixelNeighbourhoodTest.cpp
        test/src/datastruct/range_image/RangeImageFastMathTest.cpp
        test/src/datastruct/range_image/PixelStencilTest.cpp
        test/src/datastruct/range_image/RangeImageTest.cpp
        test/src/datastruct/range_image/SensorGeometryTest.cpp

        test/src/datastruct/tree/kdtree/KDTreeTest.cpp
        test/src/datastruct/tree/kdtree/KDTreeAlgorithmsTest.cpp
        test/src/datastruct/tree/kdtree/KDTreeIndexTest.cpp
        test/src/datastruct/tree/kdtree/policy/AxisSelectionPolicyTest.cpp
        test/src/datastruct/tree/kdtree/policy/SplittingRulePolicyTest.cpp
        test/src/datastruct/tree/kdtree/policy/MidpointRangeTest.cpp
        test/src/datastruct/tree/single_linkage_cluster_tree/SingleLinkageClusterTreeTest.cpp
        test/src/datastruct/tree/condensed_cluster_tree/CondensedClusterTreeTest.cpp
        test/src/datastruct/graph/spanning_tree/BoruvkasAlgorithmTest.cpp
        test/src/datastruct/graph/spanning_tree/ComponentShortestEdgesTest.cpp

        test/src/search/SearchTest.cpp
        test/src/search/buffer/UnsortedTest.cpp
        test/src/search/buffer/WithMemoryTest.cpp
        test/src/search/buffer/WithUnionFindTest.cpp
        test/src/search/buffer/EdgesBufferTest.cpp
        test/src/search/ClosestPairOfSamplesTest.cpp

        test/src/dbscan/DBSCANTest.cpp
        test/src/hdbscan/HDBSCANTest.cpp
        test/src/hdbscan/HDBSCANVerboseTest.cpp
        test/src/kmeans/KMeansTest.cpp
        test/src/kmedoids/KMedoidsTest.cpp
        test/src/kmedoids/PAMBuildTest.cpp

        test/src/range_segmentation/RangeSegmentationTest.cpp

        test/src/DegenerateInputTest.cpp
    )

    foreach(test_source ${FFCL_TEST_SOURCES})
        get_filename_component(test_name ${test_source} NAME_WE)

        add_executable(${test_name} ${test_source})
        target_include_directories(${test_name} PRIVATE test/include test/include/base_fixtures)
        target_link_libraries(${test_name} PRIVATE ${PROJECT_NAME} GTest::gtest_main GTest::gmock_main)
        ffcl_target_warnings(${test_name})
        add_test(${test_name} ${test_name})

        # ctest -j runs several OpenMP test binaries at once: passive waiting and a bounded team keep
        # their idle threads from spinning on the cores the other tests need.
        if(THREADS_ENABLED)
            set_tests_properties(${test_name} PROPERTIES ENVIRONMENT "OMP_WAIT_POLICY=passive;OMP_NUM_THREADS=4")
        endif()
    endforeach()

    # The non-finite check has to hold under -ffast-math, which folds std::isfinite away: this test is
    # built with it, whatever the build type.
    if(MSVC)
        target_compile_options(FiniteFastMathTest PRIVATE /O2 /fp:fast)
        target_compile_options(RangeImageFastMathTest PRIVATE /O2 /fp:fast)
    else()
        target_compile_options(FiniteFastMathTest PRIVATE -O3 -ffast-math)
        target_compile_options(RangeImageFastMathTest PRIVATE -O3 -ffast-math)
    endif()

    set_tests_properties(
        SortingTest NthNearestTest RadixSortTest DistributionsTest EngineTest SamplingTest VosesAliasMethodTest
        PROPERTIES LABELS "utilities"
    )
    set_tests_properties(
        UtilsTest IteratorRangeTest StatisticsTest DistancesTest SilhouetteMethodTest TransposeTest TranslationTest
        ArithmeticTest ComparisonTest InfinityTest FiniteFastMathTest MdspanTest SpanTest
        PROPERTIES LABELS "utilities"
    )
    set_tests_properties(
        UnionFindTest ConcurrentUnionFindTest IntervalTest FeaturesVectorTest SmallVectorTest FeaturesMaskTest
        PairwiseDistanceMatrixTest BoundsDistanceTest SparseGridTest CellStencilTest CellAdjacencyTest
        GridIndexerTest PinholeGeometryTest PixelNeighbourhoodTest PixelStencilTest RangeImageTest SensorGeometryTest
        RangeImageFastMathTest
        PROPERTIES LABELS "datastruct"
    )
    set_tests_properties(
        KDTreeTest KDTreeAlgorithmsTest KDTreeIndexTest AxisSelectionPolicyTest SplittingRulePolicyTest
        MidpointRangeTest
        PROPERTIES LABELS "indexing"
    )
    set_tests_properties(
        SingleLinkageClusterTreeTest CondensedClusterTreeTest BoruvkasAlgorithmTest
        ComponentShortestEdgesTest
        PROPERTIES LABELS "datastruct"
    )
    set_tests_properties(
        SearchTest UnsortedTest WithMemoryTest WithUnionFindTest EdgesBufferTest ClosestPairOfSamplesTest
        PROPERTIES LABELS "search"
    )
    set_tests_properties(
        DBSCANTest HDBSCANTest HDBSCANVerboseTest KMeansTest KMedoidsTest PAMBuildTest DegenerateInputTest
        RangeSegmentationTest
        PROPERTIES LABELS "clustering"
    )

    # The installed package works on its own: install this build into a scratch prefix, then configure, build
    # and run test/install, a project that only knows find_package(ffcl). The compiler, the standard library
    # flags and the sanitizers of this build are passed on, so the consumer links against the library it gets.
    if(FFCL_INSTALL)
        add_test(NAME InstallTest
                 COMMAND "${CMAKE_COMMAND}"
                         "-DFFCL_BUILD_DIR=${CMAKE_BINARY_DIR}"
                         "-DFFCL_SCRATCH_DIR=${CMAKE_BINARY_DIR}/install_test"
                         "-DFFCL_CONSUMER_DIR=${CMAKE_CURRENT_SOURCE_DIR}/test/install"
                         "-DFFCL_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
                         "-DFFCL_CXX_FLAGS=${CMAKE_CXX_FLAGS}"
                         "-DFFCL_EXE_LINKER_FLAGS=${CMAKE_EXE_LINKER_FLAGS}"
                         "-DFFCL_SANITIZE=${FFCL_SANITIZE}"
                         -P "${CMAKE_CURRENT_SOURCE_DIR}/test/install/RunInstallTest.cmake")
        set_tests_properties(InstallTest PROPERTIES LABELS "install")
    endif()
endif()

# =============================================================================
#  Benchmark
# =============================================================================
# Dataset-driven measurements of FFCL only. Nothing here is registered with CTest: these runs take
# minutes. The comparison against other libraries is the standalone project in
# benchmark_references/CMakeLists.txt.

if(MODE STREQUAL "benchmark")
    add_executable(ffcl_benchmark
        benchmark/src/main.cpp

        benchmark/src/kdtree/KDTreeBenchmark.cpp
        benchmark/src/kdtree/RadiusBenchmark.cpp
        benchmark/src/dbscan/DBSCANBenchmark.cpp
        benchmark/src/hdbscan/HDBSCANBenchmark.cpp
        benchmark/src/kmeans/KMeansBenchmark.cpp
        benchmark/src/kmedoids/KMedoidsBenchmark.cpp
        benchmark/src/graph/MinimumSpanningTreeBenchmark.cpp
    )

    target_include_directories(ffcl_benchmark PRIVATE benchmark/include)

    target_link_libraries(ffcl_benchmark PRIVATE ${PROJECT_NAME})
    ffcl_target_warnings(ffcl_benchmark)

    # The benchmark resolves the repository root from this definition, so it finds benchmark/bin/ from
    # any build directory (benchmark/build included).
    target_compile_definitions(ffcl_benchmark PRIVATE FFCL_REPO_ROOT="${CMAKE_SOURCE_DIR}")
endif()

# =============================================================================
#  Fuzz
# =============================================================================
# libFuzzer needs clang and its own runtime, so the target is opt-in and never part of a normal build.
# It is header-only like the library: the target compiles the headers directly and does not link
# libffcl.
#
#   cmake -B fuzz/build -DFFCL_FUZZ=ON -DCMAKE_CXX_COMPILER=clang++ .
#   cmake --build fuzz/build -j
#   ./fuzz/build/ffcl_fuzz_clustering -max_total_time=120 fuzz/corpus fuzz/seeds

option(FFCL_FUZZ "Build the libFuzzer target (clang only)" OFF)

if(FFCL_FUZZ)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        message(FATAL_ERROR "FFCL_FUZZ needs clang for libFuzzer: configure with -DCMAKE_CXX_COMPILER=clang++")
    endif()

    add_executable(ffcl_fuzz_clustering fuzz/FuzzClustering.cpp)
    # the usage requirements of the library target, without linking libffcl
    target_include_directories(
        ffcl_fuzz_clustering PRIVATE $<TARGET_PROPERTY:${PROJECT_NAME},INTERFACE_INCLUDE_DIRECTORIES>
    )
    target_compile_definitions(
        ffcl_fuzz_clustering PRIVATE $<TARGET_PROPERTY:${PROJECT_NAME},INTERFACE_COMPILE_DEFINITIONS>
    )
    target_link_libraries(ffcl_fuzz_clustering PRIVATE OpenMP::OpenMP_CXX)
    ffcl_target_warnings(ffcl_fuzz_clustering)
    target_compile_options(
        ffcl_fuzz_clustering
        PRIVATE
            -fsanitize=fuzzer,address,undefined
            -fno-omit-frame-pointer
            -fno-sanitize-recover=all
            -g
    )
    target_link_options(ffcl_fuzz_clustering PRIVATE -fsanitize=fuzzer,address,undefined)
endif()
