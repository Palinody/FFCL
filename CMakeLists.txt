cmake_minimum_required(VERSION 3.14)

project(ffcl)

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
#  Every build directory lives under build/:
#
#    library:     cmake -B build .                        && cmake --build build
#                 CXX=clang++ cmake -B build-clang .      && cmake --build build-clang
#    unit tests:  cmake -B test/build -DMODE=gtest .      && cmake --build test/build && ctest --test-dir test/build
#    benchmark:   cmake -B benchmark/build -DMODE=benchmark -DTHREADS_ENABLED=true . && cmake --build benchmark/build
#                 ./benchmark/build/ffcl_benchmark cell <library>__<algorithm>__k<k>__d<dim>__n<n>__t<threads>__leaf<leaf>
#                 ./benchmark/scripts/run_cells.sh benchmark/build   (the whole matrix)
#
#  The comparison against other libraries is a separate project in benchmark_references/.
#
#  Build types: Debug is -O0 -g -pg; every other type (Release, RelWithDebInfo, MinSizeRel) gets the
#  standard, the warning set and OpenMP, with the optimisation level from CMake's per-configuration
#  flags. RelWithDebInfo is the usual ROS 2 / colcon build type. scripts/check-build-types.sh builds
#  all four and checks their flags.
#
#  Options:
#    -DVERBOSE=true          print per-stage timings
#    -DTHREADS_ENABLED=true  parallelise the independent loops with OpenMP
#    -DFFCL_NATIVE_ARCH=ON   add -march=native (off by default: a binary built here must run on a robot computer)
#    -DFFCL_SANITIZE=address,undefined  build the library, tests and benchmark with ASan and UBSan
#
#  Compilers: the library builds with g++ (16 or later, for <mdspan>) and with clang++ (21 or later, with
#  either standard library). The unit tests and the benchmark are built with g++ only.
# =============================================================================

if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

# --- build type -------------------------------------------------------------
# The optimization flags below are only added for an explicit build type. When
# CMAKE_BUILD_TYPE is left empty (the common `cmake -B build .` invocation) no `-O` flag
# at all is passed to the compiler, which makes every benchmark run at -O0 and
# therefore 10-20x slower than it should be. Default to Release in that case.
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type (Release, Debug, ...)" FORCE)
    message("No CMAKE_BUILD_TYPE specified: defaulting to Release")
endif()

# The library needs C++23. `std::mdspan` arrived in the standard library with GCC 16 (GCC 15 has no <mdspan>
# header at all), and the interfaces are written against it. `std::submdspan` and `std::inplace_vector` are
# C++26, so a row is a `std::span` and the library keeps its own small vector.
set(FFCL_CXX_STANDARD "23" CACHE STRING "C++ standard the library is built with (23 or 26)")

# --- options ---------------------------------------------------------------
option(VERBOSE "Print the per-stage timings (tree build, MST, full pipeline)" OFF)
option(THREADS_ENABLED "Parallelise the independent loops with OpenMP" OFF)
option(FFCL_NATIVE_ARCH "Add -march=native: the binary then only runs on the CPU it was built for" OFF)
set(FFCL_SANITIZE "" CACHE STRING "Sanitizers to build with, e.g. 'address,undefined'. Empty: none.")
# The optimisation level of a Release build. -O3 is the default; -Ofast is what this project used to ship and is
# kept reachable only so the cost of the change can be re-measured. Do not use -Ofast for a deployment build: it
# turns off IEEE NaN and infinity semantics (see the comment below).
set(FFCL_OPTIMIZATION_FLAGS "-O3" CACHE STRING "Optimisation flags for Release builds")
option(FFCL_VALIDATE_INPUT "Check that every sample coordinate is finite before a fit or a tree build" ON)

# --- compiler flags --------------------------------------------------------
# The standard, the warning set and OpenMP are applied per target: googletest is never compiled with this
# project's -Werror, and the `ffcl` target exports its usage requirements (include directory, standard,
# OpenMP, THREADS_ENABLED, VERBOSE and FFCL_VALIDATE_INPUT) to its consumers.
#
# Debug is -O0 -g -pg and gets the same warning set and OpenMP as every other build type. The optimisation
# level of the other types is CMake's own per-configuration flag (Release -O3, RelWithDebInfo -O2 -g,
# MinSizeRel -Os, from CMAKE_CXX_FLAGS_<CONFIG>), so FFCL_OPTIMIZATION_FLAGS applies to Release only. A custom
# build type gets it too, because CMake knows no flags for one and would otherwise compile at -O0.
#
# -O3, not -Ofast. -Ofast implies -ffinite-math-only, under which the compiler is allowed to assume that no
# value is NaN or infinite: std::isnan() and std::isfinite() are then folded to a constant and every NaN check
# in the caller (and in this library) silently stops working. Depth images and stereo disparities contain NaN
# routinely, so the default has to keep IEEE semantics. -O3 keeps the rest of the optimisation work; what it
# costs against -Ofast is measured in the README ("What the flags cost").
#
# -march=native is behind FFCL_NATIVE_ARCH and off by default. A binary built on a desktop with it does not run
# on an older or different CPU (a Jetson, a Graviton, a field laptop), which is the wrong default for a robot.
# Turning it on is a deployment decision: build on the target, or for its exact -march.
set(FFCL_WARNING_FLAGS
    -Wall
    -Wextra
    -Werror
    -Wpedantic
    -Wfloat-equal
    -Wshadow
    -Wfatal-errors
)

find_package(OpenMP REQUIRED)

if(FFCL_NATIVE_ARCH)
    message("Building for the host CPU (-march=native): the binary will not run on a different CPU")
    add_compile_options(-march=native)
endif()

if(FFCL_SANITIZE)
    message("Building with sanitizers: ${FFCL_SANITIZE}")
    # -fno-sanitize-recover=all turns a UBSan report into an abort instead of a warning on stderr, so a sanitizer
    # finding fails a test instead of scrolling past in the log.
    add_compile_options(-fsanitize=${FFCL_SANITIZE} -fno-omit-frame-pointer -fno-sanitize-recover=all -g)
    add_link_options(-fsanitize=${FFCL_SANITIZE})
endif()

# The warning set and the optimisation level for one target. The standard, the feature switches and OpenMP
# come from the `ffcl` target's PUBLIC usage requirements.
function(ffcl_apply_build_flags target)
    target_compile_options(${target} PRIVATE ${FFCL_WARNING_FLAGS})
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        target_compile_options(${target} PRIVATE -O0 -g -pg)
    elseif(CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo" OR CMAKE_BUILD_TYPE STREQUAL "MinSizeRel")
        # CMake supplies the per-configuration optimisation level.
    else()
        target_compile_options(${target} PRIVATE ${FFCL_OPTIMIZATION_FLAGS})
    endif()
endfunction()

# --- rapidjson ----------------------------------------------------------------
# The trees serialise to JSON with rapidjson, which is header-only: nothing of it is compiled. It is fetched
# here, pinned to a commit and checked against its hash, rather than kept in include/. Its headers are system
# includes, so their own warnings (clang reports several) never fail this project's -Werror build. Offline,
# point -DFETCHCONTENT_SOURCE_DIR_RAPIDJSON at a checkout. Without CMake, add its include/ directory to the
# include path.
include(FetchContent)
FetchContent_Declare(
    rapidjson
    URL https://github.com/Tencent/rapidjson/archive/297637bc0a0f00dc504dbc1a47ebdaa577f8ae19.zip
    URL_HASH SHA256=59c2919b6ce918dbc8336e904873806fa8acda9372dc9a8c43434accd79818b8
    # no CMakeLists.txt in include/: the sources are only downloaded, rapidjson's own tests and examples are
    # never configured
    SOURCE_SUBDIR include
)
FetchContent_MakeAvailable(rapidjson)
set(FFCL_RAPIDJSON_INCLUDE_DIR "${rapidjson_SOURCE_DIR}/include")
include_directories(SYSTEM "${FFCL_RAPIDJSON_INCLUDE_DIR}")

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
    include/ffcl/dbscan/TreeDBSCAN.hpp
    include/ffcl/dbscan/Options.hpp
    include/ffcl/hdbscan/HDBSCAN.hpp

    include/ffcl/search/Indexer.hpp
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
    include/ffcl/datastruct/tree/kdtree/KDNode.hpp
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

    include/ffcl/datastruct/bounds/Segment.hpp
    include/ffcl/datastruct/bounds/Box.hpp
    include/ffcl/datastruct/bounds/Ball.hpp

    include/ffcl/range_image.hpp
    include/ffcl/range_segmentation.hpp
    include/ffcl/datastruct/range_image/RangeImage.hpp
    include/ffcl/datastruct/range_image/SensorGeometry.hpp
    include/ffcl/datastruct/range_image/PinholeGeometry.hpp
    include/ffcl/datastruct/range_image/RangeGeometry.hpp
    include/ffcl/datastruct/range_image/PixelStencil.hpp
    include/ffcl/datastruct/range_image/PixelNeighbourhood.hpp
    include/ffcl/range_segmentation/RangeSegmentation.hpp

    include/ffcl/datastruct/matrix/PairwiseDistanceMatrix.hpp
    include/ffcl/datastruct/matrix/PairwiseDistanceMatrixDynamic.hpp
    include/ffcl/datastruct/UnionFind.hpp
    include/ffcl/datastruct/ConcurrentUnionFind.hpp
    include/ffcl/datastruct/grid/SparseGrid.hpp
    include/ffcl/datastruct/grid/CellStencil.hpp
    include/ffcl/datastruct/grid/CellAdjacency.hpp

    include/ffcl/common/Constraints.hpp
    include/ffcl/common/Views.hpp
    include/ffcl/common/Parallel.hpp
    include/ffcl/common/Json.hpp
    include/ffcl/common/Timer.hpp
    include/ffcl/common/algorithms/Sorting.hpp
    include/ffcl/common/algorithms/NthNearest.hpp
    include/ffcl/common/algorithms/RestartDriver.hpp
    include/ffcl/common/math/Arithmetic.hpp
    include/ffcl/common/math/Comparison.hpp
    include/ffcl/common/math/Infinity.hpp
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

add_library(${PROJECT_NAME} SHARED ${HEADER_FILES} ${SOURCE_FILES})
target_include_directories(${PROJECT_NAME} PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
                                                 "$<INSTALL_INTERFACE:include>")
target_include_directories(${PROJECT_NAME} SYSTEM PUBLIC "${FFCL_RAPIDJSON_INCLUDE_DIR}")
target_link_libraries(${PROJECT_NAME} PUBLIC OpenMP::OpenMP_CXX)
target_compile_options(${PROJECT_NAME} PUBLIC -std=c++${FFCL_CXX_STANDARD})
target_compile_definitions(${PROJECT_NAME} PUBLIC THREADS_ENABLED=$<BOOL:${THREADS_ENABLED}>
                                                 VERBOSE=$<BOOL:${VERBOSE}>
                                                 FFCL_VALIDATE_INPUT=$<BOOL:${FFCL_VALIDATE_INPUT}>)
ffcl_apply_build_flags(${PROJECT_NAME})

# A header-only library is only compiled where it is used, so the library build compiles every algorithm
# once, with float and double, dynamic and static extents, quantized range images and both sensor
# geometries. That is what "the library builds with clang++" checks. The object files are not linked into
# anything. It costs about half a minute of build time, which is the point: without it a clean library build
# parses the headers and instantiates almost nothing.
add_library(ffcl_compile_check OBJECT src/CompileCheck.cpp)
target_link_libraries(ffcl_compile_check PRIVATE ${PROJECT_NAME})
ffcl_apply_build_flags(ffcl_compile_check)

# =============================================================================
#  Test
# =============================================================================
# Fast functional unit tests. Everything here must stay cheap: the dataset-driven
# accuracy and performance measurements live in benchmark/.

if(MODE STREQUAL "gtest")
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz
        URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c
    )

    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    # The googletest and googlemock headers are system headers for the tests, so their own warnings never
    # become this project's -Werror failures.
    foreach(gtest_target gtest gtest_main gmock gmock_main)
        if(TARGET ${gtest_target})
            get_target_property(gtest_include_dirs ${gtest_target} INTERFACE_INCLUDE_DIRECTORIES)
            if(gtest_include_dirs)
                set_target_properties(${gtest_target} PROPERTIES INTERFACE_SYSTEM_INCLUDE_DIRECTORIES
                                                                 "${gtest_include_dirs}")
            endif()
        endif()
    endforeach()

    enable_testing()

    # One target per test translation unit, named after the file. The directory layout under
    # test/src mirrors include/ffcl so a header and its test are always in the same relative place.
    set(FFCL_TEST_SOURCES
    test/src/common/ConstraintsTest.cpp
    test/src/common/ViewsTest.cpp
    test/src/common/MdspanTest.cpp
    test/src/common/ParallelTest.cpp
    test/src/common/TimerTest.cpp
    test/src/common/algorithms/SortingTest.cpp
    test/src/common/algorithms/NthNearestTest.cpp
    test/src/common/algorithms/RadixSortTest.cpp
    test/src/common/algorithms/RestartDriverTest.cpp
    test/src/common/math/ArithmeticTest.cpp
    test/src/common/math/ComparisonTest.cpp
    test/src/common/math/InfinityTest.cpp
    test/src/common/math/linear_algebra/TransposeTest.cpp
    test/src/common/math/linear_algebra/TranslationTest.cpp
    test/src/common/math/random/DistributionsTest.cpp
    test/src/common/math/random/SamplingTest.cpp
    test/src/common/math/random/VosesAliasMethodTest.cpp
    test/src/common/math/statistics/StatisticsTest.cpp
    test/src/common/math/heuristics/DistancesTest.cpp
    test/src/common/math/heuristics/SilhouetteMethodTest.cpp

    test/src/datastruct/UnionFindTest.cpp
    test/src/datastruct/ConcurrentUnionFindTest.cpp
    test/src/datastruct/bounds/BoxTest.cpp
    test/src/datastruct/bounds/distance/BoundsDistanceTest.cpp
    test/src/datastruct/matrix/PairwiseDistanceMatrixTest.cpp
    test/src/datastruct/grid/SparseGridTest.cpp
    test/src/datastruct/grid/CellStencilTest.cpp
    test/src/datastruct/grid/CellAdjacencyTest.cpp
    test/src/datastruct/range_image/RangeImageTest.cpp
    test/src/datastruct/range_image/SensorGeometryTest.cpp
    test/src/datastruct/range_image/PinholeGeometryTest.cpp
    test/src/datastruct/range_image/PixelStencilTest.cpp
    test/src/datastruct/range_image/PixelNeighbourhoodTest.cpp
    test/src/datastruct/range_image/RangeImageFastMathTest.cpp

    test/src/datastruct/tree/kdtree/KDTreeTest.cpp
    test/src/datastruct/tree/kdtree/KDTreeAlgorithmsTest.cpp
    test/src/datastruct/tree/kdtree/policy/AxisSelectionPolicyTest.cpp
    test/src/datastruct/tree/kdtree/policy/SplittingRulePolicyTest.cpp
    test/src/datastruct/tree/kdtree/policy/MidpointRangeTest.cpp
    test/src/datastruct/tree/single_linkage_cluster_tree/SingleLinkageClusterTreeTest.cpp
    test/src/datastruct/tree/condensed_cluster_tree/CondensedClusterTreeTest.cpp
    test/src/datastruct/graph/spanning_tree/BoruvkasAlgorithmTest.cpp
    test/src/datastruct/graph/spanning_tree/ComponentShortestEdgesTest.cpp
    test/src/datastruct/graph/spanning_tree/MinimumSpanningTreeTest.cpp

    test/src/search/IndexerTest.cpp
    test/src/search/SearchTest.cpp
    test/src/search/SingleTreeTraverserTest.cpp
    test/src/search/buffer/UnsortedTest.cpp
    test/src/search/buffer/WithMemoryTest.cpp
    test/src/search/buffer/WithUnionFindTest.cpp
    test/src/search/buffer/EdgesBufferTest.cpp
    test/src/search/ClosestPairOfSamplesTest.cpp

    test/src/dbscan/DBSCANTest.cpp
    test/src/dbscan/GridDBSCANTest.cpp
    test/src/hdbscan/HDBSCANTest.cpp
    test/src/hdbscan/HDBSCANVerboseTest.cpp
    test/src/kmeans/KMeansTest.cpp
    test/src/kmeans/LloydTest.cpp
    test/src/kmedoids/KMedoidsTest.cpp
    test/src/kmedoids/FasterPAMTest.cpp
    test/src/kmedoids/PAMBuildTest.cpp
    test/src/range_segmentation/RangeSegmentationTest.cpp

    test/src/DegenerateInputTest.cpp
)

    foreach(test_source ${FFCL_TEST_SOURCES})
        get_filename_component(test_name ${test_source} NAME_WE)

        add_executable(${test_name} ${test_source})
        target_include_directories(${test_name} PRIVATE test/include test/include/base_fixtures)
        target_link_libraries(${test_name} PUBLIC GTest::gtest_main GTest::gmock_main ${PROJECT_NAME})
        ffcl_apply_build_flags(${test_name})
        add_test(${test_name} ${test_name})
        # Spinning OpenMP threads under `ctest -j` made threaded runs very slow.
        set_tests_properties(${test_name} PROPERTIES ENVIRONMENT "OMP_WAIT_POLICY=passive;OMP_NUM_THREADS=4")
    endforeach()

    set_tests_properties(
        SortingTest NthNearestTest RadixSortTest DistributionsTest SamplingTest VosesAliasMethodTest
        PROPERTIES LABELS "utilities"
    )

    # The non-finite check has to hold under -ffast-math, which folds std::isfinite away: this test is
    # built with it, whatever the build type.
    target_compile_options(RangeImageFastMathTest PRIVATE -O3 -ffast-math)
    set_tests_properties(
        ConstraintsTest ViewsTest ArithmeticTest ComparisonTest InfinityTest StatisticsTest DistancesTest
        SilhouetteMethodTest TransposeTest TranslationTest
        PROPERTIES LABELS "utilities"
    )
    set_tests_properties(
        MdspanTest ParallelTest TimerTest RestartDriverTest
        PROPERTIES LABELS "utilities"
    )
    set_tests_properties(
        UnionFindTest ConcurrentUnionFindTest BoxTest PairwiseDistanceMatrixTest BoundsDistanceTest SparseGridTest
        CellStencilTest CellAdjacencyTest RangeImageTest SensorGeometryTest PinholeGeometryTest PixelStencilTest
        RangeImageFastMathTest
        PixelNeighbourhoodTest
        PROPERTIES LABELS "datastruct"
    )
    set_tests_properties(
        KDTreeTest KDTreeAlgorithmsTest AxisSelectionPolicyTest SplittingRulePolicyTest MidpointRangeTest
        PROPERTIES LABELS "indexing"
    )
    set_tests_properties(
        SingleLinkageClusterTreeTest CondensedClusterTreeTest BoruvkasAlgorithmTest
        ComponentShortestEdgesTest
        PROPERTIES LABELS "datastruct"
    )
    set_tests_properties(
        IndexerTest SearchTest UnsortedTest WithMemoryTest WithUnionFindTest EdgesBufferTest
        ClosestPairOfSamplesTest
        PROPERTIES LABELS "search"
    )
    set_tests_properties(
        DBSCANTest HDBSCANTest HDBSCANVerboseTest KMeansTest KMedoidsTest PAMBuildTest RangeSegmentationTest DegenerateInputTest
        PROPERTIES LABELS "clustering"
    )
endif()

# =============================================================================
#  Benchmark
# =============================================================================
# Dataset-driven measurements of FFCL only. Nothing here is registered with CTest: these runs take
# minutes. The comparison against other libraries is the standalone project in
# benchmark_references/CMakeLists.txt.

if(MODE STREQUAL "benchmark")

    # The extents of the samples views the benchmark builds: "dynamic" (both counts at run time),
    # "static_features" (the feature count a compile-time constant) or "static" (both counts compile-time
    # constants; only the 10 000-sample datasets fit). See benchmark/include/ffcl/benchmark/Indexer.hpp.
    set(FFCL_BENCH_EXTENTS "dynamic" CACHE STRING "dynamic | static_features | static")
    if(FFCL_BENCH_EXTENTS STREQUAL "dynamic")
        set(FFCL_BENCH_EXTENTS_VALUE 0)
    elseif(FFCL_BENCH_EXTENTS STREQUAL "static_features")
        set(FFCL_BENCH_EXTENTS_VALUE 1)
    elseif(FFCL_BENCH_EXTENTS STREQUAL "static")
        set(FFCL_BENCH_EXTENTS_VALUE 2)
    else()
        message(FATAL_ERROR "FFCL_BENCH_EXTENTS must be dynamic, static_features or static")
    endif()
    message("Benchmark samples view extents: ${FFCL_BENCH_EXTENTS}")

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
    target_link_libraries(ffcl_benchmark PUBLIC ${PROJECT_NAME})
    ffcl_apply_build_flags(ffcl_benchmark)

    # The benchmark resolves the repository root from this definition, so it finds benchmark/bin/ from
    # any build directory (benchmark/build included).
    target_compile_definitions(ffcl_benchmark PRIVATE FFCL_REPO_ROOT="${CMAKE_SOURCE_DIR}"
                                                      FFCL_BENCH_EXTENTS=${FFCL_BENCH_EXTENTS_VALUE})
endif()

# =============================================================================
#  Fuzz
# =============================================================================
# libFuzzer needs clang and its own runtime, so the target is opt-in and never part of a normal build. It is
# header-only like the library: the target compiles the headers directly and does not link libffcl.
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
    target_link_libraries(ffcl_fuzz_clustering PRIVATE ${PROJECT_NAME})
    ffcl_apply_build_flags(ffcl_fuzz_clustering)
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
