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
#    unit tests:  cmake -B test/build -DMODE=gtest .      && cmake --build test/build && ctest --test-dir test/build
#    benchmark:   cmake -B benchmark/build -DMODE=benchmark . && cmake --build benchmark/build
#                 ./benchmark/build/ffcl_benchmark all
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
#    -DFFCL_NATIVE_ARCH=ON   add -march=native (off by default: a binary built here must run on a
#                            Jetson or another robot computer, not only on the build host)
#    -DFFCL_SANITIZE=address,undefined  build the library, tests and benchmark with ASan and UBSan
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
set(FFCL_SANITIZE "" CACHE STRING "Sanitizers to build with, e.g. 'address,undefined'. Empty: none.")
# The optimisation level of a Release build. -O3 is the default; -Ofast is what this project used to
# ship and is kept reachable only so the cost of the change can be re-measured. Do not use -Ofast for a
# deployment build: it turns off IEEE NaN and infinity semantics (see the comment below).
set(FFCL_OPTIMIZATION_FLAGS "-O3" CACHE STRING "Optimisation flags for Release builds")

# --- compiler flags --------------------------------------------------------
# Every build type except Debug gets the standard, the warning set and OpenMP. Only Debug is special:
# it keeps -O0 -g -pg and no optimisation flags at all.
#
# The optimisation level is CMake's own per-configuration flag (Release -O3, RelWithDebInfo -O2 -g,
# MinSizeRel -Os, from CMAKE_CXX_FLAGS_<CONFIG>), so FFCL_OPTIMIZATION_FLAGS applies to Release only.
# A custom build type gets it too, because CMake knows no flags for one and would otherwise compile at
# -O0. RelWithDebInfo is the usual ROS 2 / colcon build type; before this split it fell through the
# if/elseif and was built without -std, without OpenMP and without the warnings.
#
# -O3, not -Ofast. -Ofast implies -ffinite-math-only, under which the compiler is allowed to assume
# that no value is NaN or infinite: std::isnan() and std::isfinite() are then folded to a constant and
# every NaN check in the caller (and in this library) silently stops working. Depth images and stereo
# disparities contain NaN routinely, so the default has to keep IEEE semantics. -O3 keeps the rest of
# the optimisation work; what it costs against -Ofast is measured in the README
# ("What the flags cost").
#
# -march=native is behind FFCL_NATIVE_ARCH and off by default. A binary built on a desktop with it
# does not run on an older or different CPU (a Jetson, a Graviton, a field laptop), which is the wrong
# default for a robot. Turning it on is a deployment decision: build on the target, or for its exact
# -march.
set(FFCL_WARNING_FLAGS
    -Wall
    -Wextra
    -Werror
    -Wpedantic
    -Wfloat-equal
    -Wshadow
    -Wfatal-errors
)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # the vendored rapidjson carries `#pragma GCC diagnostic ignored` groups clang does not know
    list(APPEND FFCL_WARNING_FLAGS -Wno-unknown-warning-option)
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    message("Building in Debug mode")
    add_compile_options(-std=c++17 -g -pg -O0)
elseif(CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo" OR CMAKE_BUILD_TYPE STREQUAL "MinSizeRel")
    message("Building in ${CMAKE_BUILD_TYPE} mode: the optimisation level comes from CMake")
    add_compile_options(-std=c++17 ${FFCL_WARNING_FLAGS})
else()
    message("Building in ${CMAKE_BUILD_TYPE} mode")
    add_compile_options(-std=c++17 ${FFCL_OPTIMIZATION_FLAGS} ${FFCL_WARNING_FLAGS})
endif()

# On macOS, Homebrew keeps libomp out of the default search paths. Hint its prefix so FindOpenMP
# finds it under AppleClang without manual flags.
if(APPLE AND NOT DEFINED OpenMP_ROOT AND NOT DEFINED ENV{OpenMP_ROOT})
    foreach(_omp_prefix IN ITEMS "/opt/homebrew/opt/libomp" "/usr/local/opt/libomp")
        if(EXISTS "${_omp_prefix}/include/omp.h")
            list(APPEND CMAKE_PREFIX_PATH "${_omp_prefix}")
            set(OpenMP_ROOT "${_omp_prefix}")
            break()
        endif()
    endforeach()
endif()

find_package(OpenMP REQUIRED)

if(FFCL_NATIVE_ARCH)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
        message("Building for the host CPU (-mcpu=native): the binary will not run on a different CPU")
        add_compile_options(-mcpu=native)
    else()
        message("Building for the host CPU (-march=native): the binary will not run on a different CPU")
        add_compile_options(-march=native)
    endif()
endif()

if(FFCL_SANITIZE)
    message("Building with sanitizers: ${FFCL_SANITIZE}")
    # -fno-sanitize-recover=all turns a UBSan report into an abort instead of a warning on stderr, so a
    # sanitizer finding fails a test instead of scrolling past in the log.
    add_compile_options(-fsanitize=${FFCL_SANITIZE} -fno-omit-frame-pointer -fno-sanitize-recover=all -g)
    add_link_options(-fsanitize=${FFCL_SANITIZE})
endif()

if(VERBOSE)
    add_definitions(-DVERBOSE=true)
else()
    add_definitions(-DVERBOSE=false)
endif()

if(THREADS_ENABLED)
    add_definitions(-DTHREADS_ENABLED=true)
else()
    add_definitions(-DTHREADS_ENABLED=false)
endif()

include_directories(include)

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
    include/ffcl/hdbscan/HDBSCAN.hpp

    include/ffcl/search/Search.hpp
    include/ffcl/search/TreeTraverser.hpp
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

    include/ffcl/common/Utils.hpp
    include/ffcl/common/Parallel.hpp
    include/ffcl/common/IteratorRange.hpp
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
target_link_libraries(${PROJECT_NAME} PUBLIC OpenMP::OpenMP_CXX)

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

    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
    )

    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    enable_testing()

    include_directories(test/include test/include/base_fixtures)

    # One target per test translation unit, named after the file. The directory layout under
    # test/src mirrors include/ffcl so a header and its test are always in the same relative place.
    set(FFCL_TEST_SOURCES
        test/src/common/UtilsTest.cpp
        test/src/common/math/ArithmeticTest.cpp
        test/src/common/math/ComparisonTest.cpp
        test/src/common/math/InfinityTest.cpp
        test/src/common/IteratorRangeTest.cpp
        test/src/common/algorithms/SortingTest.cpp
        test/src/common/algorithms/NthNearestTest.cpp
        test/src/common/algorithms/RadixSortTest.cpp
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
        test/src/datastruct/IntervalTest.cpp
        test/src/datastruct/vector/FeaturesVectorTest.cpp
        test/src/datastruct/vector/SmallVectorTest.cpp
        test/src/datastruct/vector/FeaturesMaskTest.cpp
        test/src/datastruct/matrix/PairwiseDistanceMatrixTest.cpp
        test/src/datastruct/bounds/distance/BoundsDistanceTest.cpp
        test/src/datastruct/grid/SparseGridTest.cpp
        test/src/datastruct/grid/CellStencilTest.cpp
        test/src/datastruct/grid/CellAdjacencyTest.cpp

        test/src/datastruct/tree/kdtree/KDTreeTest.cpp
        test/src/datastruct/tree/kdtree/KDTreeAlgorithmsTest.cpp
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
        test/src/kmeans/KMeansTest.cpp
        test/src/kmedoids/KMedoidsTest.cpp

        test/src/DegenerateInputTest.cpp
    )

    foreach(test_source ${FFCL_TEST_SOURCES})
        get_filename_component(test_name ${test_source} NAME_WE)

        add_executable(${test_name} ${test_source})
        target_link_libraries(${test_name} PUBLIC GTest::gtest_main GTest::gmock_main OpenMP::OpenMP_CXX)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            # GoogleTest's TYPED_TEST_SUITE(Suite, Types) omits the trailing variadic argument.
            target_compile_options(${test_name} PRIVATE -Wno-unknown-warning-option -Wno-variadic-macro-arguments-omitted)
        endif()
        add_test(${test_name} ${test_name})
    endforeach()

    set_tests_properties(
        SortingTest NthNearestTest RadixSortTest DistributionsTest SamplingTest VosesAliasMethodTest
        PROPERTIES LABELS "utilities"
    )
    set_tests_properties(
        UtilsTest IteratorRangeTest StatisticsTest DistancesTest SilhouetteMethodTest TransposeTest TranslationTest
        ArithmeticTest ComparisonTest InfinityTest
        PROPERTIES LABELS "utilities"
    )
    set_tests_properties(
        UnionFindTest ConcurrentUnionFindTest IntervalTest FeaturesVectorTest SmallVectorTest FeaturesMaskTest
        PairwiseDistanceMatrixTest BoundsDistanceTest SparseGridTest CellStencilTest CellAdjacencyTest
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
        SearchTest UnsortedTest WithMemoryTest WithUnionFindTest EdgesBufferTest ClosestPairOfSamplesTest
        PROPERTIES LABELS "search"
    )
    set_tests_properties(
        DBSCANTest HDBSCANTest KMeansTest KMedoidsTest DegenerateInputTest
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
    include_directories(benchmark/include)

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

    target_link_libraries(ffcl_benchmark PUBLIC ${PROJECT_NAME} OpenMP::OpenMP_CXX)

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
    target_link_libraries(ffcl_fuzz_clustering PRIVATE OpenMP::OpenMP_CXX)
    target_compile_options(
        ffcl_fuzz_clustering
        PRIVATE
            -fsanitize=fuzzer,address,undefined
            -fno-omit-frame-pointer
            -fno-sanitize-recover=all
            -g
            # the vendored rapidjson carries `#pragma GCC diagnostic ignored` groups clang does not know
            -Wno-unknown-warning-option
    )
    target_link_options(ffcl_fuzz_clustering PRIVATE -fsanitize=fuzzer,address,undefined)
endif()
