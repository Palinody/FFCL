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
#  Options:
#    -DVERBOSE=true          print per-stage timings
#    -DTHREADS_ENABLED=true  parallelise the independent loops with OpenMP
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

# The library needs C++23. `std::mdspan` arrived in the standard library with GCC 16 (GCC 15 has no <mdspan>
# header at all), and the interfaces are written against it. `std::submdspan` and `std::inplace_vector` are
# C++26, so a row is a `std::span` and the library keeps its own small vector.
set(FFCL_CXX_STANDARD "23" CACHE STRING "C++ standard the library is built with (23 or 26)")

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    message("Building in Debug mode")
    add_compile_options(-std=c++${FFCL_CXX_STANDARD} -g -pg -O0)
elseif(CMAKE_BUILD_TYPE STREQUAL "Release")
    message("Building in Release mode")
    add_compile_options(
        -std=c++${FFCL_CXX_STANDARD}
        -Ofast
        -march=native
        -Wall
        -Wextra
        -Werror
        -Wpedantic
        -Wfloat-equal
        -Wshadow
        -Wfatal-errors
        -fopenmp
    )
endif()

find_package(OpenMP REQUIRED)

option(VERBOSE "Print the per-stage timings (tree build, MST, full pipeline)" OFF)
option(THREADS_ENABLED "Parallelise the independent loops with OpenMP" OFF)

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

    include/ffcl/range_image.hpp
    include/ffcl/range_segmentation.hpp
    include/ffcl/datastruct/range_image/RangeImage.hpp
    include/ffcl/datastruct/range_image/SensorGeometry.hpp
    include/ffcl/datastruct/range_image/PixelStencil.hpp
    include/ffcl/datastruct/range_image/PixelNeighbourhood.hpp
    include/ffcl/range_segmentation/RangeSegmentation.hpp

    include/ffcl/common/Utils.hpp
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
        test/src/common/ConstraintsTest.cpp
        test/src/common/ViewsTest.cpp
        test/src/common/algorithms/SortingTest.cpp
        test/src/common/algorithms/NthNearestTest.cpp
        test/src/common/algorithms/RadixSortTest.cpp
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
        test/src/datastruct/IntervalTest.cpp
        test/src/datastruct/vector/FeaturesVectorTest.cpp
        test/src/datastruct/vector/SmallVectorTest.cpp
        test/src/datastruct/vector/FeaturesMaskTest.cpp
        test/src/datastruct/matrix/PairwiseDistanceMatrixTest.cpp
        test/src/datastruct/bounds/distance/BoundsDistanceTest.cpp
        test/src/datastruct/grid/SparseGridTest.cpp
        test/src/datastruct/grid/CellStencilTest.cpp
        test/src/datastruct/grid/CellAdjacencyTest.cpp
        test/src/datastruct/range_image/RangeImageTest.cpp
        test/src/datastruct/range_image/SensorGeometryTest.cpp
        test/src/datastruct/range_image/PixelStencilTest.cpp
        test/src/datastruct/range_image/PixelNeighbourhoodTest.cpp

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
        test/src/range_segmentation/RangeSegmentationTest.cpp
    )

    foreach(test_source ${FFCL_TEST_SOURCES})
        get_filename_component(test_name ${test_source} NAME_WE)

        add_executable(${test_name} ${test_source})
        target_link_libraries(${test_name} PUBLIC GTest::gtest_main GTest::gmock_main OpenMP::OpenMP_CXX)
        add_test(${test_name} ${test_name})
    endforeach()

    set_tests_properties(
        SortingTest NthNearestTest RadixSortTest DistributionsTest SamplingTest VosesAliasMethodTest
        PROPERTIES LABELS "utilities"
    )
    set_tests_properties(
        UtilsTest ConstraintsTest ViewsTest StatisticsTest DistancesTest SilhouetteMethodTest
        ArithmeticTest ComparisonTest InfinityTest TransposeTest TranslationTest
        PROPERTIES LABELS "utilities"
    )
    set_tests_properties(
        UnionFindTest ConcurrentUnionFindTest IntervalTest FeaturesVectorTest SmallVectorTest FeaturesMaskTest
        PairwiseDistanceMatrixTest BoundsDistanceTest SparseGridTest CellStencilTest CellAdjacencyTest
        RangeImageTest SensorGeometryTest PixelStencilTest PixelNeighbourhoodTest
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
        DBSCANTest HDBSCANTest KMeansTest KMedoidsTest RangeSegmentationTest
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

    # Single-dataset driver, used for ad-hoc timings.
    add_executable(BoruvkasRunner benchmark/src/tools/BoruvkasRunner.cpp)
    target_link_libraries(BoruvkasRunner PUBLIC ${PROJECT_NAME} OpenMP::OpenMP_CXX)
    target_compile_definitions(BoruvkasRunner PRIVATE FFCL_REPO_ROOT="${CMAKE_SOURCE_DIR}")
endif()
