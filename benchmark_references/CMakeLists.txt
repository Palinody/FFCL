# Reference-library benchmark suite. Deliberately separate from the project's own CMakeLists: each
# library has its own dependency and build story, and a missing one must not break the others. The
# clones, the adapters, the scripts and the results all live under benchmark_references/.
#
#   cmake -B benchmark_references/build benchmark_references
#   cmake --build benchmark_references/build -j
#
# One executable per library, for two reasons:
#   * pdbscan and wangyiqiu hdbscan each vendor a different parlay scheduler; linking both into one
#     binary makes the scheduler singleton resolve to the wrong layout (observed: segfault).
#   * linking mlpack/armadillo into a shared binary measurably slows the nanoflann hot loop
#     (4-D kNN 0.68 -> 0.86 ms), so every library is measured in a clean binary.
#
# Each library can be switched off with -DREFBENCH_<LIB>=OFF to isolate a build problem.
cmake_minimum_required(VERSION 3.20)
project(ffcl_reference_bench CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -march=native")

find_package(OpenMP REQUIRED)

option(REFBENCH_NANOFLANN "build the nanoflann adapter" ON)
option(REFBENCH_FLANN "build the FLANN adapter" ON)
option(REFBENCH_PICO_TREE "build the pico_tree adapter" ON)
option(REFBENCH_MLPACK "build the mlpack adapter" ON)
option(REFBENCH_ARBORX "build the ArborX adapter" ON)
option(REFBENCH_CLUSTERING "build the Lallapallooza clustering adapter" ON)
option(REFBENCH_ELEOBERT "build the Eleobert dbscan adapter" ON)

# The clones sit next to this file, so the whole reference project is self-contained under
# benchmark_references/.
set(REFS "${CMAKE_CURRENT_SOURCE_DIR}")

# ---- nanoflann (header only) ----------------------------------------------------------------
if(REFBENCH_NANOFLANN AND EXISTS "${REFS}/nanoflann/include/nanoflann.hpp")
    add_executable(refbench_nanoflann src/refbench_nanoflann.cpp)
    target_include_directories(refbench_nanoflann PRIVATE "${REFS}/nanoflann/include")
    target_link_libraries(refbench_nanoflann PRIVATE OpenMP::OpenMP_CXX)
    message("refbench: nanoflann")
endif()

# ---- pico_tree (header only) ----------------------------------------------------------------
if(REFBENCH_PICO_TREE AND EXISTS "${REFS}/pico_tree/src/pico_tree/pico_tree/kd_tree.hpp")
    add_executable(refbench_pico_tree src/refbench_pico_tree.cpp)
    target_include_directories(refbench_pico_tree PRIVATE "${REFS}/pico_tree/src/pico_tree")
    target_link_libraries(refbench_pico_tree PRIVATE OpenMP::OpenMP_CXX)
    message("refbench: pico_tree")
endif()

# ---- FLANN (system) -------------------------------------------------------------------------
find_path(FLANN_INCLUDE_DIR flann/flann.hpp)
find_library(FLANN_LIBRARY flann_cpp)
if(REFBENCH_FLANN AND FLANN_INCLUDE_DIR AND FLANN_LIBRARY)
    add_executable(refbench_flann src/refbench_flann.cpp)
    target_link_libraries(refbench_flann PRIVATE ${FLANN_LIBRARY} lz4 OpenMP::OpenMP_CXX)
    message("refbench: flann")
endif()

# ---- mlpack (headers from the clone, armadillo + ensmallen from the system) -----------------
find_library(ARMADILLO_LIBRARY armadillo)
if(REFBENCH_MLPACK AND EXISTS "${REFS}/mlpack/src/mlpack/core.hpp" AND ARMADILLO_LIBRARY)
    add_executable(refbench_mlpack src/refbench_mlpack.cpp)
    target_include_directories(refbench_mlpack PRIVATE "${REFS}/mlpack/src")
    target_link_libraries(refbench_mlpack PRIVATE ${ARMADILLO_LIBRARY} blas lapack OpenMP::OpenMP_CXX)
    message("refbench: mlpack")
endif()

# ---- ArborX (installed prefix, Kokkos backend) ----------------------------------------------
if(REFBENCH_ARBORX AND EXISTS "${REFS}/install/include/ArborX/ArborX.hpp")
    # Kokkos needs its own CMake config for the compile definitions, not just the static libraries
    set(Kokkos_DIR "${REFS}/install/lib/cmake/Kokkos" CACHE PATH "" FORCE)
    find_package(Kokkos REQUIRED)
    set(ArborX_DIR "${REFS}/install/share/cmake/ArborX" CACHE PATH "" FORCE)
    find_package(ArborX REQUIRED)
    add_executable(refbench_arborx src/refbench_arborx.cpp src/glibc_c23_compat.cpp)
    # ArborX headers include each other by bare name, so every subdirectory must be on the path.
    target_include_directories(refbench_arborx PRIVATE "${REFS}/install/include/ArborX" "${REFS}/install/include")
    target_link_libraries(refbench_arborx PRIVATE ArborX::ArborX OpenMP::OpenMP_CXX)
    message("refbench: ArborX")
endif()

# ---- pdbscan (C API, bundled homegrown scheduler) -------------------------------------------
if(EXISTS "${REFS}/dbscan/include/dbscan/capi.h")
    add_executable(refbench_pdbscan src/refbench_pdbscan.cpp "${REFS}/dbscan/src/capi.cpp")
    target_include_directories(refbench_pdbscan PRIVATE "${REFS}/dbscan/include")
    target_compile_options(refbench_pdbscan PRIVATE -pthread)
    target_link_libraries(refbench_pdbscan PRIVATE pthread)
    message("refbench: pdbscan")
endif()

# ---- wangyiqiu hdbscan (headers + two sources, bundled parlay) ----------------------------------
if(EXISTS "${REFS}/hdbscan/include/hdbscan/hdbscan.h")
    add_executable(refbench_wangyiqiu
        src/refbench_wangyiqiu.cpp
        "${REFS}/hdbscan/src/hdbscan.cpp"
        "${REFS}/hdbscan/src/dendrogram.cpp")
    target_include_directories(refbench_wangyiqiu PRIVATE "${REFS}/hdbscan/include")
    target_compile_options(refbench_wangyiqiu PRIVATE -DHOMEGROWN -pthread)
    target_link_libraries(refbench_wangyiqiu PRIVATE pthread)
    message("refbench: wangyiqiu hdbscan")
endif()

# ---- Lallapallooza clustering (header only, C++20, citor thread pool) -------------------------
# The library is C++20 and wants its AVX2 kernels enabled explicitly; the rest of the project stays at
# C++17, so the standard is raised on this target only. citor is header-only and pinned next to the
# clone, which keeps the configure offline.
if(REFBENCH_CLUSTERING
   AND EXISTS "${REFS}/clustering/include/clustering/dbscan.h"
   AND EXISTS "${REFS}/citor/include/citor/thread_pool.h")
    add_executable(refbench_clustering src/refbench_clustering.cpp)
    target_include_directories(refbench_clustering PRIVATE
        "${REFS}/clustering/include"
        "${REFS}/citor/include")
    target_compile_features(refbench_clustering PRIVATE cxx_std_20)
    target_compile_options(refbench_clustering PRIVATE -mavx2 -mfma -DCLUSTERING_USE_AVX2 -pthread)
    target_link_libraries(refbench_clustering PRIVATE OpenMP::OpenMP_CXX pthread)
    message("refbench: clustering")
endif()

# ---- Eleobert dbscan (source + bundled nanoflann, 2-D and 3-D only) --------------------------
if(REFBENCH_ELEOBERT AND EXISTS "${REFS}/eleobert/dbscan.hpp")
    add_executable(refbench_eleobert src/refbench_eleobert.cpp "${REFS}/eleobert/dbscan.cpp")
    target_include_directories(refbench_eleobert PRIVATE
        "${REFS}/eleobert"
        "${REFS}/eleobert/vendor")
    target_compile_features(refbench_eleobert PRIVATE cxx_std_20)
    message("refbench: eleobert dbscan")
endif()
