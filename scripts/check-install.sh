#!/usr/bin/env bash
# Install FFCL to a scratch prefix, then build a small consumer against the installed package with
# `find_package(ffcl CONFIG REQUIRED)` and `target_link_libraries(... ffcl::ffcl)`. This is the check that the
# export really carries what a consumer needs: the include path, C++23, OpenMP and the three switches. A
# consumer that only sees the build tree (add_subdirectory, FetchContent) does not exercise any of it.
#
#   ./scripts/check-install.sh                 # the default compiler, Release
#   CXX=g++-16 ./scripts/check-install.sh      # with another compiler
#   ./scripts/check-install.sh -DTHREADS_ENABLED=true   # extra CMake arguments for the library build
#
# Everything is built under a scratch directory and removed afterwards; nothing lands in the repository.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

jobs=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
work="${TMPDIR:-/tmp}/ffcl-check-install"
prefix="$work/prefix"
build="$work/build"
consumer="$work/consumer"

rm -rf "$work"
mkdir -p "$prefix" "$consumer"

log="$work/install.log"
step() { echo "== $*"; }

step "configure, build and install the library"
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" "$@" >"$log" 2>&1 ||
    { tail -40 "$log"; exit 1; }
cmake --build "$build" -j "$jobs" >>"$log" 2>&1 || { tail -40 "$log"; exit 1; }
cmake --install "$build" >>"$log" 2>&1 || { tail -40 "$log"; exit 1; }

step "check the installed tree"
for expected in \
    include/ffcl.hpp \
    include/ffcl/kmeans/KMeans.hpp \
    include/ffcl/third_party/rapidjson/document.h \
    include/ffcl/third_party/rapidjson/writer.h \
    share/doc/ffcl/LICENSE; do
    [ -f "$prefix/$expected" ] || { echo "missing $prefix/$expected"; exit 1; }
done

config=$(find "$prefix" -name ffclConfig.cmake -print -quit)
version=$(find "$prefix" -name ffclConfigVersion.cmake -print -quit)
targets=$(find "$prefix" -name ffclTargets.cmake -print -quit)
library=$(find "$prefix" \( -name 'libffcl.so*' -o -name 'libffcl.dylib' -o -name 'ffcl.lib' \) -print -quit)
for file in "$config" "$version" "$targets" "$library"; do
    [ -n "$file" ] || { echo "the install tree is incomplete"; find "$prefix" -type f | sort; exit 1; }
done
echo "   ok: headers, rapidjson, LICENSE, $(basename "$library"), $(basename "$config")"

# An exported target that still points into the build tree works on this machine and nowhere else.
if grep -q "$PWD" "$targets" "$config"; then
    echo "an exported file points into the source or build tree:"
    grep -n "$PWD" "$targets" "$config"
    exit 1
fi
echo "   ok: no exported path points into the build tree"

# The consumer deliberately sets no standard of its own: the imported target has to supply C++23, the include
# path, OpenMP and the three definitions. It also builds with the project's warning set, so a rapidjson header
# that is not a system include would fail here.
cat >"$consumer/CMakeLists.txt" <<'EOF'
cmake_minimum_required(VERSION 3.14)

project(ffcl_consumer LANGUAGES CXX)

find_package(ffcl CONFIG REQUIRED)

add_executable(ffcl_consumer main.cpp)
target_link_libraries(ffcl_consumer PRIVATE ffcl::ffcl)

if(NOT MSVC)
    target_compile_options(ffcl_consumer PRIVATE -Wall -Wextra -Werror)
endif()
EOF

cat >"$consumer/main.cpp" <<'EOF'
#include <ffcl.hpp>

#include <cstddef>
#include <vector>

int main() {
    // The three switches the ffcl target exports. A consumer must not have to set them by hand.
#if !defined(THREADS_ENABLED) || !defined(VERBOSE) || !defined(FFCL_VALIDATE_INPUT)
#error "ffcl::ffcl did not export THREADS_ENABLED, VERBOSE and FFCL_VALIDATE_INPUT"
#endif
    // The standard and OpenMP come from the same target.
    static_assert(__cplusplus >= 202302L, "ffcl::ffcl did not export C++23");
#if !defined(_OPENMP)
#error "ffcl::ffcl did not export OpenMP"
#endif

    // Two tight blobs of four samples, row-major.
    auto              data       = std::vector<double>{0.0, 0.0, 0.1, 0.0, 0.0, 0.1, 0.1, 0.1,
                                                        5.0, 5.0, 5.1, 5.0, 5.0, 5.1, 5.1, 5.1};
    const std::size_t n_features = 2;

    // Fixed initial centroids, so the run is deterministic.
    auto kmeans = ffcl::KMeans<double>(2, std::vector<double>{0.0, 0.0, 5.0, 5.0});
    kmeans.fit(ffcl::make_samples_view(data, n_features));

    const auto labels = kmeans.predict(ffcl::make_samples_view(data, n_features));
    if (labels.size() != 8) {
        return 1;
    }
    for (std::size_t sample_index = 0; sample_index < 4; ++sample_index) {
        if (labels[sample_index] != labels[0]) {
            return 2;
        }
        if (labels[sample_index + 4] != labels[4]) {
            return 3;
        }
    }
    if (labels[0] == labels[4]) {
        return 4;
    }
    return 0;
}
EOF

step "configure and build the consumer against the installed package"
cmake -S "$consumer" -B "$consumer/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$prefix" \
    >"$work/consumer.log" 2>&1 || { tail -40 "$work/consumer.log"; exit 1; }
cmake --build "$consumer/build" -j "$jobs" >>"$work/consumer.log" 2>&1 || { tail -40 "$work/consumer.log"; exit 1; }

step "run the consumer"
"$consumer/build/ffcl_consumer"
echo "   ok: find_package(ffcl CONFIG REQUIRED) + ffcl::ffcl build and run"

rm -rf "$work"
echo "install check passed"
