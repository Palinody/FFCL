#!/usr/bin/env bash
# Install FFCL into a scratch prefix and build a project against it that only knows
# `find_package(ffcl CONFIG REQUIRED)` and `target_link_libraries(app PRIVATE ffcl::ffcl)`.
#
# This is the check that the export is complete: the include path, C++17, OpenMP and the
# THREADS_ENABLED / VERBOSE / FFCL_VALIDATE_INPUT definitions of the installed build all have to reach
# the consumer through the imported target, and the vendored rapidjson headers have to be installed
# with the rest (a public header includes them).
#
#   ./scripts/check-install.sh                                  # Release, the default compiler
#   CXX=g++-16 ./scripts/check-install.sh -DTHREADS_ENABLED=true
#   CXX=clang++-21 ./scripts/check-install.sh -DFFCL_SANITIZE=address,undefined
#
# The extra arguments go to FFCL's configure line. The consumer is configured from the installed
# package alone, so nothing of the source or build tree may leak into it.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

cxx=${CXX:-c++}
work=$(mktemp -d "${TMPDIR:-/tmp}/ffcl-install-check.XXXXXX")
trap 'rm -rf "$work"' EXIT

prefix="$work/prefix"
build="$work/build"
consumer="$work/consumer"

echo "== configure and build FFCL with $cxx"
cmake -S . -B "$build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$cxx" \
    -DCMAKE_INSTALL_PREFIX="$prefix" \
    "$@" >"$work/configure.log" 2>&1 || {
    tail -40 "$work/configure.log"
    exit 1
}
cmake --build "$build" -j "$(nproc 2>/dev/null || echo 4)" >"$work/build.log" 2>&1 || {
    tail -40 "$work/build.log"
    exit 1
}

echo "== install into $prefix"
cmake --install "$build" >"$work/install.log" 2>&1 || {
    tail -40 "$work/install.log"
    exit 1
}

echo "== check the installed tree"
for required in \
    "include/ffcl.hpp" \
    "include/ffcl/kmeans.hpp" \
    "include/ffcl/third_party/rapidjson/document.h" \
    "lib/cmake/ffcl/ffclConfig.cmake" \
    "lib/cmake/ffcl/ffclConfigVersion.cmake" \
    "lib/cmake/ffcl/ffclTargets.cmake"; do
    if [ ! -e "$prefix/$required" ]; then
        echo "missing from the install tree: $required"
        find "$prefix" -maxdepth 3 | sort
        exit 1
    fi
done

# An exported target that still names the build or source directory works only on the machine that
# built it.
if grep -rn "$(pwd)\|$build" "$prefix/lib/cmake/ffcl" >"$work/leak.log" 2>&1; then
    echo "an exported path points into the source or build tree:"
    cat "$work/leak.log"
    exit 1
fi

# A sanitizer build of FFCL is a sanitizer library: the consumer's own translation units and link have
# to be built with the same sanitizers, or the runtime is missing at link time.
sanitize=""
for argument in "$@"; do
    case "$argument" in
    -DFFCL_SANITIZE=*) sanitize="${argument#-DFFCL_SANITIZE=}" ;;
    esac
done
consumer_sanitize=()
if [ -n "$sanitize" ]; then
    consumer_sanitize+=(-DCMAKE_CXX_FLAGS="-fsanitize=$sanitize" -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=$sanitize")
fi

echo "== build the consumer against the installed package"
mkdir -p "$consumer"
cat >"$consumer/CMakeLists.txt" <<'EOF'
cmake_minimum_required(VERSION 3.14)
project(ffcl_consumer LANGUAGES CXX)

find_package(ffcl CONFIG REQUIRED)

add_executable(app main.cpp)
target_link_libraries(app PRIVATE ffcl::ffcl)
EOF

cat >"$consumer/main.cpp" <<'EOF'
// A consumer of an installed FFCL: it includes a public header, a header that reaches the vendored
// rapidjson, and it uses the switches the exported target has to carry.
#include <ffcl/common/RapidJson.hpp>
#include <ffcl/kmeans.hpp>

#include <cstddef>
#include <vector>

#if __cplusplus < 201703L
#error "the exported target did not ask for C++17"
#endif

#if !defined(THREADS_ENABLED)
#error "THREADS_ENABLED did not reach the consumer"
#endif

#if !defined(VERBOSE)
#error "VERBOSE did not reach the consumer"
#endif

#if !defined(FFCL_VALIDATE_INPUT)
#error "FFCL_VALIDATE_INPUT did not reach the consumer"
#endif

int main() {
    // one centroid over two samples: the fit has to return their mean
    auto       samples = std::vector<double>{0.0, 2.0};
    auto       kmeans  = ffcl::KMeans<double>(1);
    const auto centroids =
        kmeans.set_options(ffcl::KMeans<double>::Options().max_iter(50).tolerance(0.0))
            .fit(samples.begin(), samples.end(), 1);

    if (centroids.size() != 1 || centroids[0] < 0.99 || centroids[0] > 1.01) {
        return 1;
    }

    // the vendored third-party header is installed and usable
    auto document = rapidjson::Document{};
    document.SetObject();

    return 0;
}
EOF

cmake -S "$consumer" -B "$consumer/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$cxx" \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_PREFIX_PATH="$prefix" \
    "${consumer_sanitize[@]}" >"$work/consumer-configure.log" 2>&1 || {
    tail -40 "$work/consumer-configure.log"
    exit 1
}
cmake --build "$consumer/build" -j "$(nproc 2>/dev/null || echo 4)" >"$work/consumer-build.log" 2>&1 || {
    tail -40 "$work/consumer-build.log"
    exit 1
}

echo "== check the consumer's flags"
python3 - "$consumer/build/compile_commands.json" "$*" <<'PY'
import json, sys

path, extra = sys.argv[1], sys.argv[2]
command = json.load(open(path))[0]["command"]

# every usage requirement the package promises, on the consumer's own compile line
# the standard itself is checked by the #if __cplusplus in main.cpp: the compiler only adds -std
# when its default is older than C++17
required = ["-fopenmp", "-DTHREADS_ENABLED=", "-DVERBOSE=", "-DFFCL_VALIDATE_INPUT="]
if "THREADS_ENABLED=true" in extra:
    required.append("-DTHREADS_ENABLED=true")
if "FFCL_VALIDATE_INPUT=OFF" in extra:
    required.append("-DFFCL_VALIDATE_INPUT=0")
if "FFCL_SANITIZE=" in extra:
    required.append("-fsanitize=")

missing = [flag for flag in required if flag not in command]
if missing:
    sys.exit(f"the consumer's compile line is missing {', '.join(missing)}\n  {command}")

print(f"   ok: {' '.join(required)}")
PY

echo "== run the consumer"
"$consumer/build/app"

echo "the installed package is usable with find_package(ffcl CONFIG REQUIRED)"
