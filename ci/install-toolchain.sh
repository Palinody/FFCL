#!/usr/bin/env bash
# Install one toolchain inside a CI job. Called with the compiler the job builds with:
#
#   ci/install-toolchain.sh g++          # the gcc:N container's own compiler, plus cmake and ninja
#   ci/install-toolchain.sh clang++-21   # clang 21 from apt.llvm.org, plus libstdc++ headers
#   ci/install-toolchain.sh clang++-21 libcxx   # the same, plus libc++ 21
#
# The gcc containers are Debian and carry git and the compiler; only the build tools are missing. The
# clang jobs run on the ubuntu-24.04 runner, which has git, cmake, ninja and python3 already.
set -euo pipefail

cxx=${1:?usage: install-toolchain.sh <c++ compiler> [libcxx]}

export DEBIAN_FRONTEND=noninteractive

# The gcc jobs run inside a `gcc:N` container as root; the clang jobs run on the bare runner as an
# unprivileged user. Use sudo only when it is needed and available.
if [ "$(id -u)" -eq 0 ]; then
    as_root() { "$@"; }
else
    as_root() { sudo "$@"; }
fi

apt_get() {
    as_root apt-get update -qq
    as_root apt-get install -y --no-install-recommends "$@"
}

case "$cxx" in
g++)
    apt_get cmake ninja-build python3
    ;;
g++-11)
    # The ubuntu-22.04 runner has g++ 11 already; only the build tools are missing.
    apt_get cmake ninja-build python3
    ;;
clang++-21)
    # build-essential brings the libstdc++ headers and the linker clang uses by default
    apt_get build-essential cmake ninja-build python3 wget gnupg ca-certificates lsb-release
    wget -qO /tmp/llvm.sh https://apt.llvm.org/llvm.sh
    as_root bash /tmp/llvm.sh 21
    apt_get clang-21 libomp-21-dev
    if [ "${2:-}" = "libcxx" ]; then
        apt_get libc++-21-dev libc++abi-21-dev
        # clang finds libc++'s headers through its own resource directory, which the distro package does
        # not always populate. Point it at the llvm-21 tree explicitly.
        libcxx_include=/usr/lib/llvm-21/include/c++/v1
        if [ ! -d "$libcxx_include" ]; then
            echo "libc++ headers not found at $libcxx_include" >&2
            exit 1
        fi
        echo "libc++ headers: $libcxx_include"
    fi
    ;;
*)
    echo "unknown compiler: $cxx" >&2
    exit 1
    ;;
esac

"$cxx" --version | head -1
cmake --version | head -1
