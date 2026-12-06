#!/bin/bash
# Fetches and builds everything the reference adapters under benchmark_references/ need.
#
#   benchmark_references/scripts/install_references.sh [options]
#
# The clones, the installed prefix and the virtual environment are all gitignored, so a fresh
# checkout has none of them. Every step is skipped when its result is already there, which makes the
# script safe to re-run; a step that cannot finish stops the script instead of leaving a half
# installed tree behind.
#
# Options:
#   --dry-run        print the commands instead of running them
#   --apt            install missing system packages with sudo apt-get
#   --jobs N, -j N   parallel build jobs (default: nproc)
#   --prefix DIR     install prefix for Kokkos and ArborX (default: benchmark_references/install)
#   --skip-python    do not create the Python virtual environment
#   --no-verify      do not configure benchmark_references/build at the end
#   -h, --help       this text
#
# Kokkos and ArborX are compiled from source and take a long time: tens of minutes on a laptop, and
# the ArborX build is the expensive half. Everything else is a clone or a system package.
set -euo pipefail

REFS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="$REFS/install"
VENV="$REFS/.venv"
JOBS="$(nproc 2>/dev/null || echo 4)"
DRY_RUN=false
USE_APT=false
SKIP_PYTHON=false
VERIFY=true

# Pinned to the revisions the committed tables were measured with, so a re-run reproduces them.
NANOFLANN_REF=v1.9.0
PICO_TREE_REF=3796726a862bc23887746b93a925eac55c36638f
MLPACK_REF=4.7.0
KOKKOS_REF=5.3.0
ARBORX_REF=1fc2cc9dbb09197a3b1e22b90fc5934495329d2a  # 2.1.99
PDBSCAN_REF=5c7fdd568e4f0fc0327280bc4a78c994fefb571e  # v1.0.0
WANGYIQIU_HDBSCAN_REF=e120dcfbd20283542d5bcd359cf6a1c10296058b

# FLANN and armadillo are linked; ensmallen is the header mlpack needs and lz4 is FLANN's.
APT_PACKAGES="libflann-dev libarmadillo-dev libensmallen-dev liblz4-dev libblas-dev liblapack-dev"

step() { printf '\n==> %s\n' "$*"; }
info() { printf '    %s\n' "$*"; }
die() {
    printf '\nerror: %s\n' "$*" >&2
    exit 1
}

run() {
    if $DRY_RUN; then
        printf '    + %s\n' "$*"
        return 0
    fi
    "$@"
}

usage() {
    sed -n '2,21p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

# clone_at <name> <url> <ref> <marker file> [submodules]
#
# The marker is the file the reference CMakeLists.txt tests for, so "already there" means exactly
# "the adapter will build". A directory without the marker is a broken clone and is reported rather
# than silently reused.
clone_at() {
    local name="$1" url="$2" ref="$3" marker="$4" submodules="${5:-no}"
    local dir="$REFS/$name"

    if [ -e "$dir/$marker" ]; then
        info "$name: present, skipping"
        return
    fi
    if [ -e "$dir" ]; then
        die "$name: $dir exists but $marker is missing.
       Remove the directory and re-run, or check out the right revision by hand."
    fi

    step "$name: $url at $ref"
    if $DRY_RUN; then
        info "+ git init $dir"
        info "+ git -C $dir fetch --depth 1 origin $ref && git -C $dir checkout FETCH_HEAD"
        if [ "$submodules" = yes ]; then
            info "+ git -C $dir submodule update --init --recursive"
        fi
        return
    fi

    git init --quiet "$dir"
    git -C "$dir" remote add origin "$url"
    git -C "$dir" fetch --quiet --depth 1 origin "$ref" ||
        die "$name: cannot fetch $ref from $url"
    git -C "$dir" checkout --quiet FETCH_HEAD
    if [ "$submodules" = yes ]; then
        git -C "$dir" submodule update --init --recursive --depth 1 ||
            die "$name: cannot fetch its submodules"
    fi
    [ -e "$dir/$marker" ] || die "$name: $marker is still missing after the clone"
}

check_tools() {
    step "checking the build tools"
    local missing=()
    for tool in git cmake g++ python3; do
        command -v "$tool" >/dev/null 2>&1 || missing+=("$tool")
    done
    if [ ${#missing[@]} -gt 0 ]; then
        die "missing tools: ${missing[*]}
       sudo apt-get install -y build-essential cmake git python3-venv"
    fi
    info "git, cmake, g++ and python3 are present"
}

check_system_packages() {
    step "checking the system packages"
    if ! command -v dpkg-query >/dev/null 2>&1; then
        info "dpkg-query is not available, cannot check $APT_PACKAGES"
        return
    fi

    local missing=()
    local pkg
    for pkg in $APT_PACKAGES; do
        if dpkg-query -W -f='${Status}' "$pkg" 2>/dev/null | grep -q "install ok installed"; then
            info "$pkg: installed"
        else
            missing+=("$pkg")
        fi
    done
    [ ${#missing[@]} -eq 0 ] && return

    if $USE_APT; then
        step "installing ${missing[*]}"
        run sudo apt-get install -y "${missing[@]}"
        return
    fi
    die "missing system packages: ${missing[*]}
       FLANN, armadillo and ensmallen are what the adapters need.
       Install them with:
           sudo apt-get install -y ${missing[*]}
       or re-run this script with --apt."
}

install_kokkos() {
    local marker="$PREFIX/lib/cmake/Kokkos/KokkosConfig.cmake"
    if [ -e "$marker" ]; then
        info "Kokkos: installed in $PREFIX, skipping"
        return
    fi
    step "Kokkos $KOKKOS_REF: configure, build, install into $PREFIX (slow)"
    run cmake -S "$REFS/kokkos" -B "$REFS/kokkos/build" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$PREFIX" \
        -DKokkos_ENABLE_OPENMP=ON \
        -DKokkos_ENABLE_SERIAL=ON \
        -DKokkos_ENABLE_TESTS=OFF \
        -DKokkos_ENABLE_EXAMPLES=OFF \
        -DKokkos_ENABLE_BENCHMARKS=OFF \
        -DKokkos_ARCH_NATIVE=ON
    run cmake --build "$REFS/kokkos/build" -j "$JOBS"
    run cmake --install "$REFS/kokkos/build"
    if ! $DRY_RUN && [ ! -e "$marker" ]; then
        die "Kokkos built but $marker is missing; the install prefix is wrong"
    fi
}

install_arborx() {
    local marker="$PREFIX/include/ArborX/ArborX.hpp"
    if [ -e "$marker" ]; then
        info "ArborX: installed in $PREFIX, skipping"
        return
    fi
    if ! $DRY_RUN && [ ! -e "$PREFIX/lib/cmake/Kokkos/KokkosConfig.cmake" ]; then
        die "ArborX needs Kokkos in $PREFIX first; the Kokkos step did not finish"
    fi
    step "ArborX $ARBORX_REF: configure, build, install into $PREFIX (slow)"
    run cmake -S "$REFS/ArborX" -B "$REFS/ArborX/build" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$PREFIX" \
        -DKokkos_DIR="$PREFIX/lib/cmake/Kokkos" \
        -DARBORX_ENABLE_TESTS=OFF \
        -DARBORX_ENABLE_EXAMPLES=OFF \
        -DARBORX_ENABLE_BENCHMARKS=OFF
    run cmake --build "$REFS/ArborX/build" -j "$JOBS"
    run cmake --install "$REFS/ArborX/build"
    if ! $DRY_RUN && [ ! -e "$marker" ]; then
        die "ArborX built but $marker is missing; the install prefix is wrong"
    fi
}

install_python() {
    step "Python references: numpy, scipy, scikit-learn, hdbscan in $VENV"
    if [ -x "$VENV/bin/python" ] &&
        "$VENV/bin/python" -c "import numpy, scipy, sklearn, hdbscan" 2>/dev/null; then
        info "all four import, skipping"
        return
    fi
    if $DRY_RUN; then
        info "+ python3 -m venv $VENV"
        info "+ $VENV/bin/python -m pip install numpy scipy scikit-learn hdbscan"
        return
    fi
    if [ ! -x "$VENV/bin/python" ]; then
        python3 -m venv "$VENV" ||
            die "cannot create $VENV; install python3-venv and re-run"
    fi
    "$VENV/bin/python" -m pip install --quiet --upgrade pip
    "$VENV/bin/python" -m pip install --quiet numpy scipy scikit-learn hdbscan ||
        die "pip could not install the Python references"
    "$VENV/bin/python" -c "import numpy, scipy, sklearn, hdbscan" ||
        die "the venv exists but the packages do not import"
}

# Configure the reference project and read back which adapters its CMakeLists.txt picked up. This is
# the only check that covers all seven libraries at once, and it is how a missing one is caught.
verify() {
    step "configuring benchmark_references/build to check what was found"
    if $DRY_RUN; then
        info "+ cmake -S $REFS -B $REFS/build"
        return
    fi
    mkdir -p "$REFS/build"
    local log="$REFS/build/configure.log"
    if ! cmake -S "$REFS" -B "$REFS/build" >"$log" 2>&1; then
        tail -n 20 "$log" >&2
        die "the reference project does not configure; the full log is $log"
    fi

    # The CMakeLists.txt prints one "refbench: <library>" line per adapter it manages to set up.
    local pairs=(
        "nanoflann:refbench: nanoflann"
        "flann:refbench: flann"
        "pico_tree:refbench: pico_tree"
        "mlpack:refbench: mlpack"
        "arborx:refbench: ArborX"
        "pdbscan:refbench: pdbscan"
        "wangyiqiu hdbscan:refbench: wangyiqiu hdbscan"
    )
    local missing=()
    local pair name message
    for pair in "${pairs[@]}"; do
        name="${pair%%:*}"
        message="${pair#*:}"
        if grep -qxF "$message" "$log"; then
            info "adapter $name: found"
        else
            missing+=("$name")
        fi
    done
    if [ ${#missing[@]} -gt 0 ]; then
        die "these adapters were not found: ${missing[*]}
       See $log; the reference build would silently skip them."
    fi
    info "all seven adapters found"
}

main() {
    while [ $# -gt 0 ]; do
        case "$1" in
            --dry-run) DRY_RUN=true ;;
            --apt) USE_APT=true ;;
            --skip-python) SKIP_PYTHON=true ;;
            --no-verify) VERIFY=false ;;
            --jobs | -j)
                JOBS="${2:?--jobs needs a number}"
                shift
                ;;
            --prefix)
                PREFIX="${2:?--prefix needs a directory}"
                shift
                ;;
            -h | --help)
                usage
                exit 0
                ;;
            *)
                usage >&2
                die "unknown option: $1"
                ;;
        esac
        shift
    done

    printf 'FFCL reference libraries\n'
    printf '  repository: %s\n' "$REFS"
    printf '  prefix:     %s\n' "$PREFIX"
    printf '  jobs:       %s\n' "$JOBS"
    if [ "$PREFIX" != "$REFS/install" ]; then
        info "note: benchmark_references/CMakeLists.txt looks in $REFS/install;"
        info "      pass -DKokkos_DIR and -DArborX_DIR yourself for a different prefix"
    fi
    if $DRY_RUN; then printf '  dry run:    nothing will be written\n'; fi

    check_tools
    check_system_packages

    step "header-only libraries, cloned only"
    clone_at nanoflann https://github.com/jlblancoc/nanoflann "$NANOFLANN_REF" include/nanoflann.hpp
    clone_at pico_tree https://github.com/Jaybro/pico_tree "$PICO_TREE_REF" \
        src/pico_tree/pico_tree/kd_tree.hpp

    step "libraries built from source"
    clone_at kokkos https://github.com/kokkos/kokkos "$KOKKOS_REF" CMakeLists.txt
    install_kokkos
    clone_at ArborX https://github.com/arborx/ArborX "$ARBORX_REF" CMakeLists.txt
    install_arborx

    # mlpack 4 is header-only: the adapter compiles it straight from the clone against the system
    # armadillo and ensmallen. pdbscan and wangyiqiu hdbscan ship their sources and are compiled by the
    # reference project too; wangyiqiu hdbscan needs its parlay submodule.
    step "libraries compiled by the reference project, cloned only"
    clone_at mlpack https://github.com/mlpack/mlpack "$MLPACK_REF" src/mlpack/core.hpp
    clone_at dbscan https://github.com/wangyiqiu/dbscan-python "$PDBSCAN_REF" include/dbscan/capi.h
    clone_at hdbscan https://github.com/wangyiqiu/hdbscan "$WANGYIQIU_HDBSCAN_REF" \
        include/hdbscan/hdbscan.h yes

    if $SKIP_PYTHON; then
        step "Python references: skipped (--skip-python)"
    else
        install_python
    fi

    if $VERIFY; then
        verify
    fi

    printf '\nDone. Next:\n'
    printf '    cmake --build %s/build -j%s\n' "$REFS" "$JOBS"
    printf '    FFCL_PYTHON=%s/bin/python %s/scripts/run_references.sh %s/build <matrix-dir>\n' \
        "$VENV" "$REFS" "$REFS"
}

main "$@"
