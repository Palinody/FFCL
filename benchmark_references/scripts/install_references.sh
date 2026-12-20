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
#   --only LIST      clone and build only these libraries, comma separated (default: all)
#                    LIST is any of nanoflann,pico,flann,mlpack,arborx,pdbscan,wangyiqiu,
#                    clustering,eleobert,sklearn. `arborx` brings Kokkos with it, `clustering`
#                    brings citor, and `sklearn` is the Python virtual environment. The CI job
#                    narrows the set to the libraries a pull request can plausibly have moved, which
#                    is what keeps a KMeans-only change from paying for the ArborX build.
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
JOBS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
DRY_RUN=false
USE_APT=false
SKIP_PYTHON=false
VERIFY=true
# Empty means every library.
SELECTED=""

# Pinned to the revisions the committed tables were measured with, so a re-run reproduces them.
NANOFLANN_REF=v1.9.0
PICO_TREE_REF=3796726a862bc23887746b93a925eac55c36638f
MLPACK_REF=4.7.0
KOKKOS_REF=5.3.0
ARBORX_REF=1fc2cc9dbb09197a3b1e22b90fc5934495329d2a  # 2.1.99
PDBSCAN_REF=5c7fdd568e4f0fc0327280bc4a78c994fefb571e  # v1.0.0
WANGYIQIU_HDBSCAN_REF=e120dcfbd20283542d5bcd359cf6a1c10296058b
# The three below are pinned to the tips the adapters were written against; neither project tags
# releases often enough to pin a version.
CLUSTERING_REF=20aff9870c01a2df71182afe7b33426561bdcc27        # Lallapallooza/clustering
CITOR_REF=d7f1ba47183d06b356ee60a74c45bf5148b43eb9             # Lallapallooza/citor, its thread pool
ELEOBERT_REF=b3a5ed5e9ffee748408c8a71b45f2720c48018b2        # eleobert/dbscan

# The names --only accepts, in the order the report's columns use.
ALL_LIBRARIES="pico arborx pdbscan wangyiqiu mlpack sklearn clustering eleobert nanoflann flann"

# FLANN and armadillo are linked; ensmallen and cereal are the headers mlpack needs and lz4 is
# FLANN's. Only the adapters that need them are installed.
APT_PACKAGES_FLANN="libflann-dev liblz4-dev libblas-dev liblapack-dev"
APT_PACKAGES_MLPACK="libarmadillo-dev libensmallen-dev libcereal-dev libblas-dev liblapack-dev"

# wanted <library>: is it in the --only selection? Empty selection means everything.
wanted() {
    [ -z "$SELECTED" ] && return 0
    case " $SELECTED " in
        *" $1 "*) return 0 ;;
        *) return 1 ;;
    esac
}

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
    sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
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
    local packages=""
    wanted flann && packages="$packages $APT_PACKAGES_FLANN"
    wanted mlpack && packages="$packages $APT_PACKAGES_MLPACK"
    packages="$(printf '%s\n' $packages | sort -u | paste -sd' ' -)"
    if [ -z "${packages// /}" ]; then
        info "no system package is needed by the selection"
        return
    fi
    if ! command -v dpkg-query >/dev/null 2>&1; then
        info "dpkg-query is not available, cannot check $packages"
        return
    fi

    local missing=()
    local pkg
    for pkg in $packages; do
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
# the only check that covers every library at once, and it is how a missing one is caught. Only the
# selected adapters are checked, so a narrowed run does not fail on the ones it deliberately skipped.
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
        "clustering:refbench: clustering"
        "eleobert:refbench: eleobert dbscan"
    )
    local missing=()
    local found=0
    local pair name message key
    for pair in "${pairs[@]}"; do
        name="${pair%%:*}"
        message="${pair#*:}"
        # nanoflann, flann and the rest are named after the --only key, except pico_tree and the two
        # that carry a suffix
        key="${name%% *}"
        case "$key" in
            pico_tree) key=pico ;;
            wangyiqiu) key=wangyiqiu ;;
            eleobert) key=eleobert ;;
        esac
        wanted "$key" || continue
        if grep -qxF "$message" "$log"; then
            info "adapter $name: found"
            found=$((found + 1))
        else
            missing+=("$name")
        fi
    done
    if [ ${#missing[@]} -gt 0 ]; then
        die "these adapters were not found: ${missing[*]}
       See $log; the reference build would silently skip them."
    fi
    info "$found adapter(s) found"
}

main() {
    while [ $# -gt 0 ]; do
        case "$1" in
            --dry-run) DRY_RUN=true ;;
            --apt) USE_APT=true ;;
            --skip-python) SKIP_PYTHON=true ;;
            --no-verify) VERIFY=false ;;
            --only)
                SELECTED="$(printf '%s' "${2:?--only needs a list}" | tr ',' ' ')"
                shift
                ;;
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

    local library
    for library in $SELECTED; do
        case " $ALL_LIBRARIES " in
            *" $library "*) ;;
            *) die "unknown --only library '$library'; pick from: $ALL_LIBRARIES" ;;
        esac
    done

    printf 'FFCL reference libraries\n'
    printf '  repository: %s\n' "$REFS"
    printf '  prefix:     %s\n' "$PREFIX"
    printf '  jobs:       %s\n' "$JOBS"
    local selected=()
    for library in $ALL_LIBRARIES; do
        wanted "$library" && selected+=("$library")
    done
    printf '  libraries:  %s\n' "${selected[*]:-none}"
    if [ "$PREFIX" != "$REFS/install" ]; then
        info "note: benchmark_references/CMakeLists.txt looks in $REFS/install;"
        info "      pass -DKokkos_DIR and -DArborX_DIR yourself for a different prefix"
    fi
    if $DRY_RUN; then printf '  dry run:    nothing will be written\n'; fi

    check_tools
    check_system_packages

    if wanted nanoflann || wanted pico; then
        step "header-only libraries, cloned only"
        wanted nanoflann &&
            clone_at nanoflann https://github.com/jlblancoc/nanoflann "$NANOFLANN_REF" include/nanoflann.hpp
        wanted pico &&
            clone_at pico_tree https://github.com/Jaybro/pico_tree "$PICO_TREE_REF" \
                src/pico_tree/pico_tree/kd_tree.hpp
    fi

    if wanted arborx; then
        step "libraries built from source"
        clone_at kokkos https://github.com/kokkos/kokkos "$KOKKOS_REF" CMakeLists.txt
        install_kokkos
        clone_at ArborX https://github.com/arborx/ArborX "$ARBORX_REF" CMakeLists.txt
        install_arborx
    fi

    # mlpack 4 is header-only: the adapter compiles it straight from the clone against the system
    # armadillo, ensmallen and cereal. pdbscan, wangyiqiu hdbscan, clustering and eleobert ship their sources
    # and are compiled by the reference project too; wangyiqiu hdbscan needs its parlay submodule and
    # clustering needs citor beside it.
    step "libraries compiled by the reference project, cloned only"
    wanted mlpack &&
        clone_at mlpack https://github.com/mlpack/mlpack "$MLPACK_REF" src/mlpack/core.hpp
    wanted pdbscan &&
        clone_at dbscan https://github.com/wangyiqiu/dbscan-python "$PDBSCAN_REF" include/dbscan/capi.h
    wanted wangyiqiu &&
        clone_at hdbscan https://github.com/wangyiqiu/hdbscan "$WANGYIQIU_HDBSCAN_REF" \
            include/hdbscan/hdbscan.h yes
    wanted clustering &&
        clone_at clustering https://github.com/Lallapallooza/clustering "$CLUSTERING_REF" \
            include/clustering/dbscan.h
    wanted clustering &&
        clone_at citor https://github.com/Lallapallooza/citor "$CITOR_REF" include/citor/thread_pool.h
    wanted eleobert &&
        clone_at eleobert https://github.com/eleobert/dbscan "$ELEOBERT_REF" dbscan.hpp

    if $SKIP_PYTHON || ! wanted sklearn; then
        step "Python references: skipped"
    else
        install_python
    fi

    if $VERIFY; then
        verify
    fi

    printf '\nDone. Next:\n'
    printf '    cmake --build %s/build -j%s\n' "$REFS" "$JOBS"
    printf '    FFCL_PYTHON=%s/bin/python %s/scripts/run_cells.sh %s/build\n' \
        "$VENV" "$REFS" "$REFS"
}

main "$@"
