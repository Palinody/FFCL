#!/usr/bin/env bash
# Configure and build the library once per build type, then check that each configuration carries the
# flags it needs. This is the guard against a build type silently falling out of the CMakeLists.txt
# flag block: RelWithDebInfo and MinSizeRel once did, and were compiled without -std, without OpenMP
# and without the warning set.
#
#   ./scripts/check-build-types.sh                    # Debug Release RelWithDebInfo MinSizeRel
#   ./scripts/check-build-types.sh RelWithDebInfo     # one of them
#   CXX=g++-16 ./scripts/check-build-types.sh         # with another compiler
#
# Every type is configured into build-check-<type>/ (gitignored) and built. The compile commands are
# then inspected, so a configure that succeeds but drops a flag still fails the check.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

types=("$@")
if [ ${#types[@]} -eq 0 ]; then
    types=(Debug Release RelWithDebInfo MinSizeRel)
fi

jobs=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)

for type in "${types[@]}"; do
    dir="build-check-$type"
    echo "== $type"
    log="${TMPDIR:-/tmp}/ffcl-check-$type.log"
    if ! cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE="$type" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON >"$log" 2>&1; then
        tail -40 "$log"
        exit 1
    fi
    if ! cmake --build "$dir" -j "$jobs" >>"$log" 2>&1; then
        tail -40 "$log"
        exit 1
    fi

    python3 - "$type" "$dir/compile_commands.json" <<'PY'
import json, sys

build_type, path = sys.argv[1], sys.argv[2]
commands = {entry["command"] for entry in json.load(open(path))}
if not commands:
    sys.exit(f"{build_type}: compile_commands.json is empty")

# The flags are per-configuration, so any command stands for all of them; take a translation unit of
# the library itself rather than a generated one.
command = next(c for c in commands if "ffcl.cpp" in c or "CompileCheck.cpp" in c)

required = ["-std=c++", "-fopenmp"]
if build_type == "Debug":
    required += ["-O0", "-g", "-pg"]
else:
    required += ["-Wall", "-Wextra", "-Werror", "-Wfatal-errors"]

level = {"Release": "-O3", "RelWithDebInfo": "-O2", "MinSizeRel": "-Os"}.get(build_type)
if level:
    required.append(level)

missing = [flag for flag in required if flag not in command]
if missing:
    sys.exit(f"{build_type}: missing {', '.join(missing)}\n  {command}")

# RelWithDebInfo and MinSizeRel must keep CMake's own level, not be forced to Release's.
if build_type in ("RelWithDebInfo", "MinSizeRel") and "-O3" in command:
    sys.exit(f"{build_type}: -O3 overrides CMake's per-configuration level\n  {command}")

print(f"   ok: {' '.join(f for f in required)}")
PY
done

echo "all build types carry their flags"
