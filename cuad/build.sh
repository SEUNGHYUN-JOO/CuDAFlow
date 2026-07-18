#!/usr/bin/env bash
# Build cuad. Requires: libclang-14-dev (headers + static clang libs) and the
# llvm-14 runtime (libLLVM.so).
#   sudo apt-get install -y libclang-14-dev
set -euo pipefail
cd "$(dirname "$0")"

LLVM_CONFIG=${LLVM_CONFIG:-llvm-config-14}
command -v "$LLVM_CONFIG" >/dev/null || { echo "error: $LLVM_CONFIG not found" >&2; exit 1; }

INC=$($LLVM_CONFIG --includedir)
if [ ! -f "$INC/clang/Tooling/Tooling.h" ]; then
  echo "error: Clang dev headers missing. Run:" >&2
  echo "  sudo apt-get install -y libclang-14-dev" >&2
  exit 1
fi

# NOTE: On this box ClangConfig.cmake and the libclang-cpp.so symlink are absent,
# so we link the static clang component libs + shared libLLVM directly. This is
# the configuration verified by test/verify.cpp.
g++ -O2 -fno-rtti src/main.cpp \
  $($LLVM_CONFIG --cxxflags) -std=c++17 \
  -L"$($LLVM_CONFIG --libdir)" \
  -Wl,--start-group \
    -lclangTooling -lclangFrontend -lclangDriver -lclangSerialization \
    -lclangParse -lclangSema -lclangAnalysis -lclangEdit -lclangASTMatchers \
    -lclangToolingCore -lclangAST -lclangLex -lclangBasic \
  -Wl,--end-group \
  -lLLVM \
  $($LLVM_CONFIG --system-libs) \
  -Wl,-rpath,"$($LLVM_CONFIG --libdir)" \
  -o cuad

echo "built -> $(pwd)/cuad"
