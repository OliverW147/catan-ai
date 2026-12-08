#!/usr/bin/env bash
# Builds the engine executable and the feature DLL used by the Python trainer.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p bin
CXX=${CXX:-g++}
FLAGS="-O3 -march=native -std=c++17 -Wall -Wextra -Wno-unused-parameter -fno-strict-aliasing -fno-math-errno"
SRC="engine/core.cpp engine/features.cpp engine/eval.cpp engine/search.cpp engine/agent.cpp engine/serve.cpp engine/tracker.cpp engine/botserve.cpp"
# "./build.sh gui" builds only the GUI engine (safe while a training run is using bin/catan.exe)
if [ "${1:-}" = "gui" ]; then
  $CXX $FLAGS -static -pthread -o bin/catan_gui.exe engine/main.cpp $SRC
  echo "built bin/catan_gui.exe"
  exit 0
fi
$CXX $FLAGS -static -pthread -o bin/catan.exe engine/main.cpp $SRC
cp bin/catan.exe bin/catan_gui.exe
$CXX $FLAGS -shared -static -pthread -o bin/catan_features.dll engine/capi.cpp engine/core.cpp engine/features.cpp
echo "built bin/catan.exe and bin/catan_features.dll"
