#!/bin/sh
# Download the scans and convert them to the OBJs in models/ (see models/README.md).
# Needs curl, unzip and g++. Run from anywhere:  make fetch-models
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
g++ -std=c++17 -O2 -I"$root/third_party/meshoptimizer" -o "$tmp/stl2obj" "$root/tools/stl2obj.cc" \
	"$root"/third_party/meshoptimizer/allocator.cpp "$root"/third_party/meshoptimizer/indexgenerator.cpp \
	"$root"/third_party/meshoptimizer/simplifier.cpp
curl -sSfL -A "MoRayTracer fetch-models (hand-run)" -o "$tmp/aphrodite.stl.zip" \
	https://threedscans.com/wp-content/uploads/2016/04/aphrodite.stl.zip
unzip -o -q "$tmp/aphrodite.stl.zip" aphrodite.stl -d "$tmp"
"$tmp/stl2obj" "$tmp/aphrodite.stl" "$root/models/aphrodite.obj" 250000
echo "wrote $root/models/aphrodite.obj"
