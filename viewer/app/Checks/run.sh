#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .build
swiftc -O -whole-module-optimization -parse-as-library -swift-version 6 -warnings-as-errors \
    Sources/fMRIViewer/{Models,Services,Views}/*.swift Checks/*.swift -o .build/checks
.build/checks "$@"
