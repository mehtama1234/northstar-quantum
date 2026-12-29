#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p build lib results site

echo "=================================================================="
echo "GATE 1: Frozen FP64 Quantum & QEC Oracle SHA-256 Integrity Check"
echo "=================================================================="
sha256sum -c ORACLE.sha256

echo ""
echo "=================================================================="
echo "GATE 2: Strict -Wall -Wextra -Werror Build, Oracle Tests & C ABI"
echo "=================================================================="
g++ -std=c++20 -O3 -march=native -Wall -Wextra -Werror -I. \
    tests/test_oracle.cpp -o build/test_oracle
./build/test_oracle

g++ -std=c++20 -O3 -march=native -fopenmp -fPIC -shared -Wall -Wextra -Werror -I. \
    cabi/northstar_quantum_cabi.cpp -o lib/libnorthstar_quantum.so
python3 tests/test_cabi_v1.py

echo ""
echo "=================================================================="
echo "GATE 3: Full Silicon Benchmark, JSON Audit & Zero-CDN Dashboard"
echo "=================================================================="
g++ -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Werror -I. \
    bench/bench_quantum.cpp -o build/bench_quantum
./build/bench_quantum --out results/quantum_v1_results.json
python3 scripts/generate_dashboard.py

# Verify Zero-CDN constraint in site/index.html (allow only standard xmlns SVG URI)
if grep -E 'https?://' site/index.html | grep -v 'http://www.w3.org/2000/svg' >/dev/null; then
    echo "[FAIL] External CDN URL detected in site/index.html"
    exit 1
fi
echo "[PASS] Zero-CDN check passed for site/index.html"

echo ""
echo "=================================================================="
echo "GATE 4: ASan + UBSan Sanitizer Audit (Oracle + Bench Smoke)"
echo "=================================================================="
g++ -std=c++20 -O1 -g -march=native -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -I. tests/test_oracle.cpp -o build/test_oracle_asan
ASAN_OPTIONS=detect_leaks=1 ./build/test_oracle_asan

g++ -std=c++20 -O1 -g -march=native -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -I. bench/bench_quantum.cpp -o build/bench_quantum_asan
ASAN_OPTIONS=detect_leaks=0 ./build/bench_quantum_asan --smoke

echo ""
echo "=================================================================="
echo "ALL 4 NORTHSTAR-QUANTUM v1.0.0 GATES PASSED (EXIT 0)"
echo "=================================================================="
