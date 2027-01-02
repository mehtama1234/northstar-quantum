#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p build lib results site
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"

echo "=================================================================="
echo "GATE 1: Frozen v1-v9 Quantum Oracle SHA-256 Integrity"
echo "=================================================================="
sha256sum -c ORACLE.sha256
sha256sum -c ORACLE_V2.sha256
sha256sum -c ORACLE_V3.sha256
sha256sum -c ORACLE_V4.sha256
sha256sum -c ORACLE_V5.sha256
sha256sum -c ORACLE_V6.sha256
sha256sum -c ORACLE_V7.sha256
sha256sum -c ORACLE_V8.sha256
sha256sum -c ORACLE_V9.sha256

echo ""
echo "=================================================================="
echo "GATE 2: Strict -Wall -Wextra -Werror Build, Oracles v1-v9 & C ABI v9"
echo "=================================================================="
g++ -std=c++20 -O3 -march=native -Wall -Wextra -Werror -I. \
    tests/test_oracle.cpp -o build/test_oracle
./build/test_oracle

g++ -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Werror -I. \
    tests/test_v2_oracle.cpp -o build/test_v2_oracle
./build/test_v2_oracle

g++ -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Werror -I. \
    tests/test_v3_oracle.cpp -o build/test_v3_oracle
./build/test_v3_oracle

g++ -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Werror -I. \
    tests/test_v4_oracle.cpp -o build/test_v4_oracle
./build/test_v4_oracle

g++ -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Werror -I. \
    tests/test_v5_oracle.cpp -o build/test_v5_oracle
./build/test_v5_oracle

g++ -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Werror -I. \
    tests/test_v6_oracle.cpp -o build/test_v6_oracle
./build/test_v6_oracle

g++ -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Werror -I. \
    tests/test_v7_oracle.cpp -o build/test_v7_oracle
./build/test_v7_oracle

g++ -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Werror -I. \
    tests/test_v8_oracle.cpp -o build/test_v8_oracle
./build/test_v8_oracle

g++ -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Werror -I. \
    tests/test_v9_oracle.cpp -o build/test_v9_oracle
./build/test_v9_oracle

g++ -std=c++20 -O3 -march=native -fopenmp -fPIC -shared -Wall -Wextra -Werror -I. \
    cabi/northstar_quantum_cabi.cpp -o lib/libnorthstar_quantum.so
python3 tests/test_cabi_v1.py
python3 tests/test_cabi_v2.py
python3 tests/test_cabi_v3.py
python3 tests/test_cabi_v4.py
python3 tests/test_cabi_v5.py
python3 tests/test_cabi_v6.py
python3 tests/test_cabi_v7.py
python3 tests/test_cabi_v8.py
python3 tests/test_cabi_v9.py

echo ""
echo "=================================================================="
echo "GATE 3: Full v1-v9 Silicon Benchmarks, JSON Audit & Zero-CDN Site"
echo "=================================================================="
g++ -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Werror -I. \
    bench/bench_quantum.cpp -o build/bench_quantum
./build/bench_quantum --out results/quantum_v1_results.json

g++ -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Werror -I. \
    bench/bench_quantum_v2.cpp -o build/bench_quantum_v2
./build/bench_quantum_v2 --out results/quantum_v2_results.json

g++ -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Werror -I. \
    bench/bench_quantum_v3.cpp -o build/bench_quantum_v3
./build/bench_quantum_v3 --out results/quantum_v3_results.json

g++ -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Werror -I. \
    bench/bench_quantum_v4.cpp -o build/bench_quantum_v4
./build/bench_quantum_v4 --out results/quantum_v4_results.json

g++ -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Werror -I. \
    bench/bench_quantum_v5.cpp -o build/bench_quantum_v5
./build/bench_quantum_v5 --out results/quantum_v5_results.json

g++ -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Werror -I. \
    bench/bench_quantum_v6.cpp -o build/bench_quantum_v6
./build/bench_quantum_v6 --out results/quantum_v6_results.json

g++ -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Werror -I. \
    bench/bench_quantum_v7.cpp -o build/bench_quantum_v7
./build/bench_quantum_v7 --out results/quantum_v7_results.json

g++ -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Werror -I. \
    bench/bench_quantum_v8.cpp -o build/bench_quantum_v8
./build/bench_quantum_v8 --out results/quantum_v8_results.json

g++ -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Werror -I. \
    bench/bench_quantum_v9.cpp -o build/bench_quantum_v9
./build/bench_quantum_v9 --out results/quantum_v9_results.json

python3 scripts/generate_dashboard.py

# Verify Zero-CDN constraint in site/index.html (allow only standard xmlns SVG URI)
if grep -E 'https?://' site/index.html | grep -v 'http://www.w3.org/2000/svg' >/dev/null; then
    echo "[FAIL] External CDN URL detected in site/index.html"
    exit 1
fi
echo "[PASS] Zero-CDN check passed for site/index.html"

echo ""
echo "=================================================================="
echo "GATE 4: ASan + UBSan Sanitizer Audit (v1-v9 Oracles & Bench Smoke)"
echo "=================================================================="
g++ -std=c++20 -O1 -g -march=native -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -I. tests/test_oracle.cpp -o build/test_oracle_asan
ASAN_OPTIONS=detect_leaks=1 ./build/test_oracle_asan

g++ -std=c++20 -O1 -g -march=native -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -I. tests/test_v2_oracle.cpp -o build/test_v2_oracle_asan
ASAN_OPTIONS=detect_leaks=0 ./build/test_v2_oracle_asan

g++ -std=c++20 -O1 -g -march=native -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -I. tests/test_v3_oracle.cpp -o build/test_v3_oracle_asan
ASAN_OPTIONS=detect_leaks=0 ./build/test_v3_oracle_asan

g++ -std=c++20 -O1 -g -march=native -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -I. tests/test_v4_oracle.cpp -o build/test_v4_oracle_asan
ASAN_OPTIONS=detect_leaks=0 ./build/test_v4_oracle_asan

g++ -std=c++20 -O1 -g -march=native -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -I. tests/test_v5_oracle.cpp -o build/test_v5_oracle_asan
ASAN_OPTIONS=detect_leaks=0 ./build/test_v5_oracle_asan

g++ -std=c++20 -O1 -g -march=native -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -I. tests/test_v6_oracle.cpp -o build/test_v6_oracle_asan
ASAN_OPTIONS=detect_leaks=0 ./build/test_v6_oracle_asan

g++ -std=c++20 -O1 -g -march=native -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -I. tests/test_v7_oracle.cpp -o build/test_v7_oracle_asan
ASAN_OPTIONS=detect_leaks=0 ./build/test_v7_oracle_asan

g++ -std=c++20 -O1 -g -march=native -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -I. tests/test_v8_oracle.cpp -o build/test_v8_oracle_asan
ASAN_OPTIONS=detect_leaks=0 ./build/test_v8_oracle_asan

g++ -std=c++20 -O1 -g -march=native -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -I. tests/test_v9_oracle.cpp -o build/test_v9_oracle_asan
ASAN_OPTIONS=detect_leaks=0 ./build/test_v9_oracle_asan

g++ -std=c++20 -O1 -g -march=native -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -I. bench/bench_quantum.cpp -o build/bench_quantum_asan
ASAN_OPTIONS=detect_leaks=0 ./build/bench_quantum_asan --smoke

g++ -std=c++20 -O1 -g -march=native -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -I. bench/bench_quantum_v2.cpp -o build/bench_quantum_v2_asan
ASAN_OPTIONS=detect_leaks=0 ./build/bench_quantum_v2_asan --smoke

g++ -std=c++20 -O1 -g -march=native -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -I. bench/bench_quantum_v3.cpp -o build/bench_quantum_v3_asan
ASAN_OPTIONS=detect_leaks=0 ./build/bench_quantum_v3_asan --smoke

g++ -std=c++20 -O1 -g -march=native -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -I. bench/bench_quantum_v4.cpp -o build/bench_quantum_v4_asan
ASAN_OPTIONS=detect_leaks=0 ./build/bench_quantum_v4_asan --smoke

g++ -std=c++20 -O1 -g -march=native -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -I. bench/bench_quantum_v5.cpp -o build/bench_quantum_v5_asan
ASAN_OPTIONS=detect_leaks=0 ./build/bench_quantum_v5_asan --smoke

g++ -std=c++20 -O1 -g -march=native -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -I. bench/bench_quantum_v6.cpp -o build/bench_quantum_v6_asan
ASAN_OPTIONS=detect_leaks=0 ./build/bench_quantum_v6_asan --smoke

g++ -std=c++20 -O1 -g -march=native -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -I. bench/bench_quantum_v7.cpp -o build/bench_quantum_v7_asan
ASAN_OPTIONS=detect_leaks=0 ./build/bench_quantum_v7_asan --smoke

g++ -std=c++20 -O1 -g -march=native -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -I. bench/bench_quantum_v8.cpp -o build/bench_quantum_v8_asan
ASAN_OPTIONS=detect_leaks=0 ./build/bench_quantum_v8_asan --smoke

g++ -std=c++20 -O1 -g -march=native -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -I. bench/bench_quantum_v9.cpp -o build/bench_quantum_v9_asan
ASAN_OPTIONS=detect_leaks=0 ./build/bench_quantum_v9_asan --smoke

echo ""
echo "=================================================================="
echo "ALL 4 NORTHSTAR-QUANTUM v9.0.0 GATES PASSED (EXIT 0)"
echo "=================================================================="
