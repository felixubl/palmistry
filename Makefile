CXX ?= c++
CXXFLAGS ?= -O3 -mcpu=native -std=c++17 -Wall -Wextra

.PHONY: all run test bench bench-threads compact gpu clean

all: build/eval build/test build/bench build/bench_threads build/compact

build:
	mkdir -p build

build/eval: main.cpp evaluator.hpp | build
	$(CXX) $(CXXFLAGS) main.cpp -o $@

build/test: test_exhaustive.cpp evaluator.hpp | build
	$(CXX) $(CXXFLAGS) test_exhaustive.cpp -o $@

build/bench: bench.cpp evaluator.hpp | build
	$(CXX) $(CXXFLAGS) bench.cpp -o $@

build/bench_threads: bench_threads.cpp evaluator.hpp | build
	$(CXX) $(CXXFLAGS) bench_threads.cpp -o $@

build/compact: compact/bench.cpp compact/compact.hpp evaluator.hpp | build
	$(CXX) -O3 -mcpu=native -std=c++20 -Wall -Wextra compact/bench.cpp -o $@

build/metal_bench: gpu/metal_bench.mm evaluator.hpp | build
	$(CXX) $(CXXFLAGS) -fobjc-arc -framework Metal -framework Foundation gpu/metal_bench.mm -o $@

run: build/eval
	./build/eval

test: build/test
	./build/test

bench: build/bench
	./build/bench

bench-threads: build/bench_threads
	./build/bench_threads

compact: build/compact
	./build/compact

gpu: build/metal_bench
	./build/metal_bench

clean:
	rm -rf build
