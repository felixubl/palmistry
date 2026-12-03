CXX ?= c++
CXXFLAGS ?= -O3 -mcpu=native -std=c++17 -Wall -Wextra

.PHONY: all run test bench bench-threads compact gpu ml-test-features ml-bench ml-bench-amx clean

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

build/flop_gen: ml/flop_gen.mm evaluator.hpp | build
	$(CXX) $(CXXFLAGS) -fobjc-arc -framework Metal -framework Foundation ml/flop_gen.mm -o $@

build/libflop_feat.dylib: ml/feat_lib.cpp ml/features.hpp | build
	$(CXX) $(CXXFLAGS) -shared -fPIC ml/feat_lib.cpp -o $@

build/test_features: ml/test_features.cpp ml/features.hpp evaluator.hpp | build
	$(CXX) $(CXXFLAGS) ml/test_features.cpp -o $@

build/bench_cpp_neon: ml/bench_cpp.cpp ml/flop_equity_eval.hpp ml/features.hpp evaluator.hpp | build
	$(CXX) $(CXXFLAGS) ml/bench_cpp.cpp -o $@

build/bench_cpp_amx: ml/bench_cpp.cpp ml/flop_equity_eval.hpp ml/features.hpp evaluator.hpp | build
	$(CXX) $(CXXFLAGS) -DUSE_ACCELERATE -framework Accelerate ml/bench_cpp.cpp -o $@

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

ml-test-features: build/test_features
	./build/test_features

ml-bench: build/bench_cpp_neon
	@echo "Built ./build/bench_cpp_neon (pass <test.bin> ml/weights/*.pmw)"

ml-bench-amx: build/bench_cpp_amx
	@echo "Built ./build/bench_cpp_amx (pass <test.bin> ml/weights/*.pmw)"

clean:
	rm -rf build
