CC ?= cc
CXX ?= c++
CFLAGS ?= -O3
CXXFLAGS ?= -O3
WARN = -pedantic -Wall -Wextra -Werror -ffp-contract=off -Iinclude
.PHONY: test sanitize bench clean
test:
	mkdir -p build
	$(CC) $(CFLAGS) $(WARN) -std=c11 tests/test_quantize.c -lm -o build/test
	$(CXX) $(CXXFLAGS) $(WARN) -std=c++17 tests/test_cpp.cpp -lm -o build/test_cpp
	./build/test
	./build/test_cpp
sanitize:
	$(MAKE) test CFLAGS="-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer" CXXFLAGS="-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer"
bench:
	mkdir -p build
	$(CC) -O3 -march=native $(WARN) -std=c11 benchmarks/bench_quantize.c -lm -o build/bench
	./build/bench
clean:
	rm -rf build
