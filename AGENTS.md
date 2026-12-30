# ChromaCrusher
C11 and C++17 strict warnings. Keep C core header-only, caller-owned,
allocation-free, and deterministic. Explicit capacities and ownership.
Do not introduce global mutable state or approximate nearest colors without
an opt-in mode. Exact scalar reference and ties must agree with SIMD.
No fast math or FP contraction in reference builds. Run make test, make
sanitize and CMake/CTest; benchmark native plus portable before speed claims.
