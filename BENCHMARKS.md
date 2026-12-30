# Native benchmark — v5
Host reported AMD EPYC 9V74 80-Core Processor (virtualized x86-64 environment,
AVX512F available), GCC 14.2.0, one thread. Flags: -O3 -march=native
-std=c11 -pedantic -Wall -Wextra -Werror -ffp-contract=off. Deterministic
random RGB8 inputs and palettes; N=262144, best of four monotonic-clock
measurements; every result byte compared to exact scalar. Timing includes RGB
feature conversion and matching, excludes initialization and oracle checks.
Units: million queries/second. Not a claim against v4 (whose semantics differ).

```text
N=262144, reps=4, million RGB queries/s (exact vs scalar)
YCbCr   16 scalar     12.64
YCbCr   16 sse2       29.97
YCbCr   16 avx2       21.24
YCbCr   16 avx512     73.09
YCbCr   64 scalar      5.82
YCbCr   64 sse2       17.43
YCbCr   64 avx2       16.35
YCbCr   64 avx512     44.36
YCbCr  256 scalar      2.00
YCbCr  256 sse2        6.22
YCbCr  256 avx2        8.42
YCbCr  256 avx512     15.53
OKLab   16 scalar      9.89
OKLab   16 sse2       18.00
OKLab   16 avx2       15.50
OKLab   16 avx512     30.37
OKLab   64 scalar      5.50
OKLab   64 sse2       13.16
OKLab   64 avx2       12.04
OKLab   64 avx512     22.52
OKLab  256 scalar      2.01
OKLab  256 sse2        6.61
OKLab  256 avx2        7.32
OKLab  256 avx512     13.47
```

No dedicated Jetson/ARM throughput results yet. Host load/frequency uncontrolled.
