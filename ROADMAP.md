# ChromaCrusher roadmap

## P0 — v5 reset (implemented)
- Immutable runtime-sized palettes, original-index exact search, proper
  runtime dispatch, explicit weighted metrics, RGBA, optional Chroma transfer.
- Caller-owned training, cache, dithering, and palette alignment scratch.
- Weighted histogram median cut + projected Lloyd refinement, bounded
  temporal search, exact RGB24 cache, Stucki float and Q8.
- C11/C++17 tests, strict warnings, CMake/Make, sanitizer CI, bench.

## P1 — validate and accelerate
- Physical Jetson Orin Nano NEON validation (portable, native, one/N threads);
  compare AVX2/AVX512 power and throughput across CPU families.
- Profile end-to-end feature conversion vs search. Try exact blocked
  query-vector SIMD, small-palette specialization and batch OKLab conversion.
- Optimize weighted training using SIMD assignment, compensated statistics,
  deterministic tile reductions and opt-in exact full-resolution refinement.
- Add fuzz tests for capacities and malformed adapter data; run TSan in
  an untraced environment; MSVC and standalone CMake consumer tests.
- Pin a Chroma revision, validate transfer equivalence and add direct
  conversions only once chroma exposes stable reference APIs.

## P2 — next-level temporal palettes
- Rate-distortion optimizer: minimize distortion plus lambda times actual
  encoded bytes, with a hard per-cell perceptual bound; benchmark on cuts,
  slow fades, noisy textures and moving synthetic shapes.
- Palette epochs, change budgets, exact matched slot tracking, keyframe fees.
- Stable palette identity with weighted slot usage and per-tile alternatives;
  compare fixed global, GOP and moving causal palettes.
- Joint glyph/color optimization in Zoetrope: exact reconstruction-driven
  pair selection for shortlisted glyphs; canonicalize invisible endpoints.
- Dithering with residual measured after reconstruction, temporal blue-noise,
  deterministic Gilbert/Hilbert order (curves.h), motion-aware state.

## P3 — color science
- OKLCH/CIELUV artistic palettes, gamut-aware projection, Chroma adapters,
  calibrated perceptual metrics; separate aesthetic from fidelity modes.
- Explicit HDR, wide gamut, transfer and white point. Never blend in nonlinear
  coordinates; define alpha semantics at every boundary.
- Use real rate-quality curves, perceptual and structural metrics, and
  head-to-head Chafa comparisons at the same display geometry and color budget.
