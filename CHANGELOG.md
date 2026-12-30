# Changelog

## 5.0.0 (API-breaking)
- Replaced fixed palette length, unsafe shared last-match state and approximate
  reordered searches with immutable plans and exact runtime-dispatched search.
- Added explicitly weighted metric options, correct OKLab transforms, optional
  Chroma transfer, alpha, exact cache, weighted palette training, assignment
  alignment and error-bounded temporal retention.
- Repaired signed fixed-point Stucki range; scratch size is explicit.
- Rebuilt C++ wrapper, CMake, examples, tests and benchmarks. No legacy shim.
