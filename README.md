# ChromaCrusher 5
Allocation-free C11 color quantization, perceptual palette training and temporal
color stability. Optional C++17 RAII wrapper. MIT; one C header, no obligatory
external dependencies. **Version 5 intentionally replaces the v4 API.**

## Quick start

```c
#include "ChromaCrusher.h"

int main(void) {
    const cc_rgb8 palette[] = {{0,0,0}, {255,255,255}, {255,0,0}};
    cc_plan plan;
    cc_match m;
    if (cc_plan_init(&plan, palette, 3, NULL) != CC_OK) return 1;
    if (cc_quantize(&plan, (cc_rgb8){240,25,10}, &m) != CC_OK) return 1;
    return m.index == 2 ? 0 : 1;
}
```

```sh
cc -std=c11 -pedantic -Wall -Wextra -Werror -O3 -ffp-contract=off -Iinclude demo.c -lm
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
make bench
```

CMake consumers: `find_package(ChromaCrusher 5 CONFIG REQUIRED)`, link
`CC::ChromaCrusher` (also available with add_subdirectory). CMake options:
CC_BUILD_TESTS, CC_BUILD_EXAMPLES, CC_BUILD_BENCHMARKS, CC_ENABLE_OPENMP,
CC_NATIVE, CC_SANITIZE, CC_FORCE_SCALAR, CC_CHROMA_INCLUDE_DIR. OpenMP and
Chroma include path options affect project executables; direct consumers opt
in via their own flags. CMake exports strict FP contraction settings for
GCC/Clang. No fast math. Portable builds are default, native tuning opt-in.

## API and ownership

All named C objects are caller-owned, naturally aligned, and need no destructor.
Allocate the large training workspace with malloc(sizeof(cc_palette_workspace))
or equivalent. No explicit heap allocation in the header (OpenMP runtimes may
manage their own resources). Unless explicitly stated, readable inputs and
writable outputs must be disjoint and valid for the specified element counts.
Initialization copies data. Do not access internal fields except documented
read-only metadata (plan.count, plan.backend, plan.space, plan.colors).
All plan operations are safe across threads if the plan remains immutable and
output buffers are disjoint. Mutable workspace/cache objects require exclusive
access. Functions are synchronous; input pointers aren't retained, except the
cache's plan binding. Status CC_OK=success, CC_EINVAL=invalid arguments,
CC_ECAP=insufficient output/workspace, CC_EUNSUPPORTED=forced ISA unavailable,
CC_ENUMERIC=numerical failure. Validation failures do not modify outputs;
workspaces may be modified by a failed numerical operation.

| API | Purpose and contract |
|---|---|
| cc_default_options() | OKLab, automatic backend, unit RGB-coordinate weights, alpha weight 0.1. |
| cc_plan_init(p,palette,count,options) | Copy 1–256 RGB8 colors; options NULL for default, no padding or permutation. |
| cc_plan_init_rgba(p,palette,count,options) | Same for straight RGBA8; independently weighted normalized alpha, not premultiplied; composite explicitly if desired. |
| cc_backend_available(b), cc_detect_backend(), cc_backend_name(b) | Check supported ISA (including OS support on GCC/Clang x86), detect widest available, static-lifetime printable name. Small plans may choose a narrower backend in auto mode. |
| cc_color_convert(rgb,space,out) | Convert normalized sRGB bytes to requested coordinate space; CC_EINVAL on invalid space or NULL output. |
| cc_quantize(p,rgb,out), cc_quantize_rgba(p,rgba,out) | Exact nearest palette index and squared distance. RGB lookup on RGBA plan assumes opaque input; alpha has no effect in RGB plans. |
| cc_quantize_batch(p,in,n,out,cap) | RGB8 to byte indices, cap in elements; zero count permits NULL arrays. Optional OpenMP for large batches. |
| cc_cache_reset(cache,p), cc_quantize_cached(cache,in,n,out,cap) | 4096-slot direct-mapped exact RGB24 cache; misses use same kernel. Reset after any plan replacement, even at same address. Plan must outlive cache. |
| cc_quantize_temporal(p,in,n,prev,max_extra,out,cap,retained) | Previous indices must use same palette; invalid indices ignored. prev may be NULL or exactly out; no partial overlap. Retains if current squared distance minus exact best <= finite nonnegative max_extra (including equal-cost ties at zero). Optional retained count. |
| cc_palette_workspace_bytes(), cc_default_palette_options() | Scratch byte size, default OKLab histogram median cut plus up to 12 Lloyd iterations. |
| cc_palette_build(ws,in,n,weights,requested,options,out,cap,stats) | Train on RGB samples, optional finite nonnegative float sample weights (NULL=uniform; at least one positive). 1–256 requested, cap >= requested. stats required, count may be smaller. No allocations; stats.distortion is weighted histogram representative MSE, not full-resolution pixel MSE. |
| cc_palette_align(ws,old,next,n,space,out,cap,permutation) | Equal-size 1–256 palettes; reorder next into old index slots with minimum total squared metric movement. Optional old-slot-to-new-index permutation. No blending, disjoint buffers; cache reset on new epoch. |
| cc_dither_workspace_bytes(width), cc_quantize_dither(p,in,in_count,width,height,mode,ws,ws_bytes,out,cap) | Stucki diffusion in RGB byte domain, float or signed Q8; byte-addressable workspace (no special alignment); RGB plan only. Returns zero workspace size on overflow/zero width. Sizes in pixels except workspace bytes. |
| cc_mse(p,in,indices,n,out), cc_psnr(mse) | RGB byte-domain MSE and dB PSNR; validates indices; PSNR infinity for exactly zero MSE, NaN for negative. |

Functions not listed (e.g. cc_inverse, search kernels, histogram helpers) are
implementation details; their contracts assume validated finite inputs and
are not stable public APIs. All color metric coordinate values are
approximately normalized to unit scale. Distances are weighted squared
Euclidean (sqrt weights applied to input/palette coordinates). CC_RGB operates
on nonlinear sRGB, CC_LINEAR_RGB on decoded RGB, CC_YCBCR on nonlinear BT.601
luma/chroma coordinates, CC_OKLAB on linear sRGB through the OKLab transform.
See [OKLab](https://bottosson.github.io/posts/oklab/).
Optional CC_USE_CHROMA delegates sRGB transfer functions to
[Chroma](https://github.com/StraylightRunMOO/chroma); metric matrices remain
local to keep a standalone reference. CC_NO_SIMD gives scalar-only builds.

### Training and video use

```c
cc_palette_workspace *ws = malloc(cc_palette_workspace_bytes());
cc_rgb8 palette[256];
cc_palette_stats stats;
/* samples and sample_weights supplied by caller; check allocation/status */
cc_status status = cc_palette_build(ws, samples, n, sample_weights,
                                    64, NULL, palette, 256, &stats);
```

Weighted 5-bit/channel histogram compresses training data to at most 32768
representatives; weighted variance splits seed the palette. Lloyd refinement
projects centroid updates to valid RGB8 and rejects updates that increase
cluster error (within FP precision). This is deterministic histogram training,
not a claim of globally optimal full-input k-means. Matching itself is exact
exhaustive search in the chosen metric. Equal distances use the lowest
original index (temporal mode intentionally permits retention of equal ties).

Video: train globally on a sampled clip, freeze the palette, quantize each
frame with bounded additional-error hysteresis, then delta-code indices. For
adaptive palette epochs, align new slots with cc_palette_align before
remapping; alignment alone does not eliminate the need to transmit new palette
entries or recompute indices. Neither temporal bounds nor palette alignment
guarantee a bitrate reduction; measure both quality and byte rate.

## SIMD and reproducibility

Scalar, SSE2, AVX2, AVX-512F and AArch64 NEON, using exact search and scalar
tails. Runtime x86 dispatch with GCC/Clang target attributes; no CPUID/XGETBV
hand-rolling, no variable alignment contract. Other compilers fall back to
scalar if unsupported. Disable FP contraction and fast math for matching
across backends; cross-platform floating point/libm may still differ near ties.
See [BENCHMARKS.md](BENCHMARKS.md), [ROADMAP.md](ROADMAP.md) and
[CHANGELOG.md](CHANGELOG.md). The C++ wrapper allocates its own vectors and
training workspace; the C API does not.
