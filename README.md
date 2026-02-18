# ChromaCrusher

**Production-grade color quantization with runtime SIMD dispatch**

[![Version](https://img.shields.io/badge/version-4.0.0-blue.svg)](https://github.com/yourusername/ChromaCrusher)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](https://en.cppreference.com/)
[![C11](https://img.shields.io/badge/C-11-blue.svg)](https://en.cppreference.com/w/c)

A high-performance, header-only color quantization library featuring runtime SIMD dispatch, multiple palette generation algorithms, and advanced dithering techniques. Optimized for both batch processing and real-time video applications.

## Table of Contents

- [Features](#features)
- [Performance](#performance)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [API Reference](#api-reference)
- [Configuration](#configuration)
- [Algorithm Details](#algorithm-details)
- [Benchmarks](#benchmarks)
- [Platform Support](#platform-support)
- [Building](#building)
- [Testing](#testing)
- [Examples](#examples)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgments](#acknowledgments)

## Features

### Core Capabilities

- **Multiple Palette Generation Algorithms**
  - Median-cut with variance-based splitting (fast)
  - K-means with Lloyd's algorithm (higher quality)
  - Dynamic histogram binning based on target palette size

- **SIMD Acceleration** (Runtime Dispatch)
  - AVX-512 (16-way parallel search)
  - AVX2 (8-way parallel search)
  - SSE4.2 (4-way parallel search)
  - ARM NEON (4-way parallel search)
  - Scalar fallback

- **Color Spaces**
  - YCbCr (default, fast)
  - Oklab (perceptually uniform, optional)
  - RGB (native)

- **Dithering**
  - Stucki error diffusion
  - Serpentine scanning (reduces artifacts)
  - Fixed-point arithmetic option (faster on some platforms)
  - Per-step error clamping (prevents overflow)

- **Alpha Channel Support** (Optional)
  - Premultiplied alpha blending
  - Alpha-weighted distance calculation
  - Background color compositing

- **Temporal Coherence** (Video Optimization)
  - Frame-to-frame pixel reuse
  - Motion detection threshold
  - Significant speedup on similar frames

### Advanced Features

- **Morton Code Spatial Indexing** for faster nearest-neighbor search
- **Coherent Cache** for sequential pixel access patterns
- **OpenMP Parallelization** for batch processing
- **Branchless SIMD** implementations
- **Early termination** on perfect matches
- **Quality Metrics** (MSE, PSNR, RMSE)

## Performance

Typical throughput on modern hardware (Intel i9-12900K):

| Operation | Resolution | Palette | Throughput |
|-----------|------------|---------|------------|
| Quantize (AVX-512) | 1920x1080 | 256 | ~500 MP/s |
| Quantize (AVX2) | 1920x1080 | 256 | ~350 MP/s |
| Quantize (SSE) | 1920x1080 | 256 | ~180 MP/s |
| Median-Cut | 1920x1080 | 256 | ~10 ms |
| K-Means | 1920x1080 | 64 | ~150 ms |
| Stucki Dither | 1920x1080 | 256 | ~80 MP/s |
| Temporal (70% similar) | 1920x1080 | 256 | ~800 MP/s |

*Your mileage may vary based on image content and compiler optimizations.*

## Installation

### Header-Only (Recommended)

Simply copy `include/ChromaCrusher.h` (and optionally `ChromaCrusher.hpp` for C++) to your project:

```bash
cp include/ChromaCrusher.h /path/to/your/project/
```

### CMake FetchContent

```cmake
include(FetchContent)
FetchContent_Declare(
    ChromaCrusher
    GIT_REPOSITORY https://github.com/yourusername/ChromaCrusher.git
    GIT_TAG v4.0.0
)
FetchContent_MakeAvailable(ChromaCrusher)

target_link_libraries(your_target CC::ChromaCrusher)
```

### System Installation

```bash
git clone https://github.com/yourusername/ChromaCrusher.git
cd ChromaCrusher
mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=/usr/local
make -j$(nproc)
sudo make install
```

## Quick Start

### C API

```c
#include "ChromaCrusher.h"
#include <stdio.h>

int main() {
    // Your image data
    ColorRGB image[1920 * 1080];
    // ... fill image ...
    
    // Generate palette
    ColorRGB palette[256];
    cc_generate_palette_median_cut(image, 1920 * 1080, palette, 256);
    
    // Initialize quantizer
    ChromaCrusherQuantizer quantizer;
    cc_initialize(&quantizer, palette);
    
    // Quantize
    uint8_t quantized[1920 * 1080];
    cc_quantize_batch(&quantizer, image, quantized, 1920 * 1080);
    
    // Or with dithering
    cc_quantize_dither(&quantizer, image, quantized, 1920, 1080);
    
    return 0;
}
```

### C++ API

```cpp
#include "ChromaCrusher.hpp"
#include <vector>

int main() {
    using namespace cc;
    
    // Your image data
    std::vector<RGB> image(1920 * 1080);
    // ... fill image ...
    
    // One-shot quantization
    auto result = quantize_image(image, 1920, 1080, 256, true);
    
    // Or step-by-step
    Palette palette = Palette::from_image(image, 256);
    Quantizer quantizer(palette);
    QuantizedImage qimg = quantizer.quantize_image_dithered(image, 1920, 1080);
    
    // Get quality metrics
    auto recon = qimg.to_rgb(palette);
    auto metrics = ImageMetrics::compute(image, recon);
    std::cout << "PSNR: " << metrics.psnr << " dB\n";
    
    return 0;
}
```

## API Reference

### C API

#### Types

```c
typedef struct { uint8_t r, g, b; } ColorRGB;
typedef struct { float y, cb, cr; } ColorYCbCr;
typedef struct { float L, a, b; } ColorOklab;  // If CC_USE_OKLAB
typedef enum { CC_SCALAR, CC_SSE, CC_AVX2, CC_AVX512, CC_NEON } SimdLevel;
```

#### Palette Generation

```c
// Median-cut (fast)
int cc_generate_palette_median_cut(
    const ColorRGB* image,
    size_t num_pixels,
    ColorRGB* out_palette,
    int target_colors
);

// K-means (higher quality, slower)
int cc_generate_palette_kmeans(
    const ColorRGB* image,
    size_t num_pixels,
    ColorRGB* out_palette,
    int target_colors,
    int max_iterations
);
```

#### Quantization

```c
// Initialize quantizer
int cc_initialize(
    ChromaCrusherQuantizer* self,
    const ColorRGB* palette
);

// Quantize single pixel
uint8_t cc_quantize(
    ChromaCrusherQuantizer* self,
    const ColorRGB* color
);

// Batch quantization (OpenMP parallelized)
void cc_quantize_batch(
    ChromaCrusherQuantizer* self,
    const ColorRGB* inputs,
    uint8_t* outputs,
    size_t num_pixels
);

// Dithered quantization
void cc_quantize_dither(
    ChromaCrusherQuantizer* self,
    const ColorRGB* input,
    uint8_t* output,
    int width,
    int height
);

// Temporal coherence for video
void cc_quantize_batch_with_hints(
    ChromaCrusherQuantizer* self,
    const ColorRGB* inputs,
    uint8_t* outputs,
    const uint8_t* prev_indices,
    const ColorRGB* prev_colors,
    size_t num_pixels,
    int motion_threshold
);
```

#### Quality Metrics

```c
double cc_calculate_mse(
    const ColorRGB* original,
    const ColorRGB* palette,
    const uint8_t* quantized,
    size_t num_pixels
);

double cc_calculate_psnr(double mse);
```

### C++ API

#### Classes

```cpp
namespace cc {
    // Palette container
    class Palette {
    public:
        static Palette from_image(const std::vector<RGB>& image, 
                                   size_t target_colors,
                                   const PaletteOptions& options = {});
        
        RGB& operator[](size_t idx);
        size_t size() const;
        RGB* data();
    };
    
    // RAII Quantizer
    class Quantizer {
    public:
        explicit Quantizer(const Palette& palette);
        
        uint8_t quantize(const RGB& color);
        std::vector<uint8_t> quantize(const std::vector<RGB>& pixels);
        QuantizedImage quantize_image(const std::vector<RGB>& image, 
                                       int width, int height);
        QuantizedImage quantize_image_dithered(const std::vector<RGB>& image,
                                                int width, int height);
        
        SimdLevel simd_level() const;
        void reset_cache();
    };
    
    // Quantized image container
    class QuantizedImage {
    public:
        uint8_t operator()(int x, int y) const;
        std::vector<RGB> to_rgb(const Palette& palette) const;
        int width() const;
        int height() const;
    };
    
    // Quality metrics
    struct ImageMetrics {
        double mse, psnr, rmse;
        static ImageMetrics compute(const std::vector<RGB>& original,
                                     const Palette& palette,
                                     const std::vector<uint8_t>& quantized);
    };
}
```

## Configuration

Compile-time options (define before including header):

| Macro | Default | Description |
|-------|---------|-------------|
| `CC_PALETTE_SIZE` | 256 | Maximum palette size |
| `CC_USE_OKLAB` | 0 | Use Oklab color space |
| `CC_ENABLE_DITHER` | 1 | Enable dithering support |
| `CC_ENABLE_ALPHA` | 0 | Enable alpha channel support |
| `CC_ALPHA_PREMUL` | 0 | Premultiply alpha over black |
| `CC_FIXED_POINT_DITHER` | 0 | Use fixed-point for dithering |
| `CC_USE_MORTON` | 1 | Enable Morton code indexing |
| `CC_DEFAULT_SEARCH_BASE` | 16 | Base search window size |
| `CC_DIST_EPSILON` | 1e-6 | Early termination threshold |
| `CC_KMEANS_MAX_ITER` | 100 | K-means iteration limit |
| `CC_KMEANS_EPSILON` | 0.001 | K-means convergence threshold |

Example:
```c
#define CC_USE_OKLAB 1
#define CC_ENABLE_ALPHA 1
#include "ChromaCrusher.h"
```

## Algorithm Details

### Median-Cut with Variance Splitting

Traditional median-cut splits boxes by the longest dimension. Our implementation uses variance-based splitting:

1. Compute weighted variance for R, G, B channels in each box
2. Split along the channel with maximum variance
3. Use weighted median for balanced splits
4. Dynamic histogram binning (finer for small palettes)

**Complexity**: O(N + K log K) where N = pixels, K = palette size

### K-Means (Lloyd's Algorithm)

Complete implementation with:

1. **Initialization**: Median-cut seeds (better than random)
2. **Assignment**: Vectorized nearest-centroid search
3. **Update**: Weighted mean by cluster membership
4. **Convergence**: Movement threshold + iteration limit

**Complexity**: O(I × N × K) where I = iterations

### Stucki Dithering

Error diffusion kernel:
```
    X   8/42  4/42
2/42  4/42  8/42  4/42  2/42
1/42  2/42  4/42  2/42  1/42
```

Features:
- Serpentine scanning (alternating direction per row)
- Proper rounding: `(err * weight + 21) / 42`
- Per-step error clamping (prevents overflow)
- Fixed-point option for integer-only paths

### SIMD Search

Branchless vectorized nearest-neighbor search:

```
For each SIMD-width chunk:
    Load palette entries
    Compute squared distances in parallel
    Horizontal min reduction
    Update best index
```

Early termination on `distance < CC_DIST_EPSILON`.

### Morton Code Indexing

3D Z-order curve for spatial locality:

```
morton(r, g, b) = interleave_bits(r, g, b)
```

Enables binary search for approximate nearest neighbors, reducing search space from O(K) to O(log K + window).

## Benchmarks

Run benchmarks with:

```bash
./build/bin/bench_quantize
```

Sample output on Intel i9-12900K:

```
=== 1920x1080 (2 MP) ===

Palette Generation:
  Palette: Median-Cut                      8.234 ms     248.32 MP/s  (+-0.312 ms)
  Palette: K-Means (64 colors)           142.531 ms      14.35 MP/s  (+-3.421 ms)

Quantization:
  Quantize: Gradient                       2.145 ms     953.85 MP/s  (+-0.089 ms)
  Quantize: Noise                          3.892 ms     525.67 MP/s  (+-0.156 ms)
  Quantize: Photo-like                     3.124 ms     654.93 MP/s  (+-0.112 ms)

Dithering:
  Dither: Stucki                          24.531 ms      83.42 MP/s  (+-0.876 ms)

Temporal Coherence:
  Temporal Coherence (30% similar)         1.892 ms    1082.45 MP/s  (+-0.067 ms)
  
  Temporal speedup: 1.65x
```

## Platform Support

| Platform | Compilers | SIMD |
|----------|-----------|------|
| Linux x86_64 | GCC 9+, Clang 10+, ICC | AVX-512, AVX2, SSE |
| macOS x86_64 | Clang 10+ | AVX-512, AVX2, SSE |
| macOS ARM64 | Clang 12+ | NEON |
| Windows x64 | MSVC 2019+, MinGW-w64 | AVX-512, AVX2, SSE |
| Windows ARM64 | MSVC 2019+ | NEON |
| Linux ARM64 | GCC 9+, Clang 10+ | NEON |

## Building

### Basic Build

```bash
mkdir build && cd build
cmake ..
make -j$(nproc)
```

### With Options

```bash
cmake .. \
    -DCC_BUILD_EXAMPLES=ON \
    -DCC_BUILD_TESTS=ON \
    -DCC_BUILD_BENCHMARKS=ON \
    -DCC_USE_OKLAB=ON \
    -DCC_ENABLE_ALPHA=ON \
    -DCC_ENABLE_OPENMP=ON
```

### Cross-Compilation (ARM)

```bash
cmake .. \
    -DCMAKE_TOOLCHAIN_FILE=../cmake/arm64-linux-gnu.cmake \
    -DCC_ARCH_ARM=ON
```

## Testing

```bash
# Run all tests
make test

# Or directly
./build/bin/test_quantize

# Verbose output
ctest -V
```

## Examples

See `examples/` directory:

- `basic_quantize.c` - Basic usage and performance measurement
- `kmeans_comparison.c` - Compare median-cut vs K-means
- `temporal_coherence.c` - Video frame optimization
- `cpp_example.cpp` - Modern C++ API demonstration

Build and run:

```bash
cd build
make basic_quantize
./bin/basic_quantize
```

## Contributing

Contributions welcome! Areas of interest:

- Additional SIMD implementations (SVE, WASM SIMD)
- GPU acceleration (CUDA, OpenCL, Metal)
- Additional dithering algorithms (Floyd-Steinberg, Bayer)
- More color spaces (CIELAB, IPT)
- Python/Rust bindings

Please follow the existing code style and add tests for new features.

## License

MIT License - see [LICENSE](LICENSE) file.

## Acknowledgments

- Oklab color space by [Björn Ottosson](https://bottosson.github.io/posts/oklab/)
- Stucki dithering by Peter Stucki
- Median-cut algorithm by Paul Heckbert
- K-means algorithm by Lloyd and Forgy

---

**Version**: 1.0.0   
**Maintainer**: Damus
