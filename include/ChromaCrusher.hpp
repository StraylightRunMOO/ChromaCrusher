/**
 * @file ChromaCrusher.hpp
 * @brief Modern C++17 wrapper for ChromaCrusher.h
 * @author Sum Yung Ho
 * @version 4.0
 *
 * Features:
 *   - RAII wrapper for quantizer state
 *   - STL container integration
 *   - Template-based color space selection
 *   - Exception-safe API
 *   - Optional/expected-style error handling
 *   - Range-based for loop support
 *   - std::span support (C++20) with fallback
 */

#ifndef CHROMA_CRUSHER_HPP
#define CHROMA_CRUSHER_HPP

#include "ChromaCrusher.h"

/* Global namespace operators for C structs (required for std::vector comparison) */
inline bool operator==(const ColorRGB& a, const ColorRGB& b) {
    return a.r == b.r && a.g == b.g && a.b == b.b;
}
inline bool operator!=(const ColorRGB& a, const ColorRGB& b) {
    return !(a == b);
}

#include <cstdint>
#include <cstddef>
#include <vector>
#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <optional>
#include <algorithm>
#include <numeric>
#include <iterator>
#include <type_traits>
#include <utility>

#if __cplusplus >= 202002L
#include <span>
#define CC_HAS_SPAN 1
#else
#define CC_HAS_SPAN 0
#endif

namespace cc {

/* ============================================================================
 * Exception Types
 * ============================================================================ */

class QuantizeError : public std::runtime_error {
public:
    explicit QuantizeError(const std::string& msg) : std::runtime_error(msg) {}
};

class InvalidPaletteError : public QuantizeError {
public:
    explicit InvalidPaletteError(const std::string& msg) : QuantizeError("Invalid palette: " + msg) {}
};

class NotInitializedError : public QuantizeError {
public:
    NotInitializedError() : QuantizeError("Quantizer not initialized") {}
};

/* ============================================================================
 * Type Aliases and Traits
 * ============================================================================ */

using RGB = ColorRGB;
using YCbCr = ColorYCbCr;

#if CC_ENABLE_ALPHA
using RGBA = ColorRGBA;
#endif

#if CC_USE_OKLAB
using Oklab = ColorOklab;
#endif

/* Color type traits */
template<typename T>
struct is_color_type : std::false_type {};

template<>
struct is_color_type<RGB> : std::true_type {};

#if CC_ENABLE_ALPHA
template<>
struct is_color_type<RGBA> : std::true_type {};
#endif

/* ============================================================================
 * Palette Generation Options
 * ============================================================================ */

enum class PaletteAlgorithm {
    MedianCut,   /* Fast, variance-based splitting */
    KMeans       /* Slower, better quality */
};

struct PaletteOptions {
    PaletteAlgorithm algorithm = PaletteAlgorithm::MedianCut;
    int max_iterations = 100;     /* For K-means */
    double convergence_threshold = 0.001;
    bool use_openmp = true;
};

/* ============================================================================
 * Quantization Options
 * ============================================================================ */

struct QuantizeOptions {
    bool enable_dithering = true;
    bool use_temporal_coherence = false;
    int motion_threshold = 10;    /* For temporal coherence */
};

/* ============================================================================
 * Palette Class
 * ============================================================================ */

class Palette {
public:
    static constexpr size_t MaxSize = CC_PALETTE_SIZE;

    Palette() = default;
    
    explicit Palette(size_t size) : colors_(size) {}
    
    Palette(const RGB* data, size_t size) : colors_(data, data + size) {}
    
    template<size_t N>
    explicit Palette(const std::array<RGB, N>& arr) : colors_(arr.begin(), arr.end()) {}
    
    /* Generate palette from image */
    static Palette from_image(const RGB* image, size_t num_pixels, 
                              size_t target_colors,
                              const PaletteOptions& options = {});
    
    static Palette from_image(const std::vector<RGB>& image,
                              size_t target_colors,
                              const PaletteOptions& options = {});
    
#if CC_HAS_SPAN
    static Palette from_image(std::span<const RGB> image,
                              size_t target_colors,
                              const PaletteOptions& options = {});
#endif
    
    /* Element access */
    RGB& operator[](size_t idx) { return colors_[idx]; }
    const RGB& operator[](size_t idx) const { return colors_[idx]; }
    
    RGB& at(size_t idx) { return colors_.at(idx); }
    const RGB& at(size_t idx) const { return colors_.at(idx); }
    
    /* Iterators */
    auto begin() { return colors_.begin(); }
    auto end() { return colors_.end(); }
    auto begin() const { return colors_.begin(); }
    auto end() const { return colors_.end(); }
    
    /* Capacity */
    size_t size() const { return colors_.size(); }
    bool empty() const { return colors_.empty(); }
    void resize(size_t new_size) { colors_.resize(new_size); }
    void reserve(size_t capacity) { colors_.reserve(capacity); }
    
    /* Data access */
    RGB* data() { return colors_.data(); }
    const RGB* data() const { return colors_.data(); }
    
    /* Clear */
    void clear() { colors_.clear(); }
    
    /* Push back */
    void push_back(const RGB& color) { colors_.push_back(color); }
    void push_back(RGB&& color) { colors_.push_back(std::move(color)); }
    
    /* Comparison */
    bool operator==(const Palette& other) const {
        return colors_ == other.colors_;
    }
    bool operator!=(const Palette& other) const {
        return !(*this == other);
    }

private:
    std::vector<RGB> colors_;
};

/* ============================================================================
 * Quantized Image Class
 * ============================================================================ */

class QuantizedImage {
public:
    QuantizedImage() = default;
    
    QuantizedImage(int width, int height, std::vector<uint8_t> indices)
        : width_(width), height_(height), indices_(std::move(indices)) {}
    
    /* Access pixel index */
    uint8_t operator()(int x, int y) const {
        return indices_[y * width_ + x];
    }
    
    uint8_t& operator()(int x, int y) {
        return indices_[y * width_ + x];
    }
    
    uint8_t at(int x, int y) const {
        if (x < 0 || x >= width_ || y < 0 || y >= height_) {
            throw std::out_of_range("Pixel coordinates out of bounds");
        }
        return (*this)(x, y);
    }
    
    /* Convert back to RGB using palette */
    std::vector<RGB> to_rgb(const Palette& palette) const;
    
    /* Dimensions */
    int width() const { return width_; }
    int height() const { return height_; }
    size_t num_pixels() const { return indices_.size(); }
    
    /* Data access */
    const uint8_t* data() const { return indices_.data(); }
    uint8_t* data() { return indices_.data(); }
    
    const std::vector<uint8_t>& indices() const { return indices_; }
    std::vector<uint8_t>& indices() { return indices_; }
    
    /* Iterators */
    auto begin() { return indices_.begin(); }
    auto end() { return indices_.end(); }
    auto begin() const { return indices_.begin(); }
    auto end() const { return indices_.end(); }

private:
    int width_ = 0;
    int height_ = 0;
    std::vector<uint8_t> indices_;
};

/* ============================================================================
 * Main Quantizer Class (RAII Wrapper)
 * ============================================================================ */

class Quantizer {
public:
    Quantizer() = default;
    
    explicit Quantizer(const Palette& palette) {
        initialize(palette);
    }
    
    ~Quantizer() = default;
    
    /* Non-copyable but movable */
    Quantizer(const Quantizer&) = delete;
    Quantizer& operator=(const Quantizer&) = delete;
    
    Quantizer(Quantizer&& other) noexcept
        : state_(other.state_), initialized_(other.initialized_) {
        other.initialized_ = false;
    }
    
    Quantizer& operator=(Quantizer&& other) noexcept {
        if (this != &other) {
            state_ = other.state_;
            initialized_ = other.initialized_;
            other.initialized_ = false;
        }
        return *this;
    }
    
    /* Initialize with palette */
    void initialize(const Palette& palette);
    
    /* Check if initialized */
    bool initialized() const { return initialized_; }
    
    /* Get SIMD level being used */
    SimdLevel simd_level() const {
        if (!initialized_) throw NotInitializedError();
        return state_.simd_level;
    }
    
    /* Quantize single pixel */
    uint8_t quantize(const RGB& color) {
        if (!initialized_) throw NotInitializedError();
        return cc_quantize(&state_, &color);
    }
    
    /* Quantize batch of pixels */
    std::vector<uint8_t> quantize(const std::vector<RGB>& pixels);
    
#if CC_HAS_SPAN
    std::vector<uint8_t> quantize(std::span<const RGB> pixels);
#endif
    
    /* Quantize image */
    QuantizedImage quantize_image(const std::vector<RGB>& image, int width, int height);
    
    /* Quantize with dithering */
    QuantizedImage quantize_image_dithered(const std::vector<RGB>& image, int width, int height);
    
    /* Get palette color */
    RGB get_palette_color(uint8_t index) const {
        if (!initialized_) throw NotInitializedError();
        if (index >= CC_PALETTE_SIZE) throw std::out_of_range("Palette index out of range");
        return state_.palette_rgb[index];
    }
    
    /* Get full palette */
    Palette get_palette() const {
        if (!initialized_) throw NotInitializedError();
        return Palette(state_.palette_rgb, CC_PALETTE_SIZE);
    }
    
    /* Reset coherent cache */
    void reset_cache() {
        if (initialized_) state_.last_match_idx = 0;
    }

private:
    ChromaCrusherQuantizer state_;
    bool initialized_ = false;
};

/* ============================================================================
 * Image Metrics
 * ============================================================================ */

struct ImageMetrics {
    double mse;   /* Mean squared error */
    double psnr;  /* Peak signal-to-noise ratio in dB */
    double rmse;  /* Root mean squared error */
    
    static ImageMetrics compute(const std::vector<RGB>& original,
                                 const Palette& palette,
                                 const std::vector<uint8_t>& quantized);
    
    static ImageMetrics compute(const std::vector<RGB>& original,
                                 const std::vector<RGB>& reconstructed);
};

/* ============================================================================
 * Utility Functions
 * ============================================================================ */

/* Convert RGB to grayscale luminance */
inline uint8_t rgb_to_luminance(const RGB& c) {
    return static_cast<uint8_t>(
        0.299f * c.r + 0.587f * c.g + 0.114f * c.b
    );
}

/* Compute color distance in RGB space */
inline int color_distance_sq(const RGB& a, const RGB& b) {
    int dr = static_cast<int>(a.r) - static_cast<int>(b.r);
    int dg = static_cast<int>(a.g) - static_cast<int>(b.g);
    int db = static_cast<int>(a.b) - static_cast<int>(b.b);
    return dr*dr + dg*dg + db*db;
}

/* Blend two colors */
inline RGB blend_colors(const RGB& a, const RGB& b, float t) {
    return RGB{
        static_cast<uint8_t>(a.r * (1-t) + b.r * t),
        static_cast<uint8_t>(a.g * (1-t) + b.g * t),
        static_cast<uint8_t>(a.b * (1-t) + b.b * t)
    };
}

/* ============================================================================
 * Implementation
 * ============================================================================ */

/* Palette static methods */
inline Palette Palette::from_image(const RGB* image, size_t num_pixels,
                                    size_t target_colors,
                                    const PaletteOptions& options) {
    if (!image || num_pixels == 0) {
        throw InvalidPaletteError("Empty image");
    }
    if (target_colors == 0 || target_colors > MaxSize) {
        throw InvalidPaletteError("Invalid target color count");
    }
    
    Palette result(target_colors);
    int iterations = 0;
    
    if (options.algorithm == PaletteAlgorithm::KMeans) {
        iterations = cc_generate_palette_kmeans(
            image, num_pixels, result.data(), 
            static_cast<int>(target_colors),
            options.max_iterations
        );
        if (iterations < 0) {
            throw QuantizeError("K-means palette generation failed");
        }
    } else {
        int ret = cc_generate_palette_median_cut(
            image, num_pixels, result.data(),
            static_cast<int>(target_colors)
        );
        if (ret < 0) {
            throw QuantizeError("Median-cut palette generation failed");
        }
    }
    
    return result;
}

inline Palette Palette::from_image(const std::vector<RGB>& image,
                                    size_t target_colors,
                                    const PaletteOptions& options) {
    return from_image(image.data(), image.size(), target_colors, options);
}

#if CC_HAS_SPAN
inline Palette Palette::from_image(std::span<const RGB> image,
                                    size_t target_colors,
                                    const PaletteOptions& options) {
    return from_image(image.data(), image.size(), target_colors, options);
}
#endif

/* Quantizer methods */
inline void Quantizer::initialize(const Palette& palette) {
    if (palette.empty()) {
        throw InvalidPaletteError("Cannot initialize with empty palette");
    }
    
    /* Pad palette to CC_PALETTE_SIZE if needed */
    std::array<RGB, CC_PALETTE_SIZE> padded_palette;
    size_t copy_size = std::min(palette.size(), static_cast<size_t>(CC_PALETTE_SIZE));
    std::copy(palette.begin(), palette.begin() + copy_size, padded_palette.begin());
    
    /* Fill remainder with black */
    for (size_t i = copy_size; i < CC_PALETTE_SIZE; ++i) {
        padded_palette[i] = RGB{0, 0, 0};
    }
    
    int ret = cc_initialize(&state_, padded_palette.data());
    if (ret != 0) {
        throw QuantizeError("Failed to initialize quantizer");
    }
    
    initialized_ = true;
}

inline std::vector<uint8_t> Quantizer::quantize(const std::vector<RGB>& pixels) {
    if (!initialized_) throw NotInitializedError();
    
    std::vector<uint8_t> result(pixels.size());
    cc_quantize_batch(&state_, pixels.data(), result.data(), pixels.size());
    return result;
}

#if CC_HAS_SPAN
inline std::vector<uint8_t> Quantizer::quantize(std::span<const RGB> pixels) {
    if (!initialized_) throw NotInitializedError();
    
    std::vector<uint8_t> result(pixels.size());
    cc_quantize_batch(&state_, pixels.data(), result.data(), pixels.size());
    return result;
}
#endif

inline QuantizedImage Quantizer::quantize_image(const std::vector<RGB>& image, 
                                                 int width, int height) {
    if (!initialized_) throw NotInitializedError();
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("Invalid image dimensions");
    }
    if (static_cast<size_t>(width * height) != image.size()) {
        throw std::invalid_argument("Image size mismatch");
    }
    
    std::vector<uint8_t> indices(image.size());
    cc_quantize_batch(&state_, image.data(), indices.data(), image.size());
    
    return QuantizedImage(width, height, std::move(indices));
}

inline QuantizedImage Quantizer::quantize_image_dithered(const std::vector<RGB>& image,
                                                          int width, int height) {
#if CC_ENABLE_DITHER
    if (!initialized_) throw NotInitializedError();
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("Invalid image dimensions");
    }
    if (static_cast<size_t>(width * height) != image.size()) {
        throw std::invalid_argument("Image size mismatch");
    }
    
    std::vector<uint8_t> indices(image.size());
    cc_quantize_dither(&state_, image.data(), indices.data(), width, height);
    
    return QuantizedImage(width, height, std::move(indices));
#else
    (void)image; (void)width; (void)height;
    throw QuantizeError("Dithering not enabled at compile time");
#endif
}

/* QuantizedImage methods */
inline std::vector<RGB> QuantizedImage::to_rgb(const Palette& palette) const {
    std::vector<RGB> result;
    result.reserve(indices_.size());
    
    for (uint8_t idx : indices_) {
        if (static_cast<size_t>(idx) < palette.size()) {
            result.push_back(palette[idx]);
        } else {
            result.push_back(RGB{0, 0, 0});
        }
    }
    
    return result;
}

/* ImageMetrics methods */
inline ImageMetrics ImageMetrics::compute(const std::vector<RGB>& original,
                                           const Palette& palette,
                                           const std::vector<uint8_t>& quantized) {
    if (original.size() != quantized.size()) {
        throw std::invalid_argument("Size mismatch");
    }
    
    double mse = cc_calculate_mse(original.data(), palette.data(), 
                                    quantized.data(), original.size());
    
    return ImageMetrics{
        mse,
        cc_calculate_psnr(mse),
        std::sqrt(mse)
    };
}

inline ImageMetrics ImageMetrics::compute(const std::vector<RGB>& original,
                                           const std::vector<RGB>& reconstructed) {
    if (original.size() != reconstructed.size()) {
        throw std::invalid_argument("Size mismatch");
    }
    
    double mse = 0.0;
    for (size_t i = 0; i < original.size(); ++i) {
        mse += color_distance_sq(original[i], reconstructed[i]);
    }
    mse /= (original.size() * 3.0);
    
    return ImageMetrics{
        mse,
        cc_calculate_psnr(mse),
        std::sqrt(mse)
    };
}

/* ============================================================================
 * Convenience Functions
 * ============================================================================ */

/* One-shot quantize with palette generation */
inline QuantizedImage quantize_image(const std::vector<RGB>& image,
                                      int width, int height,
                                      size_t target_colors,
                                      bool use_dithering = true,
                                      const PaletteOptions& palette_options = {}) {
    /* Generate palette */
    Palette palette = Palette::from_image(image, target_colors, palette_options);
    
    /* Create quantizer */
    Quantizer quantizer(palette);
    
    /* Quantize */
    if (use_dithering) {
        return quantizer.quantize_image_dithered(image, width, height);
    } else {
        return quantizer.quantize_image(image, width, height);
    }
}

/* One-shot quantize with existing palette */
inline QuantizedImage quantize_image(const std::vector<RGB>& image,
                                      int width, int height,
                                      const Palette& palette,
                                      bool use_dithering = true) {
    Quantizer quantizer(palette);
    
    if (use_dithering) {
        return quantizer.quantize_image_dithered(image, width, height);
    } else {
        return quantizer.quantize_image(image, width, height);
    }
}

/* ============================================================================
 * Iterator Adapters
 * ============================================================================ */

/* Range-based palette iteration */
class PaletteRange {
public:
    explicit PaletteRange(const Palette& palette) : palette_(palette) {}
    
    auto begin() const { return palette_.begin(); }
    auto end() const { return palette_.end(); }
    
private:
    const Palette& palette_;
};

} /* namespace cc */

#endif /* CHROMA_CRUSHER_HPP */
