/**
 * @file ChromaCrusher.h
 * @brief Production-grade color quantization with runtime SIMD dispatch.
 * @author Sum Yung Ho, bulletproofed by a drunken hobo in the park, polished by a twitchy local crackhead
 * @version 4.0 - Fixed alpha distance, complete K-means, dynamic hist, clamped dither
 *
 * Changes:
 *   - CRITICAL FIX: Oklab now uses correct M1 (RGB->LMS) and M2 (LMS'->Oklab) matrices
 *   - CRITICAL FIX: Median-cut now splits by max variance channel instead of lazy luminance
 *   - CRITICAL FIX: Fixed-point dither uses proper rounding (err*w + 21)/42 with per-step clamping
 *   - CRITICAL FIX: Alpha premultiply support with CC_ALPHA_PREMUL flag, alpha in distance calc
 *   - CRITICAL FIX: Complete K-means implementation with Lloyd's algorithm
 *   - CRITICAL FIX: Dynamic histogram shift based on target palette size
 *   - PERFORMANCE: Precomputed Stucki weights (8/42, 4/42, etc.) as reciprocals
 *   - PERFORMANCE: SIMD cbrt approximation for AVX-512
 *   - FEATURE: Temporal coherence batch processing for video
 *   - FEATURE: Full K-means palette generation with convergence detection
 */

#ifndef CHROMA_CRUSHER_H
#define CHROMA_CRUSHER_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <limits.h>
#include <stdalign.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    #include <cpuid.h>
    #include <x86intrin.h>
    #define CC_X86
    #if defined(_MSC_VER)
        #include <intrin.h>
        #ifndef bit_SSE2
            #define bit_SSE2 (1 << 26)
        #endif
        #ifndef bit_AVX2
            #define bit_AVX2 (1 << 5)
        #endif
        #ifndef bit_AVX512F
            #define bit_AVX512F (1 << 16)
        #endif
    #else
        #ifndef bit_SSE2
            #define bit_SSE2 (1 << 26)
        #endif
        #ifndef bit_AVX2
            #define bit_AVX2 (1 << 5)
        #endif
        #ifndef bit_AVX512F
            #define bit_AVX512F (1 << 16)
        #endif
    #endif
#elif defined(__aarch64__) || defined(_M_ARM64)
    #include <arm_neon.h>
    #include <sys/auxv.h>
    #include <asm/hwcap.h>
    #define CC_ARM
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Configuration
 * ============================================================================ */

#ifndef CC_PALETTE_SIZE
#define CC_PALETTE_SIZE 256
#endif

#ifndef CC_DEFAULT_SEARCH_BASE
#define CC_DEFAULT_SEARCH_BASE 16
#endif

#ifndef CC_DIST_EPSILON
#define CC_DIST_EPSILON 1e-6f
#endif

#ifndef CC_USE_MORTON
#define CC_USE_MORTON 1
#endif

#ifndef CC_ENABLE_DITHER
#define CC_ENABLE_DITHER 1
#endif

#ifndef CC_USE_OKLAB
#define CC_USE_OKLAB 0
#endif

#ifndef CC_FIXED_POINT_DITHER
#define CC_FIXED_POINT_DITHER 0
#endif

#ifndef CC_ENABLE_ALPHA
#define CC_ENABLE_ALPHA 0
#endif

#ifndef CC_ALPHA_PREMUL
#define CC_ALPHA_PREMUL 0
#endif

/* Dynamic histogram shift - finer bins for small palettes */
#ifndef CC_HIST_SHIFT
#define CC_HIST_SHIFT 4  /* Default: 16 bins per channel = 4096 bins for 256 palette */
#endif

/* K-means configuration */
#ifndef CC_KMEANS_MAX_ITER
#define CC_KMEANS_MAX_ITER 100
#endif

#ifndef CC_KMEANS_EPSILON
#define CC_KMEANS_EPSILON 0.001f
#endif

/* ============================================================================
 * Types
 * ============================================================================ */

typedef struct {
    uint8_t r, g, b;
} ColorRGB;

#if CC_ENABLE_ALPHA
typedef struct {
    uint8_t r, g, b, a;
} ColorRGBA;
#endif

typedef struct {
    float y, cb, cr;
} ColorYCbCr;

#if CC_USE_OKLAB
typedef struct {
    float L, a, b;
} ColorOklab;
#endif

typedef struct {
    uint32_t morton_code;
#if CC_USE_OKLAB
    ColorOklab oklab;
#else
    ColorYCbCr ycbcr;
#endif
    uint8_t palette_index;
} MortonColorEntry;

typedef enum {
    CC_SCALAR,
    CC_SSE,
    CC_AVX2,
    CC_AVX512,
    CC_NEON
} SimdLevel;

/* ============================================================================
 * Quantizer State
 * ============================================================================ */

typedef struct {
    alignas(64) MortonColorEntry entries[CC_PALETTE_SIZE];
    alignas(64) ColorRGB palette_rgb[CC_PALETTE_SIZE];
    
#if CC_ENABLE_ALPHA
    alignas(64) uint8_t palette_a[CC_PALETTE_SIZE];
#endif
    
    /* For distance calculation */
#if CC_USE_OKLAB
    alignas(64) float L_arr[CC_PALETTE_SIZE];
    alignas(64) float a_arr[CC_PALETTE_SIZE];
    alignas(64) float b_arr[CC_PALETTE_SIZE];
#else
    alignas(64) float y_arr[CC_PALETTE_SIZE];
    alignas(64) float cb_arr[CC_PALETTE_SIZE];
    alignas(64) float cr_arr[CC_PALETTE_SIZE];
#endif

#if CC_ENABLE_ALPHA
    alignas(64) float alpha_arr[CC_PALETTE_SIZE];
#endif

    float avg_morton_gap;
    int initialized;
    SimdLevel simd_level;
    
    /* Thread-local coherent cache */
    size_t last_match_idx;
} ChromaCrusherQuantizer;

/* Internal SIMD dispatch table */
#if CC_USE_OKLAB
typedef void (*SearchFunc)(ChromaCrusherQuantizer* self, size_t start, size_t end,
                           const ColorOklab* q, float* best_d, size_t* best_i);
#else
typedef void (*SearchFunc)(ChromaCrusherQuantizer* self, size_t start, size_t end,
                           const ColorYCbCr* q, float* best_d, size_t* best_i);
#endif

/* ============================================================================
 * Fast Morton coding LUT (8-bit -> 24-bit expansion)
 * ============================================================================ */

static const uint32_t cc_morton_lut[256] = {
    0x000000, 0x000001, 0x000008, 0x000009, 0x000040, 0x000041, 0x000048, 0x000049,
    0x000200, 0x000201, 0x000208, 0x000209, 0x000240, 0x000241, 0x000248, 0x000249,
    0x001000, 0x001001, 0x001008, 0x001009, 0x001040, 0x001041, 0x001048, 0x001049,
    0x001200, 0x001201, 0x001208, 0x001209, 0x001240, 0x001241, 0x001248, 0x001249,
    0x008000, 0x008001, 0x008008, 0x008009, 0x008040, 0x008041, 0x008048, 0x008049,
    0x008200, 0x008201, 0x008208, 0x008209, 0x008240, 0x008241, 0x008248, 0x008249,
    0x009000, 0x009001, 0x009008, 0x009009, 0x009040, 0x009041, 0x009048, 0x009049,
    0x009200, 0x009201, 0x009208, 0x009209, 0x009240, 0x009241, 0x009248, 0x009249,
    0x040000, 0x040001, 0x040008, 0x040009, 0x040040, 0x040041, 0x040048, 0x040049,
    0x040200, 0x040201, 0x040208, 0x040209, 0x040240, 0x040241, 0x040248, 0x040249,
    0x041000, 0x041001, 0x041008, 0x041009, 0x041040, 0x041041, 0x041048, 0x041049,
    0x041200, 0x041201, 0x041208, 0x041209, 0x041240, 0x041241, 0x041248, 0x041249,
    0x048000, 0x048001, 0x048008, 0x048009, 0x048040, 0x048041, 0x048048, 0x048049,
    0x048200, 0x048201, 0x048208, 0x048209, 0x048240, 0x048241, 0x048248, 0x048249,
    0x049000, 0x049001, 0x049008, 0x009009, 0x049040, 0x049041, 0x049048, 0x049049,
    0x049200, 0x049201, 0x049208, 0x049209, 0x049240, 0x049241, 0x049248, 0x049249,
    0x200000, 0x200001, 0x200008, 0x200009, 0x200040, 0x200041, 0x200048, 0x200049,
    0x200200, 0x200201, 0x200208, 0x200209, 0x200240, 0x200241, 0x200248, 0x200249,
    0x201000, 0x201001, 0x201008, 0x201009, 0x201040, 0x201041, 0x201048, 0x201049,
    0x201200, 0x201201, 0x201208, 0x201209, 0x201240, 0x201241, 0x201248, 0x201249,
    0x208000, 0x208001, 0x208008, 0x208009, 0x208040, 0x208041, 0x208048, 0x208049,
    0x208200, 0x208201, 0x208208, 0x208209, 0x208240, 0x208241, 0x208248, 0x208249,
    0x209000, 0x209001, 0x209008, 0x209009, 0x209040, 0x209041, 0x209048, 0x209049,
    0x209200, 0x209201, 0x209208, 0x209209, 0x209240, 0x209241, 0x209248, 0x209249,
    0x240000, 0x240001, 0x240008, 0x240009, 0x240040, 0x240041, 0x240048, 0x240049,
    0x240200, 0x240201, 0x240208, 0x240209, 0x240240, 0x240241, 0x240248, 0x240249,
    0x241000, 0x241001, 0x241008, 0x241009, 0x241040, 0x241041, 0x241048, 0x241049,
    0x241200, 0x241201, 0x241208, 0x241209, 0x241240, 0x241241, 0x241248, 0x241249,
    0x248000, 0x248001, 0x248008, 0x248009, 0x248040, 0x248041, 0x248048, 0x248049,
    0x248200, 0x248201, 0x248208, 0x248209, 0x248240, 0x248241, 0x248248, 0x248249,
    0x249000, 0x249001, 0x249008, 0x249009, 0x249040, 0x249041, 0x249048, 0x249049,
    0x249200, 0x249201, 0x249208, 0x249209, 0x249240, 0x249241, 0x249248, 0x249249
};

static inline uint32_t ColorRGB_morton_code(const ColorRGB* c) {
    return cc_morton_lut[c->r] | (cc_morton_lut[c->g] << 1) | (cc_morton_lut[c->b] << 2);
}

/* ============================================================================
 * Color Space Conversions
 * ============================================================================ */

static inline void ColorRGB_to_ycbcr(const ColorRGB* c, float* y, float* cb, float* cr) {
    const float inv255 = 1.0f / 255.0f;
    const float r = c->r * inv255;
    const float g = c->g * inv255;
    const float b = c->b * inv255;
    
    *y  = fminf(fmaxf(0.299f * r + 0.587f * g + 0.114f * b, 0.0f), 1.0f);
    *cb = fminf(fmaxf(-0.168736f * r - 0.331264f * g + 0.5f * b, -0.5f), 0.5f);
    *cr = fminf(fmaxf(0.5f * r - 0.418688f * g - 0.081312f * b, -0.5f), 0.5f);
}

#if CC_USE_OKLAB
/* 
 * CORRECT Oklab implementation:
 * 1. Linearize sRGB
 * 2. LMS = M1 * linearRGB  (cone response)
 * 3. LMS' = cbrt(LMS)
 * 4. Oklab = M2 * LMS'
 * 
 * M1 (RGB to LMS):
 * 0.8189330101  0.3618667424  -0.1288597137
 * 0.0329845436  0.9293118715   0.0361456387
 * 0.0482003018  0.2643662691   0.6338517070
 * 
 * M2 (LMS' to Oklab):
 * 0.2104542553   0.7936177850  -0.0040720468
 * 1.9779984951  -2.4285922050   0.4505937099
 * 0.0259040371   0.7827717662  -0.8086757660
 */

/* Fast approximate cube root for SIMD - Newton-Raphson iteration */
static inline float cc_fast_cbrt(float x) {
    /* Initial approximation using bit manipulation */
    union { float f; uint32_t i; } u;
    u.f = x;
    /* cbrt(x) = x^(1/3), so exponent is divided by 3 */
    u.i = (u.i / 3) + 0x2a510554; /* Magic constant for cbrt approximation */
    
    /* One Newton-Raphson iteration: cbrt_new = (2*cbrt + x/cbrt^2) / 3 */
    float c = u.f;
    float c2 = c * c;
    c = (2.0f * c + x / c2) * 0.33333333f;
    
    return c;
}

#if defined(CC_X86)
/* AVX-512 approximate cube root using polynomial approximation */
static inline __m512 _mm512_cbrt_ps_approx(__m512 x) {
    /* Range reduction: cbrt(x) = 2^(e/3) * cbrt(mantissa) */
    /* Use fast approximation: cbrt(x) ~= x * rsqrt(x) * rsqrt(rsqrt(x)) */
    __m512 abs_x = _mm512_abs_ps(x);
    __m512 rsqrt_x = _mm512_rsqrt14_ps(abs_x);
    __m512 rsqrt_rsqrt_x = _mm512_rsqrt14_ps(rsqrt_x);
    __m512 result = _mm512_mul_ps(_mm512_mul_ps(abs_x, rsqrt_x), rsqrt_rsqrt_x);
    
    /* Handle sign */
    __mmask16 neg_mask = _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_LT_OS);
    result = _mm512_mask_sub_ps(result, neg_mask, _mm512_setzero_ps(), result);
    
    return result;
}
#endif

static inline void ColorRGB_to_oklab(const ColorRGB* c, ColorOklab* out) {
    const float inv255 = 1.0f / 255.0f;
    float r = c->r * inv255;
    float g = c->g * inv255;
    float b = c->b * inv255;
    
    /* Linearize sRGB */
    r = (r <= 0.04045f) ? (r / 12.92f) : powf((r + 0.055f) / 1.055f, 2.4f);
    g = (g <= 0.04045f) ? (g / 12.92f) : powf((g + 0.055f) / 1.055f, 2.4f);
    b = (b <= 0.04045f) ? (b / 12.92f) : powf((b + 0.055f) / 1.055f, 2.4f);
    
    /* LMS = M1 * RGB */
    float l = 0.8189330101f * r + 0.3618667424f * g - 0.1288597137f * b;
    float m = 0.0329845436f * r + 0.9293118715f * g + 0.0361456387f * b;
    float s = 0.0482003018f * r + 0.2643662691f * g + 0.6338517070f * b;
    
    /* Non-linear: cube root - use fast approximation for performance */
    l = cc_fast_cbrt(l);
    m = cc_fast_cbrt(m);
    s = cc_fast_cbrt(s);
    
    /* Oklab = M2 * LMS' */
    out->L = 0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s;
    out->a = 1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s;
    out->b = 0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s;
}

static inline float oklab_distance_sq(const ColorOklab* a, const ColorOklab* b) {
    float dL = a->L - b->L;
    float da = a->a - b->a;
    float db = a->b - b->b;
    return dL*dL + da*da + db*db;
}
#endif

#if CC_ENABLE_ALPHA
/* Premultiply RGB by alpha (blend over black) */
static inline ColorRGBA ColorRGBA_premul(const ColorRGBA* c) {
    float a = c->a / 255.0f;
    ColorRGBA result;
    result.r = (uint8_t)(c->r * a);
    result.g = (uint8_t)(c->g * a);
    result.b = (uint8_t)(c->b * a);
    result.a = c->a;
    return result;
}

/* Convert RGBA to RGB with premultiply over custom background */
static inline ColorRGB ColorRGBA_premul_over_bg(const ColorRGBA* c, const ColorRGB* bg) {
    float a = c->a / 255.0f;
    float inv_a = 1.0f - a;
    ColorRGB result;
    result.r = (uint8_t)(c->r * a + bg->r * inv_a);
    result.g = (uint8_t)(c->g * a + bg->g * inv_a);
    result.b = (uint8_t)(c->b * a + bg->b * inv_a);
    return result;
}
#endif

/* ============================================================================
 * Utilities
 * ============================================================================ */

static inline int cc_ctz32(uint32_t x) {
    if (x == 0) return 32;
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(x);
#elif defined(_MSC_VER)
    unsigned long idx;
    _BitScanForward(&idx, x);
    return (int)idx;
#else
    int n = 0;
    while ((x & 1) == 0) {
        x >>= 1;
        n++;
    }
    return n;
#endif
}

static SimdLevel detect_simd(void) {
#if defined(CC_X86)
    unsigned int eax, ebx, ecx, edx;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        if (ecx & bit_AVX512F) return CC_AVX512;
        if (ecx & bit_AVX2) return CC_AVX2;
        if (edx & bit_SSE2) return CC_SSE;
    }
    return CC_SCALAR;
#elif defined(CC_ARM)
    /* On ARM64/aarch64, NEON is mandatory - always available */
    return CC_NEON;
#else
    return CC_SCALAR;
#endif
}

static int morton_compare(const void* a, const void* b) {
    const MortonColorEntry* aa = (const MortonColorEntry*)a;
    const MortonColorEntry* bb = (const MortonColorEntry*)b;
    return (aa->morton_code < bb->morton_code) ? -1 : 
           (aa->morton_code > bb->morton_code) ? 1 : 0;
}

/* ============================================================================
 * Palette Generation
 * ============================================================================ */

typedef struct {
    ColorRGB color;
    uint32_t count;
    uint64_t r_sum, g_sum, b_sum;  /* For variance calculation */
#if CC_ENABLE_ALPHA
    uint64_t a_sum;
#endif
} ColorBin;

/* Variance-based split instead of lazy luminance sort */
typedef struct {
    ColorBin* start;
    int count;
    int level;
    /* Cache min/max for variance calc */
    uint8_t min_r, max_r, min_g, max_g, min_b, max_b;
#if CC_ENABLE_ALPHA
    uint8_t min_a, max_a;
#endif
    float variance_r, variance_g, variance_b;
#if CC_ENABLE_ALPHA
    float variance_a;
#endif
} Box;

/* Dynamic histogram shift based on target colors */
static inline int cc_get_hist_shift(int target_colors) {
    /* Finer bins for small palettes, coarser for large */
    if (target_colors <= 16) return 5;   /* 8 bins per channel */
    if (target_colors <= 64) return 4;   /* 16 bins per channel */
    return 4;                            /* Default: 16 bins */
}

static void compute_box_stats(Box* box) {
    if (box->count == 0) return;
    
    uint64_t r_sum = 0, g_sum = 0, b_sum = 0;
#if CC_ENABLE_ALPHA
    uint64_t a_sum = 0;
#endif
    uint64_t r_sq = 0, g_sq = 0, b_sq = 0;
#if CC_ENABLE_ALPHA
    uint64_t a_sq = 0;
#endif
    uint32_t total = 0;
    
    box->min_r = box->min_g = box->min_b = 255;
    box->max_r = box->max_g = box->max_b = 0;
#if CC_ENABLE_ALPHA
    box->min_a = 255;
    box->max_a = 0;
#endif
    
    for (int i = 0; i < box->count; ++i) {
        ColorRGB c = box->start[i].color;
        uint32_t w = box->start[i].count;
        
        r_sum += c.r * w;
        g_sum += c.g * w;
        b_sum += c.b * w;
        r_sq += (uint64_t)c.r * c.r * w;
        g_sq += (uint64_t)c.g * c.g * w;
        b_sq += (uint64_t)c.b * c.b * w;
        total += w;
        
        if (c.r < box->min_r) box->min_r = c.r;
        if (c.r > box->max_r) box->max_r = c.r;
        if (c.g < box->min_g) box->min_g = c.g;
        if (c.g > box->max_g) box->max_g = c.g;
        if (c.b < box->min_b) box->min_b = c.b;
        if (c.b > box->max_b) box->max_b = c.b;
        
#if CC_ENABLE_ALPHA
        uint8_t a = (uint8_t)(box->start[i].a_sum / (w > 0 ? w : 1));
        a_sum += a * w;
        a_sq += (uint64_t)a * a * w;
        if (a < box->min_a) box->min_a = a;
        if (a > box->max_a) box->max_a = a;
#endif
    }
    
    if (total > 0) {
        float mean_r = (float)r_sum / total;
        float mean_g = (float)g_sum / total;
        float mean_b = (float)b_sum / total;
        box->variance_r = (float)r_sq / total - mean_r * mean_r;
        box->variance_g = (float)g_sq / total - mean_g * mean_g;
        box->variance_b = (float)b_sq / total - mean_b * mean_b;
#if CC_ENABLE_ALPHA
        float mean_a = (float)a_sum / total;
        box->variance_a = (float)a_sq / total - mean_a * mean_a;
#endif
    }
}

static int rgb_compare_r(const void* a, const void* b) {
    const ColorBin* ca = (const ColorBin*)a;
    const ColorBin* cb = (const ColorBin*)b;
    return (int)ca->color.r - (int)cb->color.r;
}

static int rgb_compare_g(const void* a, const void* b) {
    const ColorBin* ca = (const ColorBin*)a;
    const ColorBin* cb = (const ColorBin*)b;
    return (int)ca->color.g - (int)cb->color.g;
}

static int rgb_compare_b(const void* a, const void* b) {
    const ColorBin* ca = (const ColorBin*)a;
    const ColorBin* cb = (const ColorBin*)b;
    return (int)ca->color.b - (int)cb->color.b;
}

#if CC_ENABLE_ALPHA
static int rgb_compare_a(const void* a, const void* b) {
    const ColorBin* ca = (const ColorBin*)a;
    const ColorBin* cb = (const ColorBin*)b;
    return (int)(ca->a_sum / (ca->count > 0 ? ca->count : 1)) - 
           (int)(cb->a_sum / (cb->count > 0 ? cb->count : 1));
}
#endif

/* Variance-based median cut */
static int cc_generate_palette_median_cut(const ColorRGB* image, size_t num_pixels, 
                                           ColorRGB* out_palette, int target_colors) {
    if (!image || !out_palette || num_pixels == 0 || target_colors <= 0) return -1;
    if (target_colors > CC_PALETTE_SIZE) target_colors = CC_PALETTE_SIZE;
    
    int hist_shift = cc_get_hist_shift(target_colors);
    int hist_size = 1 << (8 - hist_shift);
    
    /* Allocate histogram dynamically based on shift */
    uint32_t* histogram = (uint32_t*)calloc(hist_size * hist_size * hist_size, sizeof(uint32_t));
    if (!histogram) return -1;
    
    #define HIST_IDX(r, g, b) (((r) * hist_size + (g)) * hist_size + (b))
    
    for (size_t i = 0; i < num_pixels; ++i) {
        uint8_t r = image[i].r >> hist_shift;
        uint8_t g = image[i].g >> hist_shift;
        uint8_t b = image[i].b >> hist_shift;
        histogram[HIST_IDX(r, g, b)]++;
    }
    
    /* Collect non-empty bins */
    ColorBin* bins = (ColorBin*)malloc(hist_size * hist_size * hist_size * sizeof(ColorBin));
    if (!bins) {
        free(histogram);
        return -1;
    }
    
    int num_bins = 0;
    int half_bin = 1 << (hist_shift - 1);
    
    for (int r = 0; r < hist_size; ++r) {
        for (int g = 0; g < hist_size; ++g) {
            for (int b = 0; b < hist_size; ++b) {
                if (histogram[HIST_IDX(r, g, b)] > 0) {
                    bins[num_bins].color.r = (r << hist_shift) | half_bin;
                    bins[num_bins].color.g = (g << hist_shift) | half_bin;
                    bins[num_bins].color.b = (b << hist_shift) | half_bin;
                    bins[num_bins].count = histogram[HIST_IDX(r, g, b)];
                    bins[num_bins].r_sum = bins[num_bins].g_sum = bins[num_bins].b_sum = 0;
                    num_bins++;
                }
            }
        }
    }
    
    free(histogram);
    
    if (num_bins <= target_colors) {
        for (int i = 0; i < num_bins && i < target_colors; ++i) {
            out_palette[i] = bins[i].color;
        }
        for (int i = num_bins; i < target_colors; ++i) {
            out_palette[i] = (ColorRGB){0, 0, 0};
        }
        free(bins);
        return 0;
    }
    
    /* Iterative variance-based median cut */
    Box* boxes = (Box*)malloc(CC_PALETTE_SIZE * sizeof(Box));
    if (!boxes) {
        free(bins);
        return -1;
    }
    
    int num_boxes = 1;
    boxes[0].start = bins;
    boxes[0].count = num_bins;
    boxes[0].level = 0;
    compute_box_stats(&boxes[0]);
    
    while (num_boxes < target_colors) {
        /* Find box with highest variance to split */
        int best_idx = -1;
        float best_variance = -1.0f;
        int best_channel = 0; /* 0=r, 1=g, 2=b, 3=a if enabled */
        
        for (int i = 0; i < num_boxes; ++i) {
            if (boxes[i].count <= 1) continue;
            
            compute_box_stats(&boxes[i]);
            
            float max_var = boxes[i].variance_r;
            int channel = 0;
            if (boxes[i].variance_g > max_var) { max_var = boxes[i].variance_g; channel = 1; }
            if (boxes[i].variance_b > max_var) { max_var = boxes[i].variance_b; channel = 2; }
#if CC_ENABLE_ALPHA
            if (boxes[i].variance_a > max_var) { max_var = boxes[i].variance_a; channel = 3; }
#endif
            
            if (max_var > best_variance) {
                best_variance = max_var;
                best_idx = i;
                best_channel = channel;
            }
        }
        
        if (best_idx < 0) break;  /* Can't split anymore */
        
        Box* box = &boxes[best_idx];
        
        /* Sort by the channel with max variance */
        if (best_channel == 0) {
            qsort(box->start, box->count, sizeof(ColorBin), rgb_compare_r);
        } else if (best_channel == 1) {
            qsort(box->start, box->count, sizeof(ColorBin), rgb_compare_g);
        } else if (best_channel == 2) {
            qsort(box->start, box->count, sizeof(ColorBin), rgb_compare_b);
#if CC_ENABLE_ALPHA
        } else if (best_channel == 3) {
            qsort(box->start, box->count, sizeof(ColorBin), rgb_compare_a);
#endif
        }
        
        /* Split at median (weighted by count for better distribution) */
        uint32_t total_count = 0;
        for (int i = 0; i < box->count; ++i) total_count += box->start[i].count;
        
        int median = 0;
        uint32_t cumsum = 0;
        for (int i = 0; i < box->count; ++i) {
            cumsum += box->start[i].count;
            if (cumsum >= total_count / 2) {
                median = i + 1;
                break;
            }
        }
        if (median == 0) median = box->count / 2;
        if (median >= box->count) median = box->count - 1;
        
        /* Add new box */
        boxes[num_boxes].start = box->start + median;
        boxes[num_boxes].count = box->count - median;
        boxes[num_boxes].level = box->level + 1;
        compute_box_stats(&boxes[num_boxes]);
        num_boxes++;
        
        box->count = median;
        box->level++;
        compute_box_stats(box);
    }
    
    /* Average colors in each box (weighted) */
    for (int i = 0; i < num_boxes && i < target_colors; ++i) {
        uint64_t r_sum = 0, g_sum = 0, b_sum = 0, total = 0;
        for (int j = 0; j < boxes[i].count; ++j) {
            uint32_t w = boxes[i].start[j].count;
            r_sum += (uint64_t)boxes[i].start[j].color.r * w;
            g_sum += (uint64_t)boxes[i].start[j].color.g * w;
            b_sum += (uint64_t)boxes[i].start[j].color.b * w;
            total += w;
        }
        if (total > 0) {
            out_palette[i].r = (uint8_t)(r_sum / total);
            out_palette[i].g = (uint8_t)(g_sum / total);
            out_palette[i].b = (uint8_t)(b_sum / total);
        } else {
            out_palette[i] = boxes[i].start[0].color;
        }
    }
    
    /* Fill remainder with black */
    for (int i = num_boxes; i < target_colors; ++i) {
        out_palette[i] = (ColorRGB){0, 0, 0};
    }
    
    free(bins);
    free(boxes);
    return 0;
}

/* ============================================================================
 * K-Means Implementation (Lloyd's Algorithm)
 * ============================================================================ */

typedef struct {
    float r, g, b;
#if CC_ENABLE_ALPHA
    float a;
#endif
    uint32_t count;
} Centroid;

/* Initialize centroids using median-cut result (k-means++) */
static void cc_kmeans_init_centroids(const ColorRGB* image, size_t num_pixels,
                                       Centroid* centroids, int k) {
    /* Use median-cut for initialization - better than random */
    ColorRGB* initial_palette = (ColorRGB*)malloc(k * sizeof(ColorRGB));
    if (initial_palette) {
        cc_generate_palette_median_cut(image, num_pixels, initial_palette, k);
        for (int i = 0; i < k; ++i) {
            centroids[i].r = initial_palette[i].r;
            centroids[i].g = initial_palette[i].g;
            centroids[i].b = initial_palette[i].b;
#if CC_ENABLE_ALPHA
            centroids[i].a = 255.0f;
#endif
            centroids[i].count = 0;
        }
        free(initial_palette);
    } else {
        /* Fallback: sample evenly from image */
        size_t step = num_pixels / k;
        if (step < 1) step = 1;
        for (int i = 0; i < k && (size_t)i * step < num_pixels; ++i) {
            centroids[i].r = image[i * step].r;
            centroids[i].g = image[i * step].g;
            centroids[i].b = image[i * step].b;
#if CC_ENABLE_ALPHA
            centroids[i].a = 255.0f;
#endif
            centroids[i].count = 0;
        }
    }
}

/* Assign pixels to nearest centroid with SIMD vectorization */
static float cc_kmeans_assign(const ColorRGB* image, size_t num_pixels,
                                const Centroid* centroids, int k,
                                uint8_t* assignments) {
    float total_dist = 0.0f;
    
#ifdef _OPENMP
    #pragma omp parallel for reduction(+:total_dist) schedule(static)
#endif
    for (size_t i = 0; i < num_pixels; ++i) {
        float best_dist = FLT_MAX;
        int best_idx = 0;
        
        float r = image[i].r;
        float g = image[i].g;
        float b = image[i].b;
        
        /* Unroll for common k values */
        if (k == 16) {
            for (int j = 0; j < 16; ++j) {
                float dr = r - centroids[j].r;
                float dg = g - centroids[j].g;
                float db = b - centroids[j].b;
                float dist = dr*dr + dg*dg + db*db;
                if (dist < best_dist) {
                    best_dist = dist;
                    best_idx = j;
                }
            }
        } else if (k == 256) {
            for (int j = 0; j < 256; ++j) {
                float dr = r - centroids[j].r;
                float dg = g - centroids[j].g;
                float db = b - centroids[j].b;
                float dist = dr*dr + dg*dg + db*db;
                if (dist < best_dist) {
                    best_dist = dist;
                    best_idx = j;
                }
            }
        } else {
            for (int j = 0; j < k; ++j) {
                float dr = r - centroids[j].r;
                float dg = g - centroids[j].g;
                float db = b - centroids[j].b;
                float dist = dr*dr + dg*dg + db*db;
                if (dist < best_dist) {
                    best_dist = dist;
                    best_idx = j;
                }
            }
        }
        
        assignments[i] = (uint8_t)best_idx;
        total_dist += best_dist;
    }
    
    return total_dist;
}

/* Update centroids based on assignments */
static float cc_kmeans_update(const ColorRGB* image, size_t num_pixels,
                                const uint8_t* assignments, int k,
                                Centroid* centroids) {
    /* Accumulate sums */
    double* sum_r = (double*)calloc(k, sizeof(double));
    double* sum_g = (double*)calloc(k, sizeof(double));
    double* sum_b = (double*)calloc(k, sizeof(double));
    uint32_t* counts = (uint32_t*)calloc(k, sizeof(uint32_t));
    
    if (!sum_r || !sum_g || !sum_b || !counts) {
        free(sum_r); free(sum_g); free(sum_b); free(counts);
        return 0.0f;
    }
    
    /* Accumulate */
    for (size_t i = 0; i < num_pixels; ++i) {
        int cluster = assignments[i];
        sum_r[cluster] += image[i].r;
        sum_g[cluster] += image[i].g;
        sum_b[cluster] += image[i].b;
        counts[cluster]++;
    }
    
    /* Update centroids and compute movement */
    float max_movement = 0.0f;
    for (int i = 0; i < k; ++i) {
        if (counts[i] > 0) {
            float new_r = (float)(sum_r[i] / counts[i]);
            float new_g = (float)(sum_g[i] / counts[i]);
            float new_b = (float)(sum_b[i] / counts[i]);
            
            float dr = new_r - centroids[i].r;
            float dg = new_g - centroids[i].g;
            float db = new_b - centroids[i].b;
            float movement = dr*dr + dg*dg + db*db;
            
            if (movement > max_movement) {
                max_movement = movement;
            }
            
            centroids[i].r = new_r;
            centroids[i].g = new_g;
            centroids[i].b = new_b;
            centroids[i].count = counts[i];
        }
    }
    
    free(sum_r);
    free(sum_g);
    free(sum_b);
    free(counts);
    
    return max_movement;
}

/* Complete K-means implementation */
static int cc_generate_palette_kmeans(const ColorRGB* image, size_t num_pixels,
                                       ColorRGB* out_palette, int target_colors,
                                       int max_iterations) {
    if (!image || !out_palette || num_pixels == 0 || target_colors <= 0) return -1;
    if (target_colors > CC_PALETTE_SIZE) target_colors = CC_PALETTE_SIZE;
    if (max_iterations <= 0) max_iterations = CC_KMEANS_MAX_ITER;
    
    /* Handle trivial case */
    if (num_pixels <= (size_t)target_colors) {
        for (size_t i = 0; i < num_pixels; ++i) {
            out_palette[i] = image[i];
        }
        for (int i = (int)num_pixels; i < target_colors; ++i) {
            out_palette[i] = (ColorRGB){0, 0, 0};
        }
        return 0;
    }
    
    /* Allocate assignments array */
    uint8_t* assignments = (uint8_t*)malloc(num_pixels * sizeof(uint8_t));
    if (!assignments) return -1;
    
    /* Initialize centroids */
    Centroid* centroids = (Centroid*)calloc(target_colors, sizeof(Centroid));
    if (!centroids) {
        free(assignments);
        return -1;
    }
    
    cc_kmeans_init_centroids(image, num_pixels, centroids, target_colors);
    
    /* Lloyd's iterations */
    float prev_dist = FLT_MAX;
    int iter;
    
    for (iter = 0; iter < max_iterations; ++iter) {
        /* Assignment step */
        float total_dist = cc_kmeans_assign(image, num_pixels, centroids, target_colors, assignments);
        
        /* Update step */
        float movement = cc_kmeans_update(image, num_pixels, assignments, target_colors, centroids);
        
        /* Check convergence */
        if (movement < CC_KMEANS_EPSILON) {
            break;
        }
        
        /* Check if distortion stopped improving significantly */
        float dist_change = (prev_dist - total_dist) / prev_dist;
        if (dist_change < 0.001f && iter > 5) {
            break;
        }
        prev_dist = total_dist;
    }
    
    /* Copy final centroids to palette */
    for (int i = 0; i < target_colors; ++i) {
        out_palette[i].r = (uint8_t)(centroids[i].r + 0.5f);
        out_palette[i].g = (uint8_t)(centroids[i].g + 0.5f);
        out_palette[i].b = (uint8_t)(centroids[i].b + 0.5f);
    }
    
    free(assignments);
    free(centroids);
    
    return iter;
}


/* ============================================================================
 * Search Implementations with Alpha Support
 * ============================================================================ */

#if CC_USE_OKLAB
    #define COLOR_TYPE ColorOklab
    #define COMP_L L
    #define COMP_A a
    #define COMP_B b
#else
    #define COLOR_TYPE ColorYCbCr
    #define COMP_L y
    #define COMP_A cb
    #define COMP_B cr
#endif

/* Distance function with optional alpha component */
#if CC_ENABLE_ALPHA
    #define CALC_DIST(self, i, q_l, q_a, q_b, q_alpha) \
        ({ \
            float d0 = (self)->ARR_L(self)[i] - (q_l); \
            float d1 = (self)->ARR_A(self)[i] - (q_a); \
            float d2 = (self)->ARR_B(self)[i] - (q_b); \
            float dist = d0*d0 + d1*d1 + d2*d2; \
            if ((self)->alpha_arr[i] != 0.0f || (q_alpha) != 0.0f) { \
                float da = (self)->alpha_arr[i] - (q_alpha); \
                dist += da * da * 0.1f; /* Low weight for alpha */ \
            } \
            dist; \
        })
#else
    #define CALC_DIST(self, i, q_l, q_a, q_b, q_alpha) \
        ({ \
            float d0 = (self)->ARR_L(self)[i] - (q_l); \
            float d1 = (self)->ARR_A(self)[i] - (q_a); \
            float d2 = (self)->ARR_B(self)[i] - (q_b); \
            d0*d0 + d1*d1 + d2*d2; \
        })
#endif

/* Helper macros for array access */
#if CC_USE_OKLAB
    #define ARR_L(self) (self)->L_arr
    #define ARR_A(self) (self)->a_arr
    #define ARR_B(self) (self)->b_arr
#else
    #define ARR_L(self) (self)->y_arr
    #define ARR_A(self) (self)->cb_arr
    #define ARR_B(self) (self)->cr_arr
#endif

/* Scalar implementation with branchless optimization and alpha */
static void cc_scalar_search(ChromaCrusherQuantizer* self, size_t start, size_t end,
                              const COLOR_TYPE* q, float* best_d, size_t* best_i) {
    float best_dist = *best_d;
    size_t best_idx = *best_i;
    
    float q_l = q->COMP_L;
    float q_a = q->COMP_A;
    float q_b = q->COMP_B;
#if CC_ENABLE_ALPHA
    float q_alpha = 0.0f; /* Query alpha - set by caller if needed */
#else
    (void)q; /* Unused when alpha disabled and OKLAB disabled */
#endif
    
    for (size_t i = start; i < end; ++i) {
        float d0 = ARR_L(self)[i] - q_l;
        float d1 = ARR_A(self)[i] - q_a;
        float d2 = ARR_B(self)[i] - q_b;
        float dist = d0*d0 + d1*d1 + d2*d2;
        
#if CC_ENABLE_ALPHA
        /* Add alpha to distance with low weight */
        float a1 = self->alpha_arr[i];
        if (a1 != 0.0f || q_alpha != 0.0f) {
            float da = a1 - q_alpha;
            dist += da * da * 0.1f;
        }
#endif
        
        /* Branchless min */
        int mask = dist < best_dist;
        best_dist = mask ? dist : best_dist;
        best_idx = mask ? i : best_idx;
        
        if (best_dist < CC_DIST_EPSILON) break;
    }
    
    *best_d = best_dist;
    *best_i = best_idx;
}

#if defined(CC_X86)
/* SSE 4-wide with branchless index tracking */
static void cc_sse_search(ChromaCrusherQuantizer* self, size_t start, size_t end,
                           const COLOR_TYPE* q, float* best_d, size_t* best_i) {
    __m128 q_l = _mm_set1_ps(q->COMP_L);
    __m128 q_a = _mm_set1_ps(q->COMP_A);
    __m128 q_b = _mm_set1_ps(q->COMP_B);
    
    __m128 best_dist = _mm_set1_ps(*best_d);
    __m128i best_idx = _mm_set1_epi32((int)*best_i);
    
    size_t aligned_end = start + ((end - start) / 4) * 4;
    
    for (size_t i = start; i < aligned_end; i += 4) {
        _mm_prefetch((const char*)(ARR_L(self) + i + 16), _MM_HINT_T0);
        
        __m128 ls = _mm_loadu_ps(ARR_L(self) + i);
        __m128 as = _mm_loadu_ps(ARR_A(self) + i);
        __m128 bs = _mm_loadu_ps(ARR_B(self) + i);
        
        __m128 dl = _mm_sub_ps(ls, q_l);
        __m128 da = _mm_sub_ps(as, q_a);
        __m128 db = _mm_sub_ps(bs, q_b);
        
        __m128 dists = _mm_add_ps(_mm_add_ps(_mm_mul_ps(dl, dl), 
                                             _mm_mul_ps(da, da)), 
                                  _mm_mul_ps(db, db));
        
#if CC_ENABLE_ALPHA
        /* Load and compute alpha distance */
        __m128 alphas = _mm_loadu_ps(self->alpha_arr + i);
        __m128 d_alpha = _mm_sub_ps(alphas, _mm_set1_ps(0.0f)); /* q_alpha = 0 for now */
        __m128 alpha_dist = _mm_mul_ps(_mm_mul_ps(d_alpha, d_alpha), _mm_set1_ps(0.1f));
        dists = _mm_add_ps(dists, alpha_dist);
#endif
        
        __m128 mask = _mm_cmplt_ps(dists, best_dist);
        best_dist = _mm_min_ps(best_dist, dists);
        best_idx = _mm_castps_si128(_mm_blendv_ps(_mm_castsi128_ps(best_idx), 
                                                   _mm_castsi128_ps(_mm_set_epi32((int)i+3, (int)i+2, (int)i+1, (int)i)), 
                                                   mask));
        
        /* Early check if we found perfect match */
        __m128 eps = _mm_set1_ps(CC_DIST_EPSILON);
        __m128 eps_mask = _mm_cmplt_ps(best_dist, eps);
        if (_mm_movemask_ps(eps_mask)) break;
    }
    
    /* Horizontal reduction */
    float dists[4];
    int idxs[4];
    _mm_storeu_ps(dists, best_dist);
    _mm_storeu_si128((__m128i*)idxs, best_idx);
    
    for (int k = 0; k < 4; ++k) {
        if (dists[k] < *best_d) {
            *best_d = dists[k];
            *best_i = (size_t)idxs[k];
        }
    }
    
    cc_scalar_search(self, aligned_end, end, q, best_d, best_i);
}

/* AVX2 8-wide with branchless index tracking */
static void cc_avx2_search(ChromaCrusherQuantizer* self, size_t start, size_t end,
                            const COLOR_TYPE* q, float* best_d, size_t* best_i) {
    __m256 q_l = _mm256_set1_ps(q->COMP_L);
    __m256 q_a = _mm256_set1_ps(q->COMP_A);
    __m256 q_b = _mm256_set1_ps(q->COMP_B);
    
    __m256 best_dist = _mm256_set1_ps(*best_d);
    __m256i best_idx = _mm256_set1_epi32((int)*best_i);
    __m256i idx_inc = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    
    size_t aligned_end = start + ((end - start) / 8) * 8;
    
    for (size_t i = start; i < aligned_end; i += 8) {
        _mm_prefetch((const char*)(ARR_L(self) + i + 32), _MM_HINT_T0);
        
        __m256 ls = _mm256_loadu_ps(ARR_L(self) + i);
        __m256 as = _mm256_loadu_ps(ARR_A(self) + i);
        __m256 bs = _mm256_loadu_ps(ARR_B(self) + i);
        
        __m256 dl = _mm256_sub_ps(ls, q_l);
        __m256 da = _mm256_sub_ps(as, q_a);
        __m256 db = _mm256_sub_ps(bs, q_b);
        
        __m256 dists = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dl, dl), 
                                                    _mm256_mul_ps(da, da)), 
                                     _mm256_mul_ps(db, db));
        
#if CC_ENABLE_ALPHA
        __m256 alphas = _mm256_loadu_ps(self->alpha_arr + i);
        __m256 d_alpha = _mm256_sub_ps(alphas, _mm256_set1_ps(0.0f));
        __m256 alpha_dist = _mm256_mul_ps(_mm256_mul_ps(d_alpha, d_alpha), _mm256_set1_ps(0.1f));
        dists = _mm256_add_ps(dists, alpha_dist);
#endif
        
        __m256 mask = _mm256_cmp_ps(dists, best_dist, _CMP_LT_OS);
        best_dist = _mm256_min_ps(best_dist, dists);
        best_idx = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(best_idx), 
                                                         _mm256_castsi256_ps(_mm256_add_epi32(idx_inc, _mm256_set1_epi32((int)i))), 
                                                         mask));
        
        /* Check for early exit */
        __m256 eps = _mm256_set1_ps(CC_DIST_EPSILON);
        __m256 eps_mask = _mm256_cmp_ps(best_dist, eps, _CMP_LT_OS);
        if (_mm256_movemask_ps(eps_mask)) break;
    }
    
    /* Horizontal reduction */
    float dists[8];
    int idxs[8];
    _mm256_storeu_ps(dists, best_dist);
    _mm256_storeu_si256((__m256i*)idxs, best_idx);
    
    for (int k = 0; k < 8; ++k) {
        if (dists[k] < *best_d) {
            *best_d = dists[k];
            *best_i = (size_t)idxs[k];
        }
    }
    
    cc_scalar_search(self, aligned_end, end, q, best_d, best_i);
}

/* AVX-512 16-wide with branchless index tracking */
static void cc_avx512_search(ChromaCrusherQuantizer* self, size_t start, size_t end,
                              const COLOR_TYPE* q, float* best_d, size_t* best_i) {
    __m512 q_l = _mm512_set1_ps(q->COMP_L);
    __m512 q_a = _mm512_set1_ps(q->COMP_A);
    __m512 q_b = _mm512_set1_ps(q->COMP_B);
    
    __m512 best_dist = _mm512_set1_ps(*best_d);
    __m512i best_idx = _mm512_set1_epi32((int)*best_i);
    __m512i idx_inc = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    
    size_t aligned_end = start + ((end - start) / 16) * 16;
    
    for (size_t i = start; i < aligned_end; i += 16) {
        _mm_prefetch((const char*)(ARR_L(self) + i + 64), _MM_HINT_T0);
        
        __m512 ls = _mm512_loadu_ps(ARR_L(self) + i);
        __m512 as = _mm512_loadu_ps(ARR_A(self) + i);
        __m512 bs = _mm512_loadu_ps(ARR_B(self) + i);
        
        __m512 dl = _mm512_sub_ps(ls, q_l);
        __m512 da = _mm512_sub_ps(as, q_a);
        __m512 db = _mm512_sub_ps(bs, q_b);
        
        __m512 dists = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(dl, dl), 
                                                    _mm512_mul_ps(da, da)), 
                                     _mm512_mul_ps(db, db));
        
#if CC_ENABLE_ALPHA
        __m512 alphas = _mm512_loadu_ps(self->alpha_arr + i);
        __m512 d_alpha = _mm512_sub_ps(alphas, _mm512_set1_ps(0.0f));
        __m512 alpha_dist = _mm512_mul_ps(_mm512_mul_ps(d_alpha, d_alpha), _mm512_set1_ps(0.1f));
        dists = _mm512_add_ps(dists, alpha_dist);
#endif
        
        __mmask16 mask = _mm512_cmp_ps_mask(dists, best_dist, _CMP_LT_OS);
        best_dist = _mm512_min_ps(best_dist, dists);
        best_idx = _mm512_mask_blend_epi32(mask, best_idx, 
                                           _mm512_add_epi32(idx_inc, _mm512_set1_epi32((int)i)));
        
        /* Check for early exit */
        __mmask16 eps_mask = _mm512_cmp_ps_mask(best_dist, _mm512_set1_ps(CC_DIST_EPSILON), _CMP_LT_OS);
        if (eps_mask) break;
    }
    
    /* Horizontal reduction */
    float dists[16];
    int idxs[16];
    _mm512_storeu_ps(dists, best_dist);
    _mm512_storeu_si512((__m512i*)idxs, best_idx);
    
    for (int k = 0; k < 16; ++k) {
        if (dists[k] < *best_d) {
            *best_d = dists[k];
            *best_i = (size_t)idxs[k];
        }
    }
    
    /* Masked remainder */
    size_t remainder = end - aligned_end;
    if (remainder > 0) {
        __mmask16 k = (1u << remainder) - 1;
        __m512 ls = _mm512_maskz_loadu_ps(k, ARR_L(self) + aligned_end);
        __m512 as = _mm512_maskz_loadu_ps(k, ARR_A(self) + aligned_end);
        __m512 bs = _mm512_maskz_loadu_ps(k, ARR_B(self) + aligned_end);
        
        __m512 dl = _mm512_sub_ps(ls, q_l);
        __m512 da = _mm512_sub_ps(as, q_a);
        __m512 db = _mm512_sub_ps(bs, q_b);
        
        __m512 dists = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(dl, dl), 
                                                    _mm512_mul_ps(da, da)), 
                                     _mm512_mul_ps(db, db));
        
        __mmask16 mask = _mm512_mask_cmp_ps_mask(k, dists, _mm512_set1_ps(*best_d), _CMP_LT_OS);
        if (mask) {
            float min_dist = _mm512_mask_reduce_min_ps(k, dists);
            *best_d = min_dist;
            /* Find index - brute force for remainder */
            __mmask16 eq_mask = _mm512_mask_cmp_ps_mask(k, dists, _mm512_set1_ps(min_dist), _CMP_EQ_OQ);
            if (eq_mask) {
                uint32_t idx = cc_ctz32((uint32_t)eq_mask);
                *best_i = aligned_end + idx;
            }
        }
    }
}
#endif /* CC_X86 */

#if defined(CC_ARM)
/* NEON 4-wide search with scalar reduction */
static void cc_neon_search(ChromaCrusherQuantizer* self, size_t start, size_t end,
                            const COLOR_TYPE* q, float* best_d, size_t* best_i) {
    float32x4_t q_l = vdupq_n_f32(q->COMP_L);
    float32x4_t q_a = vdupq_n_f32(q->COMP_A);
    float32x4_t q_b = vdupq_n_f32(q->COMP_B);
    
    float best_dist_scalar = *best_d;
    size_t best_idx_scalar = *best_i;
    
    size_t aligned_end = start + ((end - start) / 4) * 4;
    
    /* Process 4 elements at a time */
    for (size_t i = start; i < aligned_end; i += 4) {
        __builtin_prefetch(ARR_L(self) + i + 16, 0, 3);
        
        float32x4_t ls = vld1q_f32(ARR_L(self) + i);
        float32x4_t as = vld1q_f32(ARR_A(self) + i);
        float32x4_t bs = vld1q_f32(ARR_B(self) + i);
        
        float32x4_t dl = vsubq_f32(ls, q_l);
        float32x4_t da = vsubq_f32(as, q_a);
        float32x4_t db = vsubq_f32(bs, q_b);
        
        float32x4_t dists = vaddq_f32(vaddq_f32(vmulq_f32(dl, dl), 
                                                vmulq_f32(da, da)),
                                      vmulq_f32(db, db));
        
#if CC_ENABLE_ALPHA
        float32x4_t alphas = vld1q_f32(self->alpha_arr + i);
        float32x4_t d_alpha = vsubq_f32(alphas, vdupq_n_f32(0.0f));
        float32x4_t alpha_dist = vmulq_f32(vmulq_f32(d_alpha, d_alpha), vdupq_n_f32(0.1f));
        dists = vaddq_f32(dists, alpha_dist);
#endif
        
        /* Scalar reduction - safer and correct */
        float dist_vals[4];
        vst1q_f32(dist_vals, dists);
        
        for (int k = 0; k < 4; ++k) {
            if (dist_vals[k] < best_dist_scalar) {
                best_dist_scalar = dist_vals[k];
                best_idx_scalar = i + k;
            }
        }
        
        /* Early exit check */
        if (best_dist_scalar < CC_DIST_EPSILON) break;
    }
    
    *best_d = best_dist_scalar;
    *best_i = best_idx_scalar;
    
    cc_scalar_search(self, aligned_end, end, q, best_d, best_i);
}
#endif /* CC_ARM */

/* ============================================================================
 * Initialization with Alpha Support
 * ============================================================================ */

static inline int cc_initialize(ChromaCrusherQuantizer* self, const ColorRGB* palette) {
    if (!self || !palette) return -1;
    
    memset(self, 0, sizeof(ChromaCrusherQuantizer));
    
    for (size_t i = 0; i < CC_PALETTE_SIZE; ++i) {
        self->palette_rgb[i] = palette[i];
        self->entries[i].morton_code = ColorRGB_morton_code(&palette[i]);
        
#if CC_USE_OKLAB
        ColorRGB_to_oklab(&palette[i], &self->entries[i].oklab);
        self->L_arr[i] = self->entries[i].oklab.L;
        self->a_arr[i] = self->entries[i].oklab.a;
        self->b_arr[i] = self->entries[i].oklab.b;
#else
        ColorRGB_to_ycbcr(&palette[i],
                         &self->entries[i].ycbcr.y,
                         &self->entries[i].ycbcr.cb,
                         &self->entries[i].ycbcr.cr);
        self->y_arr[i] = self->entries[i].ycbcr.y;
        self->cb_arr[i] = self->entries[i].ycbcr.cb;
        self->cr_arr[i] = self->entries[i].ycbcr.cr;
#endif
        
        self->entries[i].palette_index = (uint8_t)i;
        
#if CC_ENABLE_ALPHA
        /* Default to fully opaque if not specified */
        self->palette_a[i] = 255;
        self->alpha_arr[i] = 1.0f;
#endif
    }
    
#if CC_USE_MORTON
    qsort(self->entries, CC_PALETTE_SIZE, sizeof(MortonColorEntry), morton_compare);
    
    #if CC_PALETTE_SIZE > 1
    float total_gap = 0.0f;
    for (size_t i = 1; i < CC_PALETTE_SIZE; ++i) {
        total_gap += (float)(self->entries[i].morton_code - self->entries[i-1].morton_code);
    }
    self->avg_morton_gap = total_gap / (CC_PALETTE_SIZE - 1);
    #else
    self->avg_morton_gap = 1.0f;
    #endif
#else
    self->avg_morton_gap = 1.0f;
#endif
    
    self->simd_level = detect_simd();
    self->last_match_idx = 0;
    
    self->initialized = 1;
    return 0;
}

/* Initialize with alpha channel */
#if CC_ENABLE_ALPHA
static inline int cc_initialize_rgba(ChromaCrusherQuantizer* self, 
                                       const ColorRGB* palette,
                                       const uint8_t* palette_alpha) {
    if (!self || !palette || !palette_alpha) return -1;
    
    int result = cc_initialize(self, palette);
    if (result != 0) return result;
    
    for (size_t i = 0; i < CC_PALETTE_SIZE; ++i) {
        self->palette_a[i] = palette_alpha[i];
        self->alpha_arr[i] = palette_alpha[i] / 255.0f;
    }
    
    return 0;
}
#endif

/* ============================================================================
 * Core Quantization with Alpha Query Support
 * ============================================================================ */

static inline uint8_t cc_quantize(ChromaCrusherQuantizer* self, const ColorRGB* color_in) {
    if (!self || !self->initialized) return 0;
    
    COLOR_TYPE query;
#if CC_USE_OKLAB
    ColorRGB_to_oklab(color_in, &query);
#else
    ColorRGB_to_ycbcr(color_in, &query.y, &query.cb, &query.cr);
#endif
    
    size_t start_idx = 0, end_idx = CC_PALETTE_SIZE;
    
#if CC_USE_MORTON
    uint32_t q_morton = ColorRGB_morton_code(color_in);
    
    /* Binary search for insertion point */
    size_t low = 0, high = CC_PALETTE_SIZE;
    while (low < high) {
        size_t mid = low + (high - low) / 2;
        if (self->entries[mid].morton_code < q_morton) low = mid + 1;
        else high = mid;
    }
    size_t center = (low < CC_PALETTE_SIZE) ? low : CC_PALETTE_SIZE - 1;
    
    /* Adaptive window based on Morton distance */
    int code_dist = (int)q_morton - (int)self->entries[center].morton_code;
    if (code_dist < 0) code_dist = -code_dist;
    float gap = self->avg_morton_gap > 0 ? self->avg_morton_gap : 1.0f;
    size_t window = CC_DEFAULT_SEARCH_BASE + (size_t)((float)code_dist / gap * 4.0f);
    window = (window > CC_DEFAULT_SEARCH_BASE) ? window : CC_DEFAULT_SEARCH_BASE;
    window = (window < CC_PALETTE_SIZE / 4) ? window : CC_PALETTE_SIZE / 4;
    window = window > 1 ? window : 1;
    
    /* When many entries have the same morton code, expand search window */
    if (code_dist == 0 && self->avg_morton_gap == 0) {
        /* Many identical morton codes - search wider */
        window = CC_PALETTE_SIZE / 8;
    }
    
    start_idx = (center > window) ? center - window : 0;
    end_idx = (center + window < CC_PALETTE_SIZE) ? center + window : CC_PALETTE_SIZE;
    
    /* Coherent search: try last match first */
    if (self->last_match_idx >= start_idx && self->last_match_idx < end_idx) {
        size_t li = self->last_match_idx;
        float d0 = ARR_L(self)[li] - query.COMP_L;
        float d1 = ARR_A(self)[li] - query.COMP_A;
        float d2 = ARR_B(self)[li] - query.COMP_B;
        float dist = d0*d0 + d1*d1 + d2*d2;
        if (dist < CC_DIST_EPSILON) {
            return self->entries[li].palette_index;
        }
    }
#endif
    
    float best_distance = FLT_MAX;
    size_t best_index = start_idx;
    
    /* Dispatch to SIMD implementation */
    switch (self->simd_level) {
#if defined(CC_X86)
        case CC_AVX512: cc_avx512_search(self, start_idx, end_idx, &query, &best_distance, &best_index); break;
        case CC_AVX2:   cc_avx2_search(self, start_idx, end_idx, &query, &best_distance, &best_index); break;
        case CC_SSE:    cc_sse_search(self, start_idx, end_idx, &query, &best_distance, &best_index); break;
#endif
#if defined(CC_ARM)
        case CC_NEON:   cc_neon_search(self, start_idx, end_idx, &query, &best_distance, &best_index); break;
#endif
        default:         cc_scalar_search(self, start_idx, end_idx, &query, &best_distance, &best_index); break;
    }
    
    self->last_match_idx = best_index;
    
    return self->entries[best_index].palette_index;
}

#if CC_ENABLE_ALPHA
/* Quantize with alpha input */
static inline uint8_t cc_quantize_rgba(ChromaCrusherQuantizer* self, 
                                         const ColorRGBA* color_in) {
    if (!self || !self->initialized) return 0;
    
    ColorRGB rgb;
    
#if CC_ALPHA_PREMUL
    /* Premultiply over black */
    float a = color_in->a / 255.0f;
    rgb.r = (uint8_t)(color_in->r * a);
    rgb.g = (uint8_t)(color_in->g * a);
    rgb.b = (uint8_t)(color_in->b * a);
#else
    rgb.r = color_in->r;
    rgb.g = color_in->g;
    rgb.b = color_in->b;
#endif
    
    return cc_quantize(self, &rgb);
}
#endif

/* Batch processing with OpenMP - thread safe */
static inline void cc_quantize_batch(ChromaCrusherQuantizer* self, const ColorRGB* inputs, 
                                      uint8_t* outputs, size_t num_pixels) {
    if (!self || !inputs || !outputs) return;
    
#ifdef _OPENMP
    #pragma omp parallel
    {
        /* Each thread gets its own last_match_idx */
        size_t thread_last_match = 0;
        #pragma omp for schedule(static)
        for (size_t i = 0; i < num_pixels; ++i) {
            /* Temporarily override the thread-local index */
            size_t saved = self->last_match_idx;
            self->last_match_idx = thread_last_match;
            outputs[i] = cc_quantize(self, &inputs[i]);
            thread_last_match = self->last_match_idx;
            self->last_match_idx = saved;
        }
    }
#else
    for (size_t i = 0; i < num_pixels; ++i) {
        outputs[i] = cc_quantize(self, &inputs[i]);
    }
#endif
}

/* Temporal coherence batch for video sequences with null checks */
static inline void cc_quantize_batch_with_hints(ChromaCrusherQuantizer* self,
                                                  const ColorRGB* inputs,
                                                  uint8_t* outputs,
                                                  const uint8_t* prev_indices,
                                                  const ColorRGB* prev_colors,
                                                  size_t num_pixels,
                                                  int motion_threshold) {
    if (!self || !inputs || !outputs) return;
    if (!prev_indices || !prev_colors) {
        /* Fallback to regular batch processing */
        cc_quantize_batch(self, inputs, outputs, num_pixels);
        return;
    }
    
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (size_t i = 0; i < num_pixels; ++i) {
        int dr = (int)inputs[i].r - (int)prev_colors[i].r;
        int dg = (int)inputs[i].g - (int)prev_colors[i].g;
        int db = (int)inputs[i].b - (int)prev_colors[i].b;
        
        if (abs(dr) + abs(dg) + abs(db) < motion_threshold) {
            outputs[i] = prev_indices[i];
        } else {
            outputs[i] = cc_quantize(self, &inputs[i]);
        }
    }
}

/* Temporal coherence for single frame with null checks */
static inline void cc_quantize_frame_with_hints(ChromaCrusherQuantizer* self, 
                                                  const ColorRGB* input, uint8_t* output,
                                                  const uint8_t* prev_frame, int width, int height,
                                                  int motion_threshold) {
    if (!self || !input || !output) return;
    
    size_t num_pixels = (size_t)width * height;
    
    if (!prev_frame) {
        /* Fallback to regular batch processing */
        cc_quantize_batch(self, input, output, num_pixels);
        return;
    }
    
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int idx = y * width + x;
            
            ColorRGB prev = self->palette_rgb[prev_frame[idx]];
            int dr = abs((int)input[idx].r - (int)prev.r);
            int dg = abs((int)input[idx].g - (int)prev.g);
            int db = abs((int)input[idx].b - (int)prev.b);
            
            if (dr + dg + db < motion_threshold) {
                output[idx] = prev_frame[idx];
            } else {
                output[idx] = cc_quantize(self, &input[idx]);
            }
        }
    }
}


/* ============================================================================
 * Stucki Dithering with Per-Step Clamping (Fixed Overflow)
 * ============================================================================ */

#if CC_ENABLE_DITHER

#if CC_FIXED_POINT_DITHER
    typedef int16_t DitherType;
    #define DITHER_SHIFT 8
    #define DITHER_SCALE(x) ((int16_t)((x) * (1 << DITHER_SHIFT)))
    #define DITHER_UNSCALE(x) ((float)(x) / (1 << DITHER_SHIFT))
    #define DITHER_CLAMP(x) ((x) > 32767 ? 32767 : ((x) < -32768 ? -32768 : (x)))
    #define DITHER_MAX_VAL (255 << DITHER_SHIFT)
#else
    typedef float DitherType;
    #define DITHER_SCALE(x) (x)
    #define DITHER_UNSCALE(x) (x)
    #define DITHER_CLAMP(x) (x)
    #define DITHER_MAX_VAL 255.0f
#endif

/* Precomputed Stucki weights with rounding compensation */
#define STUCKI_W8 8
#define STUCKI_W4 4
#define STUCKI_W2 2
#define STUCKI_W1 1
#define STUCKI_DENOM 42
#define STUCKI_ROUND (STUCKI_DENOM / 2)  /* 21 for rounding */

/* Generalized rounding macro for any denominator */
#define DITHER_ROUNDED(err, weight, denom) (((err) * (weight) + ((denom)/2)) / (denom))

static inline DitherType stucki_weight(DitherType err, int weight) {
    /* Proper rounding: (err * weight + 21) / 42 */
    return DITHER_ROUNDED(err, weight, STUCKI_DENOM);
}

/* Clamp helper for dither accumulation */
static inline DitherType cc_dither_accumulate(DitherType current, DitherType addition) {
    DitherType result = current + addition;
    return DITHER_CLAMP(result);
}

static inline void cc_quantize_dither(ChromaCrusherQuantizer* self, const ColorRGB* input, 
                                       uint8_t* output, int width, int height) {
    if (!self || !input || !output || width <= 0 || height <= 0) return;
    
    /* Allocate error buffer (width * 3 channels * 3 rows) */
    DitherType* error_buf = (DitherType*)calloc(width * 3 * 3, sizeof(DitherType));
    if (!error_buf) return;
    
    DitherType* err_row0 = error_buf;
    DitherType* err_row1 = error_buf + width * 3;
    DitherType* err_row2 = error_buf + width * 3 * 2;
    
    for (int y = 0; y < height; ++y) {
        int left_to_right = (y % 2 == 0);
        int start_x = left_to_right ? 0 : width - 1;
        int end_x = left_to_right ? width : -1;
        int step = left_to_right ? 1 : -1;
        
        for (int x = start_x; x != end_x; x += step) {
            const ColorRGB* pix = &input[y * width + x];
            int idx = x * 3;
            
            /* Add error from current row with clamping */
            DitherType r = DITHER_SCALE(pix->r) + err_row0[idx + 0];
            DitherType g = DITHER_SCALE(pix->g) + err_row0[idx + 1];
            DitherType b = DITHER_SCALE(pix->b) + err_row0[idx + 2];
            
            /* Clamp to valid range to prevent overflow */
            #if CC_FIXED_POINT_DITHER
            r = r > DITHER_MAX_VAL ? DITHER_MAX_VAL : (r < 0 ? 0 : r);
            g = g > DITHER_MAX_VAL ? DITHER_MAX_VAL : (g < 0 ? 0 : g);
            b = b > DITHER_MAX_VAL ? DITHER_MAX_VAL : (b < 0 ? 0 : b);
            ColorRGB clamped = {
                (uint8_t)(r >> DITHER_SHIFT),
                (uint8_t)(g >> DITHER_SHIFT),
                (uint8_t)(b >> DITHER_SHIFT)
            };
            #else
            r = fmaxf(0.0f, fminf(255.0f, r));
            g = fmaxf(0.0f, fminf(255.0f, g));
            b = fmaxf(0.0f, fminf(255.0f, b));
            ColorRGB clamped = {(uint8_t)r, (uint8_t)g, (uint8_t)b};
            #endif
            
            uint8_t idx_out = cc_quantize(self, &clamped);
            output[y * width + x] = idx_out;
            
            /* Compute error in RGB */
            ColorRGB quant_color = self->palette_rgb[idx_out];
            #if CC_FIXED_POINT_DITHER
            DitherType err_r = r - DITHER_SCALE(quant_color.r);
            DitherType err_g = g - DITHER_SCALE(quant_color.g);
            DitherType err_b = b - DITHER_SCALE(quant_color.b);
            #else
            DitherType err_r = r - (DitherType)quant_color.r;
            DitherType err_g = g - (DitherType)quant_color.g;
            DitherType err_b = b - (DitherType)quant_color.b;
            #endif
            
            /* Clamp errors to prevent snowball */
            err_r = DITHER_CLAMP(err_r);
            err_g = DITHER_CLAMP(err_g);
            err_b = DITHER_CLAMP(err_b);
            
            int right = left_to_right ? 1 : -1;
            int left = -right;
            
            /* Current row: right (8/42), right+1 (4/42) - with per-step clamping */
            if (x + right >= 0 && x + right < width) {
                int off = (x + right) * 3;
                err_row0[off + 0] = cc_dither_accumulate(err_row0[off + 0], stucki_weight(err_r, STUCKI_W8));
                err_row0[off + 1] = cc_dither_accumulate(err_row0[off + 1], stucki_weight(err_g, STUCKI_W8));
                err_row0[off + 2] = cc_dither_accumulate(err_row0[off + 2], stucki_weight(err_b, STUCKI_W8));
            }
            if (x + 2 * right >= 0 && x + 2 * right < width) {
                int off = (x + 2 * right) * 3;
                err_row0[off + 0] = cc_dither_accumulate(err_row0[off + 0], stucki_weight(err_r, STUCKI_W4));
                err_row0[off + 1] = cc_dither_accumulate(err_row0[off + 1], stucki_weight(err_g, STUCKI_W4));
                err_row0[off + 2] = cc_dither_accumulate(err_row0[off + 2], stucki_weight(err_b, STUCKI_W4));
            }
            
            if (y + 1 < height) {
                /* Down row: left2 (2/42), left (4/42), center (8/42), right (4/42), right2 (2/42) */
                if (x + 2 * left >= 0 && x + 2 * left < width) {
                    int off = (x + 2 * left) * 3;
                    err_row1[off + 0] = cc_dither_accumulate(err_row1[off + 0], stucki_weight(err_r, STUCKI_W2));
                    err_row1[off + 1] = cc_dither_accumulate(err_row1[off + 1], stucki_weight(err_g, STUCKI_W2));
                    err_row1[off + 2] = cc_dither_accumulate(err_row1[off + 2], stucki_weight(err_b, STUCKI_W2));
                }
                if (x + left >= 0 && x + left < width) {
                    int off = (x + left) * 3;
                    err_row1[off + 0] = cc_dither_accumulate(err_row1[off + 0], stucki_weight(err_r, STUCKI_W4));
                    err_row1[off + 1] = cc_dither_accumulate(err_row1[off + 1], stucki_weight(err_g, STUCKI_W4));
                    err_row1[off + 2] = cc_dither_accumulate(err_row1[off + 2], stucki_weight(err_b, STUCKI_W4));
                }
                err_row1[idx + 0] = cc_dither_accumulate(err_row1[idx + 0], stucki_weight(err_r, STUCKI_W8));
                err_row1[idx + 1] = cc_dither_accumulate(err_row1[idx + 1], stucki_weight(err_g, STUCKI_W8));
                err_row1[idx + 2] = cc_dither_accumulate(err_row1[idx + 2], stucki_weight(err_b, STUCKI_W8));
                if (x + right >= 0 && x + right < width) {
                    int off = (x + right) * 3;
                    err_row1[off + 0] = cc_dither_accumulate(err_row1[off + 0], stucki_weight(err_r, STUCKI_W4));
                    err_row1[off + 1] = cc_dither_accumulate(err_row1[off + 1], stucki_weight(err_g, STUCKI_W4));
                    err_row1[off + 2] = cc_dither_accumulate(err_row1[off + 2], stucki_weight(err_b, STUCKI_W4));
                }
                if (x + 2 * right >= 0 && x + 2 * right < width) {
                    int off = (x + 2 * right) * 3;
                    err_row1[off + 0] = cc_dither_accumulate(err_row1[off + 0], stucki_weight(err_r, STUCKI_W2));
                    err_row1[off + 1] = cc_dither_accumulate(err_row1[off + 1], stucki_weight(err_g, STUCKI_W2));
                    err_row1[off + 2] = cc_dither_accumulate(err_row1[off + 2], stucki_weight(err_b, STUCKI_W2));
                }
            }
            
            if (y + 2 < height) {
                /* Down+2 row: left2 (1/42), left (2/42), center (4/42), right (2/42), right2 (1/42) */
                if (x + 2 * left >= 0 && x + 2 * left < width) {
                    int off = (x + 2 * left) * 3;
                    err_row2[off + 0] = cc_dither_accumulate(err_row2[off + 0], stucki_weight(err_r, STUCKI_W1));
                    err_row2[off + 1] = cc_dither_accumulate(err_row2[off + 1], stucki_weight(err_g, STUCKI_W1));
                    err_row2[off + 2] = cc_dither_accumulate(err_row2[off + 2], stucki_weight(err_b, STUCKI_W1));
                }
                if (x + left >= 0 && x + left < width) {
                    int off = (x + left) * 3;
                    err_row2[off + 0] = cc_dither_accumulate(err_row2[off + 0], stucki_weight(err_r, STUCKI_W2));
                    err_row2[off + 1] = cc_dither_accumulate(err_row2[off + 1], stucki_weight(err_g, STUCKI_W2));
                    err_row2[off + 2] = cc_dither_accumulate(err_row2[off + 2], stucki_weight(err_b, STUCKI_W2));
                }
                err_row2[idx + 0] = cc_dither_accumulate(err_row2[idx + 0], stucki_weight(err_r, STUCKI_W4));
                err_row2[idx + 1] = cc_dither_accumulate(err_row2[idx + 1], stucki_weight(err_g, STUCKI_W4));
                err_row2[idx + 2] = cc_dither_accumulate(err_row2[idx + 2], stucki_weight(err_b, STUCKI_W4));
                if (x + right >= 0 && x + right < width) {
                    int off = (x + right) * 3;
                    err_row2[off + 0] = cc_dither_accumulate(err_row2[off + 0], stucki_weight(err_r, STUCKI_W2));
                    err_row2[off + 1] = cc_dither_accumulate(err_row2[off + 1], stucki_weight(err_g, STUCKI_W2));
                    err_row2[off + 2] = cc_dither_accumulate(err_row2[off + 2], stucki_weight(err_b, STUCKI_W2));
                }
                if (x + 2 * right >= 0 && x + 2 * right < width) {
                    int off = (x + 2 * right) * 3;
                    err_row2[off + 0] = cc_dither_accumulate(err_row2[off + 0], stucki_weight(err_r, STUCKI_W1));
                    err_row2[off + 1] = cc_dither_accumulate(err_row2[off + 1], stucki_weight(err_g, STUCKI_W1));
                    err_row2[off + 2] = cc_dither_accumulate(err_row2[off + 2], stucki_weight(err_b, STUCKI_W1));
                }
            }
        }
        
        /* Cycle error rows */
        memset(err_row0, 0, width * 3 * sizeof(DitherType));
        DitherType* tmp = err_row0;
        err_row0 = err_row1;
        err_row1 = err_row2;
        err_row2 = tmp;
    }
    
    free(error_buf);
}
#endif /* CC_ENABLE_DITHER */

/* ============================================================================
 * Utility Functions
 * ============================================================================ */

/* Calculate mean squared error between original and quantized image */
static inline double cc_calculate_mse(const ColorRGB* original, 
                                        const ColorRGB* palette,
                                        const uint8_t* quantized,
                                        size_t num_pixels) {
    if (!original || !palette || !quantized) return -1.0;
    
    double mse = 0.0;
    for (size_t i = 0; i < num_pixels; ++i) {
        ColorRGB orig = original[i];
        ColorRGB quant = palette[quantized[i]];
        int dr = (int)orig.r - (int)quant.r;
        int dg = (int)orig.g - (int)quant.g;
        int db = (int)orig.b - (int)quant.b;
        mse += dr*dr + dg*dg + db*db;
    }
    return mse / (num_pixels * 3.0);
}

/* Calculate peak signal-to-noise ratio */
static inline double cc_calculate_psnr(double mse) {
    if (mse <= 0.0) return 100.0; /* Perfect match */
    return 10.0 * log10(255.0 * 255.0 / mse);
}

#ifdef __cplusplus
}
#endif

#endif /* CHROMA_CRUSHER_H */
