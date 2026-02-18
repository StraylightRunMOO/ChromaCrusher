/**
 * @file bench_quantize.c
 * @brief Performance benchmarks for ChromaCrusher
 * 
 * Benchmarks:
 *   - Palette generation (median-cut vs K-means)
 *   - Quantization throughput (scalar, SSE, AVX2, AVX-512, NEON)
 *   - Dithering performance
 *   - Temporal coherence gains
 *   - Color space conversion speed
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include "../include/ChromaCrusher.h"

#define WARMUP_ITERATIONS 2
#define BENCHMARK_ITERATIONS 5

typedef struct {
    const char* name;
    double time_ms;
    double throughput_mpps;  /* Million pixels per second */
    double std_dev_ms;
} BenchmarkResult;

static double get_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static double calculate_std_dev(const double* times, int n, double mean) {
    double sum_sq = 0.0;
    for (int i = 0; i < n; ++i) {
        double diff = times[i] - mean;
        sum_sq += diff * diff;
    }
    return sqrt(sum_sq / n);
}

static void print_result(const BenchmarkResult* r) {
    printf("  %-40s %8.3f ms  %8.2f MP/s  (+-%.3f ms)\n",
           r->name, r->time_ms, r->throughput_mpps, r->std_dev_ms);
}

/* Generate test images */
static void generate_gradient(ColorRGB* image, int width, int height) {
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int idx = y * width + x;
            image[idx].r = (uint8_t)((x * 255) / width);
            image[idx].g = (uint8_t)((y * 255) / height);
            image[idx].b = (uint8_t)(128);
        }
    }
}

static void generate_noise(ColorRGB* image, int width, int height) {
    for (int i = 0; i < width * height; ++i) {
        image[i].r = (uint8_t)(rand() % 256);
        image[i].g = (uint8_t)(rand() % 256);
        image[i].b = (uint8_t)(rand() % 256);
    }
}

static void generate_photo_like(ColorRGB* image, int width, int height) {
    /* Simulate photo-like content with smooth variations */
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int idx = y * width + x;
            float fx = x / (float)width;
            float fy = y / (float)height;
            
            image[idx].r = (uint8_t)(255 * fx * (1 - fy) + 50 * fy);
            image[idx].g = (uint8_t)(200 * (1 - fx) * fy + 100 * fx);
            image[idx].b = (uint8_t)(150 * fx * fy + 80 * (1 - fx) * (1 - fy));
        }
    }
}

/* ============================================================================
 * Benchmark Functions
 * ============================================================================ */

static BenchmarkResult bench_palette_median_cut(const ColorRGB* image, int num_pixels, 
                                                 int target_colors) {
    ColorRGB palette[CC_PALETTE_SIZE];
    double times[BENCHMARK_ITERATIONS];
    
    for (int i = 0; i < WARMUP_ITERATIONS; ++i) {
        cc_generate_palette_median_cut(image, num_pixels, palette, target_colors);
    }
    
    for (int i = 0; i < BENCHMARK_ITERATIONS; ++i) {
        double t0 = get_time_ms();
        cc_generate_palette_median_cut(image, num_pixels, palette, target_colors);
        double t1 = get_time_ms();
        times[i] = t1 - t0;
    }
    
    double mean = 0.0;
    for (int i = 0; i < BENCHMARK_ITERATIONS; ++i) mean += times[i];
    mean /= BENCHMARK_ITERATIONS;
    
    char name[64];
    snprintf(name, sizeof(name), "Palette: Median-Cut (%d colors)", target_colors);
    
    BenchmarkResult r = {
        strdup(name),
        mean,
        num_pixels / mean / 1000.0,
        calculate_std_dev(times, BENCHMARK_ITERATIONS, mean)
    };
    return r;
}

static BenchmarkResult bench_palette_kmeans(const ColorRGB* image, int num_pixels,
                                             int target_colors) {
    ColorRGB palette[CC_PALETTE_SIZE];
    double times[BENCHMARK_ITERATIONS];
    
    for (int i = 0; i < WARMUP_ITERATIONS; ++i) {
        cc_generate_palette_kmeans(image, num_pixels, palette, target_colors, 50);
    }
    
    for (int i = 0; i < BENCHMARK_ITERATIONS; ++i) {
        double t0 = get_time_ms();
        cc_generate_palette_kmeans(image, num_pixels, palette, target_colors, 50);
        double t1 = get_time_ms();
        times[i] = t1 - t0;
    }
    
    double mean = 0.0;
    for (int i = 0; i < BENCHMARK_ITERATIONS; ++i) mean += times[i];
    mean /= BENCHMARK_ITERATIONS;
    
    char name[64];
    snprintf(name, sizeof(name), "Palette: K-Means (%d colors)", target_colors);
    
    BenchmarkResult r = {
        strdup(name),
        mean,
        num_pixels / mean / 1000.0,
        calculate_std_dev(times, BENCHMARK_ITERATIONS, mean)
    };
    return r;
}

static BenchmarkResult bench_quantize(ChromaCrusherQuantizer* q,
                                       const ColorRGB* image, int num_pixels,
                                       const char* variant) {
    uint8_t* output = (uint8_t*)malloc(num_pixels);
    double times[BENCHMARK_ITERATIONS];
    
    for (int i = 0; i < WARMUP_ITERATIONS; ++i) {
        cc_quantize_batch(q, image, output, num_pixels);
    }
    
    for (int i = 0; i < BENCHMARK_ITERATIONS; ++i) {
        double t0 = get_time_ms();
        cc_quantize_batch(q, image, output, num_pixels);
        double t1 = get_time_ms();
        times[i] = t1 - t0;
    }
    
    free(output);
    
    double mean = 0.0;
    for (int i = 0; i < BENCHMARK_ITERATIONS; ++i) mean += times[i];
    mean /= BENCHMARK_ITERATIONS;
    
    char name[64];
    snprintf(name, sizeof(name), "Quantize: %s", variant);
    
    BenchmarkResult r = {
        strdup(name),
        mean,
        num_pixels / mean / 1000.0,
        calculate_std_dev(times, BENCHMARK_ITERATIONS, mean)
    };
    return r;
}

#if CC_ENABLE_DITHER
static BenchmarkResult bench_dither(ChromaCrusherQuantizer* q,
                                     const ColorRGB* image, int width, int height,
                                     const char* variant) {
    uint8_t* output = (uint8_t*)malloc(width * height);
    double times[BENCHMARK_ITERATIONS];
    
    for (int i = 0; i < WARMUP_ITERATIONS; ++i) {
        cc_quantize_dither(q, image, output, width, height);
    }
    
    for (int i = 0; i < BENCHMARK_ITERATIONS; ++i) {
        double t0 = get_time_ms();
        cc_quantize_dither(q, image, output, width, height);
        double t1 = get_time_ms();
        times[i] = t1 - t0;
    }
    
    free(output);
    
    double mean = 0.0;
    for (int i = 0; i < BENCHMARK_ITERATIONS; ++i) mean += times[i];
    mean /= BENCHMARK_ITERATIONS;
    
    char name[64];
    snprintf(name, sizeof(name), "Dither: %s", variant);
    
    BenchmarkResult r = {
        strdup(name),
        mean,
        (width * height) / mean / 1000.0,
        calculate_std_dev(times, BENCHMARK_ITERATIONS, mean)
    };
    return r;
}
#endif

static BenchmarkResult bench_temporal_coherence(ChromaCrusherQuantizer* q,
                                                 const ColorRGB* frame1,
                                                 const ColorRGB* frame2,
                                                 int num_pixels) {
    uint8_t* prev_indices = (uint8_t*)malloc(num_pixels);
    uint8_t* output = (uint8_t*)malloc(num_pixels);
    double times[BENCHMARK_ITERATIONS];
    
    cc_quantize_batch(q, frame1, prev_indices, num_pixels);
    
    for (int i = 0; i < WARMUP_ITERATIONS; ++i) {
        cc_quantize_batch_with_hints(q, frame2, output, prev_indices, frame1, 
                                       num_pixels, 30);
    }
    
    for (int i = 0; i < BENCHMARK_ITERATIONS; ++i) {
        double t0 = get_time_ms();
        cc_quantize_batch_with_hints(q, frame2, output, prev_indices, frame1,
                                       num_pixels, 30);
        double t1 = get_time_ms();
        times[i] = t1 - t0;
    }
    
    free(prev_indices);
    free(output);
    
    double mean = 0.0;
    for (int i = 0; i < BENCHMARK_ITERATIONS; ++i) mean += times[i];
    mean /= BENCHMARK_ITERATIONS;
    
    BenchmarkResult r = {
        strdup("Temporal Coherence (30% similar)"),
        mean,
        num_pixels / mean / 1000.0,
        calculate_std_dev(times, BENCHMARK_ITERATIONS, mean)
    };
    return r;
}

/* ============================================================================
 * Main
 * ============================================================================ */

int main(int argc, char** argv) {
    (void)argc; (void)argv;
    
    printf("=== ChromaCrusher Benchmarks ===\n\n");
    
    srand(42);
    
    /* System info */
    printf("System Information:\n");
    SimdLevel simd = detect_simd();
    printf("  SIMD Level: %s\n",
           simd == CC_AVX512 ? "AVX-512" :
           simd == CC_AVX2 ? "AVX2" :
           simd == CC_SSE ? "SSE" :
           simd == CC_NEON ? "NEON" : "Scalar");
    printf("  OpenMP: %s\n", 
#ifdef _OPENMP
           "Enabled"
#else
           "Disabled"
#endif
    );
    printf("  Oklab: %s\n", CC_USE_OKLAB ? "Enabled" : "Disabled");
    printf("  Dither: %s\n", CC_ENABLE_DITHER ? "Enabled" : "Disabled");
    printf("  Fixed-point dither: %s\n", CC_FIXED_POINT_DITHER ? "Enabled" : "Disabled");
    printf("\n");
    
    /* Test configurations */
    const int sizes[][2] = {
        {512, 512},
        {1920, 1080},
        {3840, 2160}
    };
    const int num_sizes = sizeof(sizes) / sizeof(sizes[0]);
    const int palette_sizes[] = {16, 64, 256};
    const int num_palette_sizes = sizeof(palette_sizes) / sizeof(palette_sizes[0]);
    
    for (int s = 0; s < num_sizes; ++s) {
        int width = sizes[s][0];
        int height = sizes[s][1];
        int num_pixels = width * height;
        
        printf("--- %dx%d (%d MP) ---\n\n", width, height, num_pixels / 1000000);
        
        /* Allocate images */
        ColorRGB* gradient = (ColorRGB*)malloc(num_pixels * sizeof(ColorRGB));
        ColorRGB* noise = (ColorRGB*)malloc(num_pixels * sizeof(ColorRGB));
        ColorRGB* photo = (ColorRGB*)malloc(num_pixels * sizeof(ColorRGB));
        ColorRGB* frame2 = (ColorRGB*)malloc(num_pixels * sizeof(ColorRGB));
        
        generate_gradient(gradient, width, height);
        generate_noise(noise, width, height);
        generate_photo_like(photo, width, height);
        
        /* Create slightly different frame for temporal coherence */
        memcpy(frame2, photo, num_pixels * sizeof(ColorRGB));
        for (int i = 0; i < num_pixels / 10; ++i) {
            int idx = rand() % num_pixels;
            frame2[idx].r = (uint8_t)(frame2[idx].r + (rand() % 20 - 10));
        }
        
        /* Palette generation benchmarks */
        printf("Palette Generation:\n");
        for (int p = 0; p < num_palette_sizes; ++p) {
            BenchmarkResult r_mc = bench_palette_median_cut(photo, num_pixels, palette_sizes[p]);
            print_result(&r_mc);
            free((void*)r_mc.name);
            
            /* Only run K-means for small images and small palettes */
            if (palette_sizes[p] <= 16 && num_pixels <= 1920*1080) {
                BenchmarkResult r_km = bench_palette_kmeans(photo, num_pixels, palette_sizes[p]);
                print_result(&r_km);
                free((void*)r_km.name);
            }
        }
        printf("\n");
        
        /* Quantization benchmarks */
        printf("Quantization:\n");
        
        ColorRGB palette[CC_PALETTE_SIZE];
        cc_generate_palette_median_cut(photo, num_pixels, palette, 256);
        
        ChromaCrusherQuantizer q;
        cc_initialize(&q, palette);
        
        BenchmarkResult r_grad = bench_quantize(&q, gradient, num_pixels, "Gradient");
        print_result(&r_grad);
        free((void*)r_grad.name);
        
        BenchmarkResult r_noise = bench_quantize(&q, noise, num_pixels, "Noise");
        print_result(&r_noise);
        free((void*)r_noise.name);
        
        BenchmarkResult r_photo = bench_quantize(&q, photo, num_pixels, "Photo-like");
        print_result(&r_photo);
        free((void*)r_photo.name);
        
#if CC_ENABLE_DITHER
        printf("\nDithering:\n");
        BenchmarkResult r_dither = bench_dither(&q, photo, width, height, "Stucki");
        print_result(&r_dither);
        free((void*)r_dither.name);
#endif
        
        printf("\nTemporal Coherence:\n");
        BenchmarkResult r_coherent = bench_temporal_coherence(&q, photo, frame2, num_pixels);
        print_result(&r_coherent);
        free((void*)r_coherent.name);
        
        /* Show speedup */
        printf("\n  Temporal speedup: %.2fx\n", r_photo.time_ms / r_coherent.time_ms);
        
        free(gradient);
        free(noise);
        free(photo);
        free(frame2);
        
        printf("\n");
    }
    
    printf("=== Benchmarks Complete ===\n");
    return 0;
}
