/**
 * @file kmeans_comparison.c
 * @brief Compare median-cut vs K-means palette generation
 * 
 * This example demonstrates:
 *   - Generating palettes with both algorithms
 *   - Comparing quality (MSE/PSNR)
 *   - Comparing performance
 */

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <math.h>
#include "../include/ChromaCrusher.h"

/* Generate test image with distinct color regions */
static void generate_test_image(ColorRGB* image, int width, int height) {
    /* Create regions with different colors */
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int idx = y * width + x;
            
            /* Create 4 quadrants with different characteristics */
            if (x < width / 2 && y < height / 2) {
                /* Top-left: smooth gradient */
                image[idx].r = (uint8_t)((x * 2 * 255) / width);
                image[idx].g = (uint8_t)((y * 2 * 255) / height);
                image[idx].b = 128;
            } else if (x >= width / 2 && y < height / 2) {
                /* Top-right: high frequency pattern */
                image[idx].r = (uint8_t)(128 + 127 * sin(x * 0.5f));
                image[idx].g = (uint8_t)(128 + 127 * cos(y * 0.5f));
                image[idx].b = (uint8_t)(128 + 127 * sin((x + y) * 0.3f));
            } else if (x < width / 2 && y >= height / 2) {
                /* Bottom-left: solid colors with noise */
                int region = (x / (width / 8)) % 4;
                int noise = (rand() % 32) - 16;
                switch (region) {
                    case 0: image[idx] = (ColorRGB){255, 0, 0}; break;
                    case 1: image[idx] = (ColorRGB){0, 255, 0}; break;
                    case 2: image[idx] = (ColorRGB){0, 0, 255}; break;
                    case 3: image[idx] = (ColorRGB){255, 255, 0}; break;
                }
                image[idx].r = (uint8_t)fmax(0, fmin(255, image[idx].r + noise));
                image[idx].g = (uint8_t)fmax(0, fmin(255, image[idx].g + noise));
                image[idx].b = (uint8_t)fmax(0, fmin(255, image[idx].b + noise));
            } else {
                /* Bottom-right: photo-like (simulated) */
                float fx = x / (float)width;
                float fy = y / (float)height;
                image[idx].r = (uint8_t)(255 * fx * (1 - fy) + 100 * fy);
                image[idx].g = (uint8_t)(200 * (1 - fx) * fy + 50 * fx);
                image[idx].b = (uint8_t)(150 * fx * fy + 100 * (1 - fx) * (1 - fy));
            }
        }
    }
}

static double get_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static void evaluate_quality(const char* name,
                              const ColorRGB* original,
                              const ColorRGB* palette,
                              const uint8_t* quantized,
                              int num_pixels,
                              double palette_time,
                              double quantize_time) {
    double mse = cc_calculate_mse(original, palette, quantized, num_pixels);
    double psnr = cc_calculate_psnr(mse);
    
    printf("\n%s Results:\n", name);
    printf("  Palette generation: %.3f ms\n", palette_time);
    printf("  Quantization:       %.3f ms\n", quantize_time);
    printf("  Total:              %.3f ms\n", palette_time + quantize_time);
    printf("  MSE:                %.4f\n", mse);
    printf("  PSNR:               %.2f dB\n", psnr);
}

int main(int argc, char** argv) {
    (void)argc; (void)argv;
    
    printf("=== Median-Cut vs K-Means Comparison ===\n\n");
    
    srand(42);
    
    /* Configuration */
    const int width = 512;
    const int height = 512;
    const int num_pixels = width * height;
    const int target_colors = 64;  /* Smaller palette to see differences */
    
    printf("Image size: %dx%d (%d pixels)\n", width, height, num_pixels);
    printf("Target palette: %d colors\n\n", target_colors);
    
    /* Allocate buffers */
    ColorRGB* image = (ColorRGB*)malloc(num_pixels * sizeof(ColorRGB));
    uint8_t* quantized_mc = (uint8_t*)malloc(num_pixels * sizeof(uint8_t));
    uint8_t* quantized_km = (uint8_t*)malloc(num_pixels * sizeof(uint8_t));
    
    if (!image || !quantized_mc || !quantized_km) {
        fprintf(stderr, "Memory allocation failed\n");
        return 1;
    }
    
    /* Generate test image */
    printf("Generating test image...\n");
    generate_test_image(image, width, height);
    
    /* Palettes */
    ColorRGB palette_mc[CC_PALETTE_SIZE];
    ColorRGB palette_km[CC_PALETTE_SIZE];
    
    /* ========== Median-Cut ========== */
    printf("\n--- Median-Cut ---\n");
    
    double t0 = get_time_ms();
    int ret = cc_generate_palette_median_cut(image, num_pixels, palette_mc, target_colors);
    double t1 = get_time_ms();
    
    if (ret != 0) {
        fprintf(stderr, "Median-cut failed\n");
        return 1;
    }
    double mc_palette_time = t1 - t0;
    
    /* Initialize and quantize */
    ChromaCrusherQuantizer quantizer_mc;
    cc_initialize(&quantizer_mc, palette_mc);
    
    t0 = get_time_ms();
    cc_quantize_batch(&quantizer_mc, image, quantized_mc, num_pixels);
    t1 = get_time_ms();
    double mc_quantize_time = t1 - t0;
    
    /* ========== K-Means ========== */
    printf("\n--- K-Means ---\n");
    
    t0 = get_time_ms();
    int iterations = cc_generate_palette_kmeans(image, num_pixels, palette_km, 
                                                  target_colors, 100);
    t1 = get_time_ms();
    
    if (iterations < 0) {
        fprintf(stderr, "K-means failed\n");
        return 1;
    }
    double km_palette_time = t1 - t0;
    
    printf("K-means converged in %d iterations\n", iterations);
    
    /* Initialize and quantize */
    ChromaCrusherQuantizer quantizer_km;
    cc_initialize(&quantizer_km, palette_km);
    
    t0 = get_time_ms();
    cc_quantize_batch(&quantizer_km, image, quantized_km, num_pixels);
    t1 = get_time_ms();
    double km_quantize_time = t1 - t0;
    
    /* ========== Evaluation ========== */
    evaluate_quality("Median-Cut", image, palette_mc, quantized_mc, num_pixels,
                     mc_palette_time, mc_quantize_time);
    
    evaluate_quality("K-Means", image, palette_km, quantized_km, num_pixels,
                     km_palette_time, km_quantize_time);
    
    /* ========== Comparison ========== */
    printf("\n--- Comparison ---\n");
    
    double mc_mse = cc_calculate_mse(image, palette_mc, quantized_mc, num_pixels);
    double km_mse = cc_calculate_mse(image, palette_km, quantized_km, num_pixels);
    double mc_total = mc_palette_time + mc_quantize_time;
    double km_total = km_palette_time + km_quantize_time;
    
    printf("Speed: Median-Cut is %.2fx %s\n",
           km_total > mc_total ? km_total / mc_total : mc_total / km_total,
           km_total > mc_total ? "faster" : "slower");
    
    printf("Quality: K-Means MSE is %.2f%% %s\n",
           fabs(km_mse - mc_mse) / mc_mse * 100,
           km_mse < mc_mse ? "better" : "worse");
    
    /* Print palette comparison */
    printf("\n--- Palette Comparison (first 8 colors) ---\n");
    printf("Index | Median-Cut RGB      | K-Means RGB\n");
    printf("------+---------------------+---------------------\n");
    for (int i = 0; i < 8 && i < target_colors; ++i) {
        printf("  %3d | (%3d, %3d, %3d)     | (%3d, %3d, %3d)\n", i,
               palette_mc[i].r, palette_mc[i].g, palette_mc[i].b,
               palette_km[i].r, palette_km[i].g, palette_km[i].b);
    }
    
    /* Cleanup */
    free(image);
    free(quantized_mc);
    free(quantized_km);
    
    printf("\n=== Comparison completed ===\n");
    return 0;
}
