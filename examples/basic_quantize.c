/**
 * @file basic_quantize.c
 * @brief Basic example of using ChromaCrusher library
 * 
 * This example demonstrates:
 *   - Generating a palette from an image
 *   - Initializing the quantizer
 *   - Quantizing pixels with SIMD acceleration
 *   - Measuring performance
 */

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include "../include/ChromaCrusher.h"

/* Simple 64x64 test image generator (gradient) */
static void generate_gradient_image(ColorRGB* image, int width, int height) {
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int idx = y * width + x;
            image[idx].r = (uint8_t)((x * 255) / width);
            image[idx].g = (uint8_t)((y * 255) / height);
            image[idx].b = (uint8_t)(128 + 64 * sin(x * 0.1f) * cos(y * 0.1f));
        }
    }
}

/* Generate noisy image */
static void generate_noisy_image(ColorRGB* image, int width, int height) {
    srand(42);
    for (int i = 0; i < width * height; ++i) {
        image[i].r = (uint8_t)(rand() % 256);
        image[i].g = (uint8_t)(rand() % 256);
        image[i].b = (uint8_t)(rand() % 256);
    }
}

static double get_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

int main(int argc, char** argv) {
    (void)argc; (void)argv;
    
    printf("=== ChromaCrusher Basic Example ===\n\n");
    
    /* Configuration */
    const int width = 512;
    const int height = 512;
    const int num_pixels = width * height;
    const int target_colors = 256;
    
    printf("Image size: %dx%d (%d pixels)\n", width, height, num_pixels);
    printf("Target palette size: %d colors\n\n", target_colors);
    
    /* Allocate image buffer */
    ColorRGB* image = (ColorRGB*)malloc(num_pixels * sizeof(ColorRGB));
    if (!image) {
        fprintf(stderr, "Failed to allocate image buffer\n");
        return 1;
    }
    
    /* Generate test image */
    printf("Generating gradient test image...\n");
    generate_gradient_image(image, width, height);
    
    /* Generate palette using median-cut */
    printf("Generating palette with median-cut...\n");
    ColorRGB palette[CC_PALETTE_SIZE];
    
    double t0 = get_time_ms();
    int ret = cc_generate_palette_median_cut(image, num_pixels, palette, target_colors);
    double t1 = get_time_ms();
    
    if (ret != 0) {
        fprintf(stderr, "Palette generation failed\n");
        free(image);
        return 1;
    }
    
    printf("Palette generated in %.3f ms\n", t1 - t0);
    
    /* Print first 16 palette colors */
    printf("\nFirst 16 palette colors:\n");
    for (int i = 0; i < 16 && i < target_colors; ++i) {
        printf("  [%3d] RGB(%3d, %3d, %3d)\n", i, 
               palette[i].r, palette[i].g, palette[i].b);
    }
    
    /* Initialize quantizer */
    printf("\nInitializing quantizer...\n");
    ChromaCrusherQuantizer quantizer;
    
    t0 = get_time_ms();
    ret = cc_initialize(&quantizer, palette);
    t1 = get_time_ms();
    
    if (ret != 0) {
        fprintf(stderr, "Quantizer initialization failed\n");
        free(image);
        return 1;
    }
    
    printf("Quantizer initialized in %.3f ms\n", t1 - t0);
    printf("SIMD level: %s\n", 
           quantizer.simd_level == CC_AVX512 ? "AVX-512" :
           quantizer.simd_level == CC_AVX2 ? "AVX2" :
           quantizer.simd_level == CC_SSE ? "SSE" :
           quantizer.simd_level == CC_NEON ? "NEON" : "Scalar");
    
    /* Allocate output buffer */
    uint8_t* quantized = (uint8_t*)malloc(num_pixels * sizeof(uint8_t));
    if (!quantized) {
        fprintf(stderr, "Failed to allocate output buffer\n");
        free(image);
        return 1;
    }
    
    /* Quantize without dithering */
    printf("\nQuantizing (no dithering)...\n");
    t0 = get_time_ms();
    cc_quantize_batch(&quantizer, image, quantized, num_pixels);
    t1 = get_time_ms();
    
    double quantize_time = t1 - t0;
    double pixels_per_ms = num_pixels / quantize_time;
    double mpixels_per_sec = pixels_per_ms / 1000.0;
    
    printf("Quantized in %.3f ms (%.2f MP/s)\n", quantize_time, mpixels_per_sec);
    
    /* Calculate MSE and PSNR */
    double mse = cc_calculate_mse(image, palette, quantized, num_pixels);
    double psnr = cc_calculate_psnr(mse);
    
    printf("\nQuality metrics:\n");
    printf("  MSE:  %.4f\n", mse);
    printf("  PSNR: %.2f dB\n", psnr);
    
#if CC_ENABLE_DITHER
    /* Quantize with dithering */
    printf("\nQuantizing with Stucki dithering...\n");
    t0 = get_time_ms();
    cc_quantize_dither(&quantizer, image, quantized, width, height);
    t1 = get_time_ms();
    
    printf("Dithered in %.3f ms\n", t1 - t0);
    
    /* Calculate quality with dithering */
    mse = cc_calculate_mse(image, palette, quantized, num_pixels);
    psnr = cc_calculate_psnr(mse);
    
    printf("\nQuality metrics (dithered):\n");
    printf("  MSE:  %.4f\n", mse);
    printf("  PSNR: %.2f dB\n", psnr);
#endif
    
    /* Test with noisy image */
    printf("\n--- Testing with noisy image ---\n");
    generate_noisy_image(image, width, height);
    
    /* Regenerate palette for noisy image */
    t0 = get_time_ms();
    cc_generate_palette_median_cut(image, num_pixels, palette, target_colors);
    t1 = get_time_ms();
    printf("Palette generation (noisy): %.3f ms\n", t1 - t0);
    
    /* Reinitialize with new palette */
    cc_initialize(&quantizer, palette);
    
    /* Quantize */
    t0 = get_time_ms();
    cc_quantize_batch(&quantizer, image, quantized, num_pixels);
    t1 = get_time_ms();
    
    printf("Quantization (noisy): %.3f ms (%.2f MP/s)\n", 
           t1 - t0, num_pixels / (t1 - t0) / 1000.0);
    
    /* Cleanup */
    free(image);
    free(quantized);
    
    printf("\n=== Example completed successfully ===\n");
    return 0;
}
