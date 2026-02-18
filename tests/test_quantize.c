/**
 * @file test_quantize.c
 * @brief Comprehensive test suite for ChromaCrusher
 * 
 * Tests cover:
 *   - Initialization and basic functionality
 *   - Palette generation (median-cut and K-means)
 *   - Quantization accuracy
 *   - SIMD implementations
 *   - Dithering
 *   - Edge cases and error handling
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <math.h>
#include <float.h>
#include "../include/ChromaCrusher.h"

/* Test statistics */
static int tests_run = 0;
static int tests_passed = 0;
static int tests_failed = 0;

/* Test macro */
#define TEST(name) static void test_##name(void)
#define RUN_TEST(name) do { \
    printf("  Running %s... ", #name); \
    fflush(stdout); \
    tests_run++; \
    test_##name(); \
    tests_passed++; \
    printf("PASSED\n"); \
} while(0)

#define ASSERT(cond) do { \
    if (!(cond)) { \
        printf("FAILED\n    Assertion failed: %s at line %d\n", #cond, __LINE__); \
        tests_failed++; \
        tests_passed--; \
        return; \
    } \
} while(0)

#define ASSERT_EQ(a, b) ASSERT((a) == (b))
#define ASSERT_NE(a, b) ASSERT((a) != (b))
#define ASSERT_LT(a, b) ASSERT((a) < (b))
#define ASSERT_GT(a, b) ASSERT((a) > (b))
#define ASSERT_LE(a, b) ASSERT((a) <= (b))
#define ASSERT_GE(a, b) ASSERT((a) >= (b))
#define ASSERT_NEAR(a, b, eps) ASSERT(fabs((a) - (b)) < (eps))

/* ============================================================================
 * Test Cases
 * ============================================================================ */

TEST(initialization) {
    ChromaCrusherQuantizer q;
    ColorRGB palette[CC_PALETTE_SIZE];
    
    /* Fill palette with gradient */
    for (int i = 0; i < CC_PALETTE_SIZE; ++i) {
        palette[i].r = (uint8_t)i;
        palette[i].g = (uint8_t)(255 - i);
        palette[i].b = 128;
    }
    
    int ret = cc_initialize(&q, palette);
    ASSERT_EQ(ret, 0);
    ASSERT_EQ(q.initialized, 1);
    ASSERT_NE(q.simd_level, CC_SCALAR); /* Should detect some SIMD on modern CPUs */
    
    /* Verify palette copied */
    for (int i = 0; i < CC_PALETTE_SIZE; ++i) {
        ASSERT_EQ(q.palette_rgb[i].r, (uint8_t)i);
        ASSERT_EQ(q.palette_rgb[i].g, (uint8_t)(255 - i));
        ASSERT_EQ(q.palette_rgb[i].b, 128);
    }
}

TEST(initialization_null) {
    ChromaCrusherQuantizer q;
    ColorRGB palette[CC_PALETTE_SIZE];
    
    /* NULL self should fail */
    int ret = cc_initialize(NULL, palette);
    ASSERT_EQ(ret, -1);
    
    /* NULL palette should fail */
    ret = cc_initialize(&q, NULL);
    ASSERT_EQ(ret, -1);
}

TEST(quantize_basic) {
    ChromaCrusherQuantizer q;
    ColorRGB palette[CC_PALETTE_SIZE];
    
    /* Create a full palette with 256 distinct grayscale colors */
    for (int i = 0; i < CC_PALETTE_SIZE; ++i) {
        palette[i].r = (uint8_t)i;
        palette[i].g = (uint8_t)i;
        palette[i].b = (uint8_t)i;
    }
    
    cc_initialize(&q, palette);
    
    /* Quantize various colors - verify we get close matches */
    for (int i = 0; i < 256; i += 16) {
        ColorRGB c = {(uint8_t)i, (uint8_t)i, (uint8_t)i};
        uint8_t idx = cc_quantize(&q, &c);
        /* Should find a valid palette index */
        ASSERT_LT(idx, CC_PALETTE_SIZE);
        /* The returned color should be very close to the query */
        int dr = (int)palette[idx].r - (int)c.r;
        int dg = (int)palette[idx].g - (int)c.g;
        int db = (int)palette[idx].b - (int)c.b;
        int dist = dr*dr + dg*dg + db*db;
        /* With 256 grayscale levels, should be within 3 levels */
        ASSERT_LE(dist, 27);  /* (3^2) * 3 = 27 */
    }
}

TEST(quantize_null) {
    ColorRGB c = {128, 128, 128};
    
    /* NULL quantizer should return 0 */
    uint8_t idx = cc_quantize(NULL, &c);
    ASSERT_EQ(idx, 0);
    
    /* Uninitialized quantizer should return 0 */
    ChromaCrusherQuantizer q;
    memset(&q, 0, sizeof(q));
    idx = cc_quantize(&q, &c);
    ASSERT_EQ(idx, 0);
}

TEST(palette_median_cut_basic) {
    /* Create image with 4 distinct colors */
    ColorRGB image[100];
    for (int i = 0; i < 25; ++i) image[i] = (ColorRGB){255, 0, 0};    /* Red */
    for (int i = 25; i < 50; ++i) image[i] = (ColorRGB){0, 255, 0};   /* Green */
    for (int i = 50; i < 75; ++i) image[i] = (ColorRGB){0, 0, 255};   /* Blue */
    for (int i = 75; i < 100; ++i) image[i] = (ColorRGB){255, 255, 0}; /* Yellow */
    
    ColorRGB palette[16];
    int ret = cc_generate_palette_median_cut(image, 100, palette, 4);
    ASSERT_EQ(ret, 0);
    
    /* Should find colors close to the originals */
    int found_red = 0, found_green = 0, found_blue = 0, found_yellow = 0;
    for (int i = 0; i < 4; ++i) {
        if (palette[i].r > 200 && palette[i].g < 50 && palette[i].b < 50) found_red = 1;
        if (palette[i].r < 50 && palette[i].g > 200 && palette[i].b < 50) found_green = 1;
        if (palette[i].r < 50 && palette[i].g < 50 && palette[i].b > 200) found_blue = 1;
        if (palette[i].r > 200 && palette[i].g > 200 && palette[i].b < 50) found_yellow = 1;
    }
    
    ASSERT(found_red);
    ASSERT(found_green);
    ASSERT(found_blue);
    ASSERT(found_yellow);
}

TEST(palette_median_cut_null) {
    ColorRGB image[10];
    ColorRGB palette[16];
    
    /* NULL image should fail */
    int ret = cc_generate_palette_median_cut(NULL, 10, palette, 4);
    ASSERT_EQ(ret, -1);
    
    /* NULL palette should fail */
    ret = cc_generate_palette_median_cut(image, 10, NULL, 4);
    ASSERT_EQ(ret, -1);
    
    /* Zero pixels should fail */
    ret = cc_generate_palette_median_cut(image, 0, palette, 4);
    ASSERT_EQ(ret, -1);
    
    /* Zero target colors should fail */
    ret = cc_generate_palette_median_cut(image, 10, palette, 0);
    ASSERT_EQ(ret, -1);
}

TEST(palette_kmeans_basic) {
    /* Create image with 4 distinct color clusters - use deterministic values */
    ColorRGB image[400];
    
    /* Cluster 1: Pure Red region */
    for (int i = 0; i < 100; ++i) {
        image[i].r = 250;
        image[i].g = 10;
        image[i].b = 10;
    }
    
    /* Cluster 2: Pure Green region */
    for (int i = 100; i < 200; ++i) {
        image[i].r = 10;
        image[i].g = 250;
        image[i].b = 10;
    }
    
    /* Cluster 3: Pure Blue region */
    for (int i = 200; i < 300; ++i) {
        image[i].r = 10;
        image[i].g = 10;
        image[i].b = 250;
    }
    
    /* Cluster 4: White region */
    for (int i = 300; i < 400; ++i) {
        image[i].r = 250;
        image[i].g = 250;
        image[i].b = 250;
    }
    
    ColorRGB palette[16];
    int iterations = cc_generate_palette_kmeans(image, 400, palette, 4, 100);
    
    ASSERT_GE(iterations, 0);  /* Should succeed */
    ASSERT_LE(iterations, 100); /* Should not exceed max iterations */
    
    /* Should find colors close to the cluster centers */
    int found_red = 0, found_green = 0, found_blue = 0, found_white = 0;
    for (int i = 0; i < 4; ++i) {
        if (palette[i].r > 200 && palette[i].g < 100 && palette[i].b < 100) found_red = 1;
        if (palette[i].r < 100 && palette[i].g > 200 && palette[i].b < 100) found_green = 1;
        if (palette[i].r < 100 && palette[i].g < 100 && palette[i].b > 200) found_blue = 1;
        if (palette[i].r > 200 && palette[i].g > 200 && palette[i].b > 200) found_white = 1;
    }
    
    ASSERT(found_red);
    ASSERT(found_green);
    ASSERT(found_blue);
    ASSERT(found_white);
}

TEST(palette_kmeans_convergence) {
    /* Image with fewer pixels than target colors */
    ColorRGB image[10];
    for (int i = 0; i < 10; ++i) {
        image[i] = (ColorRGB){(uint8_t)(i * 25), 0, 0};
    }
    
    ColorRGB palette[32];
    int iterations = cc_generate_palette_kmeans(image, 10, palette, 32, 100);
    
    /* Should handle gracefully and return all unique colors */
    ASSERT_GE(iterations, 0);
}

TEST(quantize_batch) {
    ChromaCrusherQuantizer q;
    ColorRGB palette[CC_PALETTE_SIZE];
    
    /* Create simple palette */
    for (int i = 0; i < 256; ++i) {
        palette[i].r = (uint8_t)i;
        palette[i].g = (uint8_t)i;
        palette[i].b = (uint8_t)i;
    }
    
    cc_initialize(&q, palette);
    
    /* Create test pixels */
    ColorRGB pixels[1000];
    uint8_t output[1000];
    
    for (int i = 0; i < 1000; ++i) {
        pixels[i].r = (uint8_t)(i % 256);
        pixels[i].g = (uint8_t)(i % 256);
        pixels[i].b = (uint8_t)(i % 256);
    }
    
    cc_quantize_batch(&q, pixels, output, 1000);
    
    /* Verify outputs are valid palette indices */
    for (int i = 0; i < 1000; ++i) {
        ASSERT_LT(output[i], CC_PALETTE_SIZE);
    }
}

TEST(mse_calculation) {
    ColorRGB original[4] = {
        {255, 0, 0}, {0, 255, 0}, {0, 0, 255}, {255, 255, 255}
    };
    
    ColorRGB palette[4] = {
        {255, 0, 0}, {0, 255, 0}, {0, 0, 255}, {255, 255, 255}
    };
    
    uint8_t quantized[4] = {0, 1, 2, 3};
    
    double mse = cc_calculate_mse(original, palette, quantized, 4);
    ASSERT_EQ(mse, 0.0);  /* Perfect match */
    
    double psnr = cc_calculate_psnr(mse);
    ASSERT_EQ(psnr, 100.0);  /* Max PSNR for perfect match */
}

TEST(mse_with_error) {
    ColorRGB original[1] = {{255, 255, 255}};
    ColorRGB palette[2] = {{0, 0, 0}, {128, 128, 128}};
    uint8_t quantized[1] = {0};  /* Quantized to black */
    
    double mse = cc_calculate_mse(original, palette, quantized, 1);
    /* MSE = (255^2 + 255^2 + 255^2) / 3 = 65025 */
    ASSERT_NEAR(mse, 65025.0, 1.0);
    
    double psnr = cc_calculate_psnr(mse);
    /* PSNR = 10 * log10(255^2 / 65025) = 0 */
    ASSERT_NEAR(psnr, 0.0, 0.1);
}

TEST(simd_detection) {
    SimdLevel level = detect_simd();
    
    /* Should detect at least scalar */
    ASSERT_GE(level, CC_SCALAR);
    ASSERT_LE(level, CC_NEON);
    
    /* On x86, should detect SSE at minimum on modern CPUs */
#if defined(CC_X86)
    printf("\n    SIMD detected: %s ", 
           level == CC_AVX512 ? "AVX-512" :
           level == CC_AVX2 ? "AVX2" :
           level == CC_SSE ? "SSE" : "Scalar");
#endif
}

TEST(coherent_cache) {
    ChromaCrusherQuantizer q;
    ColorRGB palette[CC_PALETTE_SIZE];
    
    /* Simple palette */
    for (int i = 0; i < 256; ++i) {
        palette[i].r = (uint8_t)i;
        palette[i].g = 0;
        palette[i].b = 0;
    }
    
    cc_initialize(&q, palette);
    
    /* Quantize same color multiple times - should use cache */
    ColorRGB c = {128, 0, 0};
    
    uint8_t idx1 = cc_quantize(&q, &c);
    size_t cache1 = q.last_match_idx;
    
    uint8_t idx2 = cc_quantize(&q, &c);
    size_t cache2 = q.last_match_idx;
    
    ASSERT_EQ(idx1, idx2);
    ASSERT_EQ(cache1, cache2);  /* Cache should be consistent */
}

TEST(temporal_coherence) {
    ChromaCrusherQuantizer q;
    ColorRGB palette[CC_PALETTE_SIZE];
    
    /* Simple palette */
    for (int i = 0; i < 256; ++i) {
        palette[i].r = (uint8_t)i;
        palette[i].g = (uint8_t)i;
        palette[i].b = (uint8_t)i;
    }
    
    cc_initialize(&q, palette);
    
    /* Create similar frames */
    ColorRGB frame1[100];
    ColorRGB frame2[100];
    uint8_t prev_indices[100];
    uint8_t output[100];
    
    for (int i = 0; i < 100; ++i) {
        frame1[i] = (ColorRGB){128, 128, 128};
        frame2[i] = (ColorRGB){130, 130, 130};  /* Slight change */
    }
    
    cc_quantize_batch(&q, frame1, prev_indices, 100);
    
    /* Use temporal coherence */
    cc_quantize_batch_with_hints(&q, frame2, output, prev_indices, frame1, 100, 10);
    
    /* Most pixels should be reused */
    int reused = 0;
    for (int i = 0; i < 100; ++i) {
        if (output[i] == prev_indices[i]) reused++;
    }
    
    ASSERT_GT(reused, 50);  /* More than half should be reused */
}

TEST(dynamic_hist_shift) {
    /* Test that different target colors use appropriate histogram shifts */
    ColorRGB image[1000];
    for (int i = 0; i < 1000; ++i) {
        image[i].r = (uint8_t)(rand() % 256);
        image[i].g = (uint8_t)(rand() % 256);
        image[i].b = (uint8_t)(rand() % 256);
    }
    
    ColorRGB palette[256];
    
    /* Small palette - should use finer bins */
    int ret = cc_generate_palette_median_cut(image, 1000, palette, 16);
    ASSERT_EQ(ret, 0);
    
    /* Large palette - should use coarser bins */
    ret = cc_generate_palette_median_cut(image, 1000, palette, 256);
    ASSERT_EQ(ret, 0);
}

#if CC_ENABLE_DITHER
TEST(dither_basic) {
    ChromaCrusherQuantizer q;
    ColorRGB palette[CC_PALETTE_SIZE];
    
    /* 2-color palette for clear dithering effect */
    palette[0] = (ColorRGB){0, 0, 0};
    palette[1] = (ColorRGB){255, 255, 255};
    for (int i = 2; i < CC_PALETTE_SIZE; ++i) {
        palette[i] = (ColorRGB){0, 0, 0};
    }
    
    cc_initialize(&q, palette);
    
    /* Create gray image */
    ColorRGB image[100];
    uint8_t output[100];
    
    for (int i = 0; i < 100; ++i) {
        image[i] = (ColorRGB){128, 128, 128};
    }
    
    cc_quantize_dither(&q, image, output, 10, 10);
    
    /* Verify output is valid */
    for (int i = 0; i < 100; ++i) {
        ASSERT_LT(output[i], CC_PALETTE_SIZE);
    }
}

TEST(dither_null) {
    ChromaCrusherQuantizer q;
    ColorRGB palette[CC_PALETTE_SIZE] = {{0}};
    ColorRGB image[100];
    uint8_t output[100];
    
    cc_initialize(&q, palette);
    
    /* NULL quantizer should return silently */
    cc_quantize_dither(NULL, image, output, 10, 10);
    
    /* NULL image should return silently */
    cc_quantize_dither(&q, NULL, output, 10, 10);
    
    /* NULL output should return silently */
    cc_quantize_dither(&q, image, NULL, 10, 10);
    
    /* Invalid dimensions should return silently */
    cc_quantize_dither(&q, image, output, 0, 10);
    cc_quantize_dither(&q, image, output, 10, 0);
}
#endif

TEST(color_conversions) {
    /* Test RGB to YCbCr conversion */
    ColorRGB rgb = {255, 128, 0};
    float y, cb, cr;
    
    ColorRGB_to_ycbcr(&rgb, &y, &cb, &cr);
    
    /* Y should be in [0, 1] */
    ASSERT_GE(y, 0.0f);
    ASSERT_LE(y, 1.0f);
    
    /* Cb, Cr should be in [-0.5, 0.5] */
    ASSERT_GE(cb, -0.5f);
    ASSERT_LE(cb, 0.5f);
    ASSERT_GE(cr, -0.5f);
    ASSERT_LE(cr, 0.5f);
}

#if CC_USE_OKLAB
TEST(oklab_conversion) {
    /* Test RGB to Oklab conversion */
    ColorRGB rgb = {128, 128, 128};
    ColorOklab oklab;
    
    ColorRGB_to_oklab(&rgb, &oklab);
    
    /* L should be in reasonable range */
    ASSERT_GE(oklab.L, 0.0f);
    ASSERT_LE(oklab.L, 1.0f);
}

TEST(oklab_distance) {
    ColorOklab a = {0.5f, 0.0f, 0.0f};
    ColorOklab b = {0.5f, 0.0f, 0.0f};
    ColorOklab c = {0.0f, 0.5f, 0.0f};
    
    float dist_same = oklab_distance_sq(&a, &b);
    float dist_diff = oklab_distance_sq(&a, &c);
    
    ASSERT_EQ(dist_same, 0.0f);
    ASSERT_GT(dist_diff, 0.0f);
}
#endif

TEST(morton_code) {
    /* Test Morton code generation */
    ColorRGB c1 = {0, 0, 0};
    ColorRGB c2 = {255, 255, 255};
    ColorRGB c3 = {128, 128, 128};
    
    uint32_t m1 = ColorRGB_morton_code(&c1);
    uint32_t m2 = ColorRGB_morton_code(&c2);
    uint32_t m3 = ColorRGB_morton_code(&c3);
    
    ASSERT_EQ(m1, 0);
    ASSERT_GT(m2, m1);
    ASSERT_GT(m3, m1);
    ASSERT_LT(m3, m2);
}

TEST(edge_cases) {
    /* Single pixel image */
    ColorRGB image[1] = {{128, 128, 128}};
    ColorRGB palette[16];
    
    int ret = cc_generate_palette_median_cut(image, 1, palette, 16);
    ASSERT_EQ(ret, 0);
    
    /* All same color */
    ColorRGB same[100];
    for (int i = 0; i < 100; ++i) {
        same[i] = (ColorRGB){50, 100, 150};
    }
    
    ret = cc_generate_palette_median_cut(same, 100, palette, 16);
    ASSERT_EQ(ret, 0);
}

/* ============================================================================
 * Main
 * ============================================================================ */

int main(int argc, char** argv) {
    (void)argc; (void)argv;
    
    /* Seed random for deterministic tests */
    srand(42);
    
    printf("=== ChromaCrusher Test Suite ===\n\n");
    
    /* Run all tests */
    RUN_TEST(initialization);
    RUN_TEST(initialization_null);
    RUN_TEST(quantize_basic);
    RUN_TEST(quantize_null);
    RUN_TEST(palette_median_cut_basic);
    RUN_TEST(palette_median_cut_null);
    RUN_TEST(palette_kmeans_basic);
    RUN_TEST(palette_kmeans_convergence);
    RUN_TEST(quantize_batch);
    RUN_TEST(mse_calculation);
    RUN_TEST(mse_with_error);
    RUN_TEST(simd_detection);
    RUN_TEST(coherent_cache);
    RUN_TEST(temporal_coherence);
    RUN_TEST(dynamic_hist_shift);
#if CC_ENABLE_DITHER
    RUN_TEST(dither_basic);
    RUN_TEST(dither_null);
#endif
    RUN_TEST(color_conversions);
#if CC_USE_OKLAB
    RUN_TEST(oklab_conversion);
    RUN_TEST(oklab_distance);
#endif
    RUN_TEST(morton_code);
    RUN_TEST(edge_cases);
    
    /* Summary */
    printf("\n=== Test Summary ===\n");
    printf("Tests run:    %d\n", tests_run);
    printf("Tests passed: %d\n", tests_passed);
    printf("Tests failed: %d\n", tests_failed);
    
    if (tests_failed > 0) {
        printf("\nSOME TESTS FAILED\n");
        return 1;
    }
    
    printf("\nALL TESTS PASSED\n");
    return 0;
}
