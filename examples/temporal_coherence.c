/**
 * @file temporal_coherence.c
 * @brief Example of temporal coherence for video sequences
 * 
 * This example demonstrates:
 *   - Using previous frame hints for faster video quantization
 *   - Motion detection threshold
 *   - Performance gains on similar frames
 */

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <math.h>
#include "../include/ChromaCrusher.h"

/* Simulate a video frame with some motion */
static void generate_frame(ColorRGB* frame, int width, int height, int frame_num, 
                           int motion_x, int motion_y) {
    /* Background gradient */
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int idx = y * width + x;
            frame[idx].r = (uint8_t)((x * 255) / width);
            frame[idx].g = (uint8_t)((y * 255) / height);
            frame[idx].b = 100;
        }
    }
    
    /* Add a moving object (circle) */
    int cx = (width / 4) + motion_x * frame_num;
    int cy = (height / 2) + motion_y * frame_num;
    int radius = 50;
    
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int dx = x - cx;
            int dy = y - cy;
            if (dx*dx + dy*dy < radius*radius) {
                int idx = y * width + x;
                frame[idx].r = 255;
                frame[idx].g = 0;
                frame[idx].b = 0;
            }
        }
    }
}

static double get_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

int main(int argc, char** argv) {
    (void)argc; (void)argv;
    
    printf("=== Temporal Coherence Example ===\n\n");
    
    /* Configuration */
    const int width = 512;
    const int height = 512;
    const int num_frames = 30;
    const int target_colors = 256;
    const int motion_threshold = 30;  /* Pixel difference threshold */
    
    printf("Video: %dx%d, %d frames\n", width, height, num_frames);
    printf("Motion threshold: %d\n\n", motion_threshold);
    
    /* Allocate buffers */
    ColorRGB* frame = (ColorRGB*)malloc(width * height * sizeof(ColorRGB));
    ColorRGB* prev_frame = (ColorRGB*)malloc(width * height * sizeof(ColorRGB));
    uint8_t* quantized = (uint8_t*)malloc(width * height * sizeof(uint8_t));
    uint8_t* prev_quantized = (uint8_t*)malloc(width * height * sizeof(uint8_t));
    
    if (!frame || !prev_frame || !quantized || !prev_quantized) {
        fprintf(stderr, "Memory allocation failed\n");
        return 1;
    }
    
    /* Generate palette from first frame */
    printf("Generating palette...\n");
    generate_frame(frame, width, height, 0, 2, 1);
    
    ColorRGB palette[CC_PALETTE_SIZE];
    cc_generate_palette_median_cut(frame, width * height, palette, target_colors);
    
    ChromaCrusherQuantizer quantizer;
    cc_initialize(&quantizer, palette);
    
    /* Quantize first frame */
    cc_quantize_batch(&quantizer, frame, quantized, width * height);
    
    /* Copy to previous */
    memcpy(prev_frame, frame, width * height * sizeof(ColorRGB));
    memcpy(prev_quantized, quantized, width * height * sizeof(uint8_t));
    
    /* Process remaining frames */
    double total_time_naive = 0.0;
    double total_time_coherent = 0.0;
    int reused_pixels = 0;
    int total_pixels = width * height * (num_frames - 1);
    
    printf("\nProcessing frames...\n");
    printf("Frame | Naive (ms) | Coherent (ms) | Speedup | Reused\n");
    printf("------+------------+---------------+---------+--------\n");
    
    for (int f = 1; f < num_frames; ++f) {
        /* Generate next frame */
        generate_frame(frame, width, height, f, 2, 1);
        
        /* Naive quantization */
        quantizer.last_match_idx = 0;  /* Reset cache */
        double t0 = get_time_ms();
        cc_quantize_batch(&quantizer, frame, quantized, width * height);
        double t1 = get_time_ms();
        double naive_time = t1 - t0;
        total_time_naive += naive_time;
        
        /* Coherent quantization */
        quantizer.last_match_idx = 0;
        t0 = get_time_ms();
        
        int frame_reused = 0;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                int idx = y * width + x;
                
                /* Check if pixel changed */
                int dr = abs((int)frame[idx].r - (int)prev_frame[idx].r);
                int dg = abs((int)frame[idx].g - (int)prev_frame[idx].g);
                int db = abs((int)frame[idx].b - (int)prev_frame[idx].b);
                
                if (dr + dg + db < motion_threshold) {
                    quantized[idx] = prev_quantized[idx];
                    frame_reused++;
                } else {
                    quantized[idx] = cc_quantize(&quantizer, &frame[idx]);
                }
            }
        }
        t1 = get_time_ms();
        double coherent_time = t1 - t0;
        total_time_coherent += coherent_time;
        reused_pixels += frame_reused;
        
        double speedup = naive_time / coherent_time;
        float reuse_pct = 100.0f * frame_reused / (width * height);
        
        printf("  %3d |   %7.3f  |     %7.3f   |  %5.2fx | %5.1f%%\n",
               f, naive_time, coherent_time, speedup, reuse_pct);
        
        /* Copy to previous */
        memcpy(prev_frame, frame, width * height * sizeof(ColorRGB));
        memcpy(prev_quantized, quantized, width * height * sizeof(uint8_t));
    }
    
    /* Summary */
    printf("\n--- Summary ---\n");
    printf("Total naive time:     %.3f ms\n", total_time_naive);
    printf("Total coherent time:  %.3f ms\n", total_time_coherent);
    printf("Overall speedup:      %.2fx\n", total_time_naive / total_time_coherent);
    printf("Pixels reused:        %.1f%%\n", 100.0f * reused_pixels / total_pixels);
    
    /* Cleanup */
    free(frame);
    free(prev_frame);
    free(quantized);
    free(prev_quantized);
    
    printf("\n=== Example completed ===\n");
    return 0;
}
