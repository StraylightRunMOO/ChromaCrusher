/**
 * @file cpp_example.cpp
 * @brief Modern C++ example using the C++ wrapper
 * 
 * This example demonstrates:
 *   - RAII quantizer management
 *   - STL container integration
 *   - Exception handling
 *   - One-shot quantization API
 */

#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <iomanip>
#include "../include/ChromaCrusher.hpp"

using namespace cc;
using namespace std::chrono;

/* Generate a test image */
std::vector<RGB> generate_gradient(int width, int height) {
    std::vector<RGB> image;
    image.reserve(width * height);
    
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            RGB pixel;
            pixel.r = static_cast<uint8_t>((x * 255) / width);
            pixel.g = static_cast<uint8_t>((y * 255) / height);
            pixel.b = static_cast<uint8_t>(128 + 64 * std::sin(x * 0.1) * std::cos(y * 0.1));
            image.push_back(pixel);
        }
    }
    
    return image;
}

/* Generate noisy image */
std::vector<RGB> generate_noise(int width, int height, int seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 255);
    
    std::vector<RGB> image;
    image.reserve(width * height);
    
    for (int i = 0; i < width * height; ++i) {
        image.push_back(RGB{
            static_cast<uint8_t>(dist(rng)),
            static_cast<uint8_t>(dist(rng)),
            static_cast<uint8_t>(dist(rng))
        });
    }
    
    return image;
}

int main(int argc, char** argv) {
    (void)argc; (void)argv;
    
    std::cout << "=== ChromaCrusher C++ Example ===" << std::endl << std::endl;
    
    try {
        /* Configuration */
        const int width = 1024;
        const int height = 1024;
        const size_t target_colors = 256;
        
        std::cout << "Image size: " << width << "x" << height << " (" 
                  << (width * height) << " pixels)" << std::endl;
        std::cout << "Target palette: " << target_colors << " colors" << std::endl << std::endl;
        
        /* ========== Example 1: Basic Usage ========== */
        std::cout << "--- Example 1: Basic Quantization ---" << std::endl;
        
        /* Generate test image */
        auto image = generate_gradient(width, height);
        
        /* Generate palette from image */
        auto t0 = high_resolution_clock::now();
        Palette palette = Palette::from_image(image, target_colors);
        auto t1 = high_resolution_clock::now();
        
        auto palette_ms = duration<double, std::milli>(t1 - t0).count();
        std::cout << "Palette generated in " << std::fixed << std::setprecision(3) 
                  << palette_ms << " ms" << std::endl;
        
        /* Create quantizer */
        Quantizer quantizer(palette);
        
        std::cout << "SIMD level: ";
        switch (quantizer.simd_level()) {
            case CC_AVX512: std::cout << "AVX-512"; break;
            case CC_AVX2:   std::cout << "AVX2"; break;
            case CC_SSE:    std::cout << "SSE"; break;
            case CC_NEON:   std::cout << "NEON"; break;
            default:         std::cout << "Scalar"; break;
        }
        std::cout << std::endl;
        
        /* Quantize */
        t0 = high_resolution_clock::now();
        auto quantized = quantizer.quantize(image);
        t1 = high_resolution_clock::now();
        
        auto quantize_ms = duration<double, std::milli>(t1 - t0).count();
        double mpps = (width * height) / quantize_ms / 1000.0;
        std::cout << "Quantized in " << quantize_ms << " ms (" 
                  << std::setprecision(2) << mpps << " MP/s)" << std::endl;
        
        /* Calculate quality */
        auto metrics = ImageMetrics::compute(image, palette, quantized);
        std::cout << "MSE: " << metrics.mse << ", PSNR: " << metrics.psnr << " dB" << std::endl;
        
        /* ========== Example 2: Image Quantization ========== */
        std::cout << std::endl << "--- Example 2: Image Quantization ---" << std::endl;
        
        t0 = high_resolution_clock::now();
        QuantizedImage qimg = quantizer.quantize_image(image, width, height);
        t1 = high_resolution_clock::now();
        
        auto img_ms = duration<double, std::milli>(t1 - t0).count();
        std::cout << "Image quantized in " << img_ms << " ms" << std::endl;
        std::cout << "Output dimensions: " << qimg.width() << "x" << qimg.height() << std::endl;
        
        /* Convert back to RGB */
        t0 = high_resolution_clock::now();
        auto reconstructed = qimg.to_rgb(palette);
        t1 = high_resolution_clock::now();
        
        std::cout << "Reconstructed in " << duration<double, std::milli>(t1 - t0).count() 
                  << " ms" << std::endl;
        
        /* ========== Example 3: Dithered Quantization ========== */
#if CC_ENABLE_DITHER
        std::cout << std::endl << "--- Example 3: Dithered Quantization ---" << std::endl;
        
        t0 = high_resolution_clock::now();
        QuantizedImage qimg_dither = quantizer.quantize_image_dithered(image, width, height);
        t1 = high_resolution_clock::now();
        
        auto dither_ms = duration<double, std::milli>(t1 - t0).count();
        std::cout << "Dithered in " << dither_ms << " ms" << std::endl;
        
        auto recon_dither = qimg_dither.to_rgb(palette);
        auto metrics_dither = ImageMetrics::compute(image, recon_dither);
        std::cout << "Dithered MSE: " << metrics_dither.mse 
                  << ", PSNR: " << metrics_dither.psnr << " dB" << std::endl;
#endif
        
        /* ========== Example 4: One-shot API ========== */
        std::cout << std::endl << "--- Example 4: One-shot API ---" << std::endl;
        
        t0 = high_resolution_clock::now();
        auto qimg_oneshot = quantize_image(image, width, height, target_colors, false);
        t1 = high_resolution_clock::now();
        
        auto oneshot_ms = duration<double, std::milli>(t1 - t0).count();
        std::cout << "One-shot quantization in " << oneshot_ms << " ms" << std::endl;
        
        /* ========== Example 5: K-Means Palette ========== */
        std::cout << std::endl << "--- Example 5: K-Means Palette ---" << std::endl;
        
        PaletteOptions km_options;
        km_options.algorithm = PaletteAlgorithm::KMeans;
        km_options.max_iterations = 50;
        
        t0 = high_resolution_clock::now();
        Palette km_palette = Palette::from_image(image, target_colors, km_options);
        t1 = high_resolution_clock::now();
        
        auto km_ms = duration<double, std::milli>(t1 - t0).count();
        std::cout << "K-means palette in " << km_ms << " ms" << std::endl;
        
        Quantizer km_quantizer(km_palette);
        auto km_quantized = km_quantizer.quantize(image);
        auto km_metrics = ImageMetrics::compute(image, km_palette, km_quantized);
        std::cout << "K-means MSE: " << km_metrics.mse 
                  << ", PSNR: " << km_metrics.psnr << " dB" << std::endl;
        
        /* ========== Example 6: Palette Iteration ========== */
        std::cout << std::endl << "--- Example 6: Palette Iteration ---" << std::endl;
        
        std::cout << "First 8 palette colors:" << std::endl;
        int count = 0;
        for (const auto& color : palette) {
            if (count >= 8) break;
            std::cout << "  [" << count << "] RGB(" 
                      << (int)color.r << ", " << (int)color.g << ", " << (int)color.b 
                      << ")" << std::endl;
            ++count;
        }
        
        /* ========== Example 7: Error Handling ========== */
        std::cout << std::endl << "--- Example 7: Error Handling ---" << std::endl;
        
        try {
            Quantizer bad_quantizer;  /* Not initialized */
            RGB pixel{128, 128, 128};
            bad_quantizer.quantize(pixel);  /* Should throw */
        } catch (const NotInitializedError& e) {
            std::cout << "Caught expected error: " << e.what() << std::endl;
        }
        
        try {
            Palette empty_palette;
            Quantizer bad_quantizer(empty_palette);  /* Empty palette */
        } catch (const InvalidPaletteError& e) {
            std::cout << "Caught expected error: " << e.what() << std::endl;
        }
        
        /* ========== Performance Summary ========== */
        std::cout << std::endl << "--- Performance Summary ---" << std::endl;
        std::cout << "Palette generation (median-cut): " << palette_ms << " ms" << std::endl;
        std::cout << "Quantization: " << quantize_ms << " ms (" << mpps << " MP/s)" << std::endl;
        std::cout << "K-means palette: " << km_ms << " ms" << std::endl;
#if CC_ENABLE_DITHER
        std::cout << "Dithering overhead: " << (dither_ms - quantize_ms) << " ms" << std::endl;
#endif
        
        std::cout << std::endl << "=== Example completed successfully ===" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
