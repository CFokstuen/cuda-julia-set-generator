/**
 * @file julia_cuda.cu
 * @author [Your Name]
 * @brief Main program for CUDA-accelerated Julia set generation
 * @details Generates Julia set fractals using GPU acceleration with
 *          user-specified arbitrary dimensions and parameters.
 *
 *          Compile: make
 *          Usage: ./julia_cuda <width> <height> [x0] [y0] [output.bmp]
 *          Example: ./julia_cuda 1920 1080 0.285 0.01 my_julia.bmp
 */

#include "kernel.h"
#include "utils.h"
#include "bmpfile.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

/* Global pointers for cleanup on error */
static bmpfile_t *g_bmp = NULL;
static rgb_pixel_t *g_host_pixels = NULL;
static rgb_pixel_t *g_device_pixels = NULL;

/* CUDA error checking macro */
#define CUDA_CHECK(call) \
    do { \
        cudaError_t cuda_err = call; \
        if (cuda_err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(cuda_err)); \
            cleanup_resources(); \
            exit(JULIA_ERROR_CUDA_ERROR); \
        } \
    } while(0)

/**
 * @brief Clean up all allocated resources
 * @details Safely frees GPU memory, host memory, and BMP structures
 */
void cleanup_resources(void)
{
    if (g_device_pixels) {
        cudaFree(g_device_pixels);
        g_device_pixels = NULL;
    }
    if (g_host_pixels) {
        free(g_host_pixels);
        g_host_pixels = NULL;
    }
    if (g_bmp) {
        bmp_destroy(g_bmp);
        g_bmp = NULL;
    }
}

/**
 * @brief Parse command line arguments into parameter structure
 * @param argc Number of command line arguments
 * @param argv Array of command line strings
 * @param params Output parameter structure
 * @return JULIA_SUCCESS if parsed successfully, error code otherwise
 */
julia_error_t parse_arguments(int argc, char **argv, julia_params_t *params)
{
    /* Initialize with defaults */
    init_default_parameters(params);

    /* Check minimum required arguments */
    if (argc < 3) {
        print_usage(argv[0]);
        return JULIA_ERROR_INVALID_PARAMS;
    }

    /* Parse required width and height */
    params->width = atoi(argv[1]);
    params->height = atoi(argv[2]);

    /* Validate basic dimensions */
    if (params->width <= 0 || params->height <= 0) {
        fprintf(stderr, "Error: Width and height must be positive integers\n");
        return JULIA_ERROR_INVALID_PARAMS;
    }

    /* Parse optional Julia set parameters */
    if (argc > 3) {
        params->x0 = atof(argv[3]);
    }
    if (argc > 4) {
        params->y0 = atof(argv[4]);
    }

    /* Parse optional output filename */
    if (argc > 5) {
        strncpy(params->filename, argv[5], MAX_FILENAME_LENGTH - 1);
        params->filename[MAX_FILENAME_LENGTH - 1] = '\0';
    }

    /* Validate all parameters */
    return validate_parameters(params);
}

/**
 * @brief Allocate CUDA memory with optimal configuration
 * @param params Julia set parameters
 * @param pitch Output pitched memory width in bytes
 * @return JULIA_SUCCESS if successful, error code otherwise
 */
julia_error_t allocate_cuda_memory(const julia_params_t *params, size_t *pitch)
{
    size_t pixel_count = calculate_pixel_count(params->width, params->height);
    size_t host_memory_size = pixel_count * sizeof(rgb_pixel_t);

    /* Check memory requirements */
    size_t estimated_gpu_memory = estimate_gpu_memory_usage(params->width,
                                                           params->height);

    printf("Estimated GPU memory usage: %.1f MB\n",
           estimated_gpu_memory / (1024.0 * 1024.0));

    /* Allocate host memory */
    g_host_pixels = (rgb_pixel_t*)safe_malloc(host_memory_size,
                                             "host pixel array");
    if (!g_host_pixels) {
        return JULIA_ERROR_MEMORY_ALLOC;
    }

    /* Allocate device memory with pitch for optimal 2D access */
    CUDA_CHECK(cudaMallocPitch(&g_device_pixels, pitch,
                               params->width * sizeof(rgb_pixel_t),
                               params->height));

    printf("Allocated GPU memory: pitch=%zu bytes, total=%.1f MB\n",
           *pitch, (*pitch * params->height) / (1024.0 * 1024.0));

    return JULIA_SUCCESS;
}

/**
 * @brief Transfer computed pixels from GPU to host and populate BMP
 * @param params Julia set parameters
 * @param pitch Pitched memory width in bytes
 * @return JULIA_SUCCESS if successful, error code otherwise
 */
julia_error_t transfer_and_populate_bmp(const julia_params_t *params,
                                       size_t pitch)
{
    /* Copy results from device to host */
    CUDA_CHECK(cudaMemcpy2D(
        g_host_pixels, params->width * sizeof(rgb_pixel_t),
        g_device_pixels, pitch,
        params->width * sizeof(rgb_pixel_t), params->height,
        cudaMemcpyDeviceToHost));

    printf("Copying pixels from GPU to BMP structure...\n");

    /* Populate BMP with computed pixels */
    for (int col = 0; col < params->width; col++) {
        for (int row = 0; row < params->height; row++) {
            int index = row * params->width + col;

            if (!bmp_set_pixel(g_bmp, col, row, g_host_pixels[index])) {
                fprintf(stderr, "Failed to set pixel at (%d,%d)\n", col, row);
                return JULIA_ERROR_FILE_IO;
            }
        }
    }

    return JULIA_SUCCESS;
}

/**
 * @brief Main program entry point
 * @param argc Number of command line arguments
 * @param argv Array of command line strings
 * @return Exit code (0 for success, non-zero for error)
 */
int main(int argc, char **argv)
{
    julia_params_t params;
    size_t pitch;
    dim3 grid, block;
    julia_error_t result;

    printf("=== CUDA Julia Set Generator ===\n");

    /* Parse and validate command line arguments */
    result = parse_arguments(argc, argv, &params);
    if (result != JULIA_SUCCESS) {
        fprintf(stderr, "Parameter parsing failed: %s\n",
                julia_error_string(result));
        return result;
    }

    /* Display parameters for user verification */
    print_parameters(&params);

    /* Check CUDA device availability */
    result = check_cuda_device();
    if (result != JULIA_SUCCESS) {
        fprintf(stderr, "CUDA device check failed: %s\n",
                julia_error_string(result));
        return result;
    }

    /* Print CUDA device information */
    print_cuda_device_info();

    /* Create BMP file structure */
    printf("Creating BMP structure (%dx%d, 32-bit)...\n",
           params.width, params.height);

    g_bmp = bmp_create(params.width, params.height, 32);
    if (!g_bmp) {
        fprintf(stderr, "Failed to create BMP structure\n");
        return JULIA_ERROR_MEMORY_ALLOC;
    }

    /* Allocate CUDA memory */
    printf("Allocating GPU memory...\n");
    result = allocate_cuda_memory(&params, &pitch);
    if (result != JULIA_SUCCESS) {
        fprintf(stderr, "CUDA memory allocation failed: %s\n",
                julia_error_string(result));
        cleanup_resources();
        return result;
    }

    /* Calculate kernel launch configuration */
    result = calculate_launch_config(params.width, params.height, &grid, &block);
    if (result != JULIA_SUCCESS) {
        fprintf(stderr, "Launch configuration failed: %s\n",
                julia_error_string(result));
        cleanup_resources();
        return result;
    }

    printf("CUDA kernel configuration:\n");
    printf("  Grid:  %dx%d blocks\n", grid.x, grid.y);
    printf("  Block: %dx%d threads\n", block.x, block.y);
    printf("  Total threads: %d\n", grid.x * grid.y * block.x * block.y);

    /* Launch Julia set computation kernel */
    printf("Launching Julia set computation on GPU...\n");

    result = launch_julia_kernel(g_device_pixels, &params, pitch, 0);
    if (result != JULIA_SUCCESS) {
        fprintf(stderr, "Kernel launch failed: %s\n",
                julia_error_string(result));
        cleanup_resources();
        return result;
    }

    /* Wait for kernel completion and check for errors */
    result = synchronize_and_check_kernel();
    if (result != JULIA_SUCCESS) {
        fprintf(stderr, "Kernel execution failed: %s\n",
                julia_error_string(result));
        cleanup_resources();
        return result;
    }

    printf("GPU computation completed successfully!\n");

    /* Transfer results and populate BMP */
    printf("Transferring results from GPU to host...\n");
    result = transfer_and_populate_bmp(&params, pitch);
    if (result != JULIA_SUCCESS) {
        fprintf(stderr, "Data transfer failed: %s\n",
                julia_error_string(result));
        cleanup_resources();
        return result;
    }

    /* Save the final image */
    printf("Saving Julia set to '%s'...\n", params.filename);
    if (!bmp_save(g_bmp, params.filename)) {
        fprintf(stderr, "Failed to save BMP file: %s\n", params.filename);
        cleanup_resources();
        return JULIA_ERROR_FILE_IO;
    }

    /* Success! */
    printf("\n=== Generation Complete ===\n");
    printf("Julia set saved successfully!\n");
    printf("Image: %s (%dx%d pixels)\n",
           params.filename, params.width, params.height);
    printf("Julia constant: c = %.6f + %.6fi\n", params.x0, params.y0);
    printf("Iterations: %d\n", params.max_iter);

    /* Clean up and exit */
    cleanup_resources();
    return JULIA_SUCCESS;
}