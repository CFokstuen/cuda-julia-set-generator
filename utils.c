/**
 * @file julia_utils.c
 * @author [Your Name]
 * @brief Implementation of utility functions for Julia set CUDA program
 * @details Contains parameter validation, CUDA setup, memory management,
 *          and helper functions for robust Julia set generation.
 */

#include "utils.h"
#include "bmpfile.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>

/* === Parameter Management Functions === */

/**
 * @brief Initialize parameter structure with default values from julia.c
 * @param params Pointer to parameter structure to initialize
 */
void init_default_parameters(julia_params_t *params)
{
    if (!params) return;

    /* Image dimensions - will be overridden by command line */
    params->width = 1920;
    params->height = 1080;

    /* Julia set parameters from original julia.c */
    params->x0 = DEFAULT_X0;                /* 0.285 */
    params->y0 = DEFAULT_Y0;                /* 0.01 */

    /* View parameters from original julia.c */
    params->xcenter = DEFAULT_XCENTER;      /* 0.0 */
    params->ycenter = DEFAULT_YCENTER;      /* 0.0 */
    params->resolution = DEFAULT_RESOLUTION; /* 1000.0 */

    /* Iteration parameters from original julia.c */
    params->max_iter = DEFAULT_MAX_ITER;    /* 1000 */
    params->max_bound = DEFAULT_MAX_BOUND;  /* 10.0 */

    /* Output file */
    strcpy(params->filename, DEFAULT_FILENAME);
}

/**
 * @brief Validate all input parameters for correctness
 * @param params Pointer to parameter structure to validate
 * @return JULIA_SUCCESS if valid, error code otherwise
 */
julia_error_t validate_parameters(const julia_params_t *params)
{
    if (!params) {
        fprintf(stderr, "Error: NULL parameter structure\n");
        return JULIA_ERROR_INVALID_PARAMS;
    }

    /* Validate image dimensions */
    if (params->width < MIN_DIMENSION || params->width > MAX_DIMENSION) {
        fprintf(stderr, "Error: Width %d outside valid range [%d, %d]\n",
                params->width, MIN_DIMENSION, MAX_DIMENSION);
        return JULIA_ERROR_INVALID_PARAMS;
    }

    if (params->height < MIN_DIMENSION || params->height > MAX_DIMENSION) {
        fprintf(stderr, "Error: Height %d outside valid range [%d, %d]\n",
                params->height, MIN_DIMENSION, MAX_DIMENSION);
        return JULIA_ERROR_INVALID_PARAMS;
    }

    /* Check CUDA grid limits */
    if (!dimensions_within_cuda_limits(params->width, params->height)) {
        fprintf(stderr, "Error: Image dimensions too large for CUDA grid\n");
        fprintf(stderr, "Maximum supported: ~%d x %d pixels\n",
                MAX_BLOCKS_PER_DIM * BLOCK_SIZE, MAX_BLOCKS_PER_DIM * BLOCK_SIZE);
        return JULIA_ERROR_INVALID_PARAMS;
    }

    /* Validate iteration parameters */
    if (params->max_iter < MIN_ITERATIONS || params->max_iter > MAX_ITERATIONS) {
        fprintf(stderr, "Error: Iterations %d outside valid range [%d, %d]\n",
                params->max_iter, MIN_ITERATIONS, MAX_ITERATIONS);
        return JULIA_ERROR_INVALID_PARAMS;
    }

    if (params->max_bound < MIN_BOUND || params->max_bound > MAX_BOUND) {
        fprintf(stderr, "Error: Escape radius %.1f outside valid range [%.1f, %.1f]\n",
                params->max_bound, MIN_BOUND, MAX_BOUND);
        return JULIA_ERROR_INVALID_PARAMS;
    }

    /* Validate resolution */
    if (params->resolution <= 0.0) {
        fprintf(stderr, "Error: Resolution must be positive (got %.1f)\n",
                params->resolution);
        return JULIA_ERROR_INVALID_PARAMS;
    }

    /* Check filename validity */
    if (strlen(params->filename) == 0) {
        fprintf(stderr, "Error: Empty output filename\n");
        return JULIA_ERROR_INVALID_PARAMS;
    }

    /* Warn about potentially uninteresting Julia set parameters */
    double magnitude = sqrt(params->x0 * params->x0 + params->y0 * params->y0);
    if (magnitude > 2.0) {
        printf("Warning: Julia constant magnitude %.3f > 2.0 may produce disconnected set\n",
               magnitude);
        printf("Consider values with |c| < 2 for connected Julia sets\n");
    }

    return JULIA_SUCCESS;
}

/**
 * @brief Print parameter values for user verification
 * @param params Pointer to parameter structure to display
 */
void print_parameters(const julia_params_t *params)
{
    if (!params) return;

    printf("\n=== Julia Set Configuration ===\n");
    printf("Image dimensions:   %d x %d pixels\n", params->width, params->height);
    printf("Total pixels:       %zu\n", calculate_pixel_count(params->width, params->height));
    printf("Julia constant:     c = %.6f + %.6fi\n", params->x0, params->y0);
    printf("View center:        (%.3f, %.3f)\n", params->xcenter, params->ycenter);
    printf("Resolution/zoom:    %.1f\n", params->resolution);
    printf("Max iterations:     %d\n", params->max_iter);
    printf("Escape radius:      %.1f\n", params->max_bound);
    printf("Output filename:    %s\n", params->filename);

    /* Calculate and display derived information */
    double c_magnitude = sqrt(params->x0 * params->x0 + params->y0 * params->y0);
    printf("Julia |c| magnitude: %.6f\n", c_magnitude);

    printf("===============================\n\n");
}

/**
 * @brief Display usage information to user
 * @param program_name Name of the executable (argv[0])
 */
void print_usage(const char *program_name)
{
    printf("CUDA Julia Set Generator\n");
    printf("========================\n\n");
    printf("Usage: %s <width> <height> [x0] [y0] [output.bmp]\n\n", program_name);
    printf("Required arguments:\n");
    printf("  width     Image width in pixels (%d to %d)\n", MIN_DIMENSION, MAX_DIMENSION);
    printf("  height    Image height in pixels (%d to %d)\n", MIN_DIMENSION, MAX_DIMENSION);
    printf("\nOptional arguments:\n");
    printf("  x0        Real part of Julia constant (default: %.6f)\n", DEFAULT_X0);
    printf("  y0        Imaginary part of Julia constant (default: %.6f)\n", DEFAULT_Y0);
    printf("  output.bmp Output filename (default: %s)\n", DEFAULT_FILENAME);
    printf("\nExamples:\n");
    printf("  %s 1920 1080                    # Classic Julia set\n", program_name);
    printf("  %s 800 600 0.285 0.01          # Small classic Julia set\n", program_name);
    printf("  %s 1024 768 -0.75 0.11 dragon.bmp # Dragon-like Julia set\n", program_name);
    printf("  %s 2048 1536 -0.8 0.156        # High resolution\n", program_name);
    printf("\nNote: This program requires a CUDA-capable GPU\n");
}

/* === CUDA Utility Functions === */

/**
 * @brief Check CUDA device availability and capabilities
 * @return JULIA_SUCCESS if suitable device found, error code otherwise
 */
julia_error_t check_cuda_device(void)
{
    int device_count = 0;
    cudaError_t error;

    /* Get number of CUDA devices */
    error = cudaGetDeviceCount(&device_count);
    if (error != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(error));
        return JULIA_ERROR_CUDA_ERROR;
    }

    if (device_count == 0) {
        fprintf(stderr, "No CUDA-capable devices found\n");
        fprintf(stderr, "This program requires an NVIDIA GPU with CUDA support\n");
        return JULIA_ERROR_CUDA_ERROR;
    }

    /* Get properties of the default device */
    struct cudaDeviceProp prop;
    error = cudaGetDeviceProperties(&prop, 0);
    if (error != cudaSuccess) {
        fprintf(stderr, "Failed to get device properties: %s\n",
                cudaGetErrorString(error));
        return JULIA_ERROR_CUDA_ERROR;
    }

    /* Check minimum compute capability */
    if (prop.major < 2) {
        fprintf(stderr, "GPU compute capability %d.%d too old (need >= 2.0)\n",
                prop.major, prop.minor);
        return JULIA_ERROR_CUDA_ERROR;
    }

    printf("CUDA device found: %s (compute %d.%d)\n",
           prop.name, prop.major, prop.minor);

    return JULIA_SUCCESS;
}

/**
 * @brief Calculate optimal CUDA launch configuration for image size
 * @param width Image width
 * @param height Image height
 * @param grid_x Pointer to store calculated grid X dimension
 * @param grid_y Pointer to store calculated grid Y dimension
 * @return JULIA_SUCCESS if calculations successful, error code otherwise
 */
julia_error_t calculate_grid_dimensions(int width, int height,
                                       int *grid_x, int *grid_y)
{
    if (!grid_x || !grid_y) {
        return JULIA_ERROR_INVALID_PARAMS;
    }

    /* Calculate grid dimensions to cover entire image */
    *grid_x = (width + BLOCK_SIZE - 1) / BLOCK_SIZE;
    *grid_y = (height + BLOCK_SIZE - 1) / BLOCK_SIZE;

    /* Check CUDA limits */
    if (*grid_x > MAX_BLOCKS_PER_DIM || *grid_y > MAX_BLOCKS_PER_DIM) {
        fprintf(stderr, "Grid dimensions (%d, %d) exceed CUDA limits (%d, %d)\n",
                *grid_x, *grid_y, MAX_BLOCKS_PER_DIM, MAX_BLOCKS_PER_DIM);
        return JULIA_ERROR_INVALID_PARAMS;
    }

    return JULIA_SUCCESS;
}

/**
 * @brief Estimate GPU memory requirements for given image size
 * @param width Image width in pixels
 * @param height Image height in pixels
 * @return Estimated memory requirement in bytes
 */
size_t estimate_gpu_memory_usage(int width, int height)
{
    size_t pixel_count = calculate_pixel_count(width, height);
    size_t pixel_memory = pixel_count * sizeof(rgb_pixel_t);

    /* Add overhead for pitched memory alignment (typically 10-20% extra) */
    size_t pitched_overhead = pixel_memory / 5;  /* 20% overhead estimate */

    /* Add CUDA runtime overhead */
    size_t cuda_overhead = 64 * 1024 * 1024;  /* 64MB estimate */

    return pixel_memory + pitched_overhead + cuda_overhead;
}

/**
 * @brief Print detailed CUDA device information
 */
void print_cuda_device_info(void)
{
    int device_count = 0;
    cudaGetDeviceCount(&device_count);

    if (device_count == 0) {
        printf("No CUDA devices available\n");
        return;
    }

    struct cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    printf("=== CUDA Device Information ===\n");
    printf("Device name:        %s\n", prop.name);
    printf("Compute capability: %d.%d\n", prop.major, prop.minor);
    printf("Global memory:      %.1f MB\n", prop.totalGlobalMem / (1024.0 * 1024.0));
    printf("Shared memory/block: %.1f KB\n", prop.sharedMemPerBlock / 1024.0);
    printf("Multiprocessors:    %d\n", prop.multiProcessorCount);
    printf("Max threads/block:  %d\n", prop.maxThreadsPerBlock);
    printf("Max block dims:     %d x %d x %d\n",
           prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
    printf("Max grid dims:      %d x %d x %d\n",
           prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);
    printf("Memory clock:       %.1f MHz\n", prop.memoryClockRate / 1000.0);
    printf("Memory bus width:   %d bits\n", prop.memoryBusWidth);
    printf("==============================\n\n");
}

/* === Color and Mathematical Functions === */

/**
 * @brief Host version of color gradient function from julia.c
 * @param color Output RGB color array (3 elements)
 * @param x Color gradient position (0-360)
 * @param min Minimum RGB value
 * @param max Maximum RGB value
 */
void ground_color_mix_host(double *color, double x, double min, double max)
{
    /* Original GroundColorMix function from julia.c */
    double pos_slope = (max - min) / 60.0;
    double neg_slope = (min - max) / 60.0;

    if (x < 60.0) {
        color[0] = max;
        color[1] = pos_slope * x + min;
        color[2] = min;
    }
    else if (x < 120.0) {
        color[0] = neg_slope * x + 2.0 * max + min;
        color[1] = max;
        color[2] = min;
    }
    else if (x < 180.0) {
        color[0] = min;
        color[1] = max;
        color[2] = pos_slope * x - 2.0 * max + min;
    }
    else if (x < 240.0) {
        color[0] = min;
        color[1] = neg_slope * x + 4.0 * max + min;
        color[2] = max;
    }
    else if (x < 300.0) {
        color[0] = pos_slope * x - 4.0 * max + min;
        color[1] = min;
        color[2] = max;
    }
    else {
        color[0] = max;
        color[1] = min;
        color[2] = neg_slope * x + 6.0 * max;
    }
}

/**
 * @brief Convert iteration count to color gradient value
 * @param iterations Number of iterations before escape
 * @param max_iterations Maximum possible iterations
 * @return Color gradient value for use with ground_color_mix
 */
double iterations_to_color_value(int iterations, int max_iterations)
{
    /* Original color calculation from julia.c */
    return COLOUR_MAX - (((double)iterations / (double)max_iterations) * GRADIENT_COLOUR_MAX);
}

/* === Memory Management and Error Handling === */

/**
 * @brief Safely allocate host memory with error checking
 * @param size Number of bytes to allocate
 * @param description Description for error messages
 * @return Pointer to allocated memory, or NULL on failure
 */
void* safe_malloc(size_t size, const char *description)
{
    void *ptr = malloc(size);
    if (!ptr) {
        fprintf(stderr, "Failed to allocate %zu bytes for %s\n", size, description);
    }
    return ptr;
}

/**
 * @brief Convert Julia error code to human-readable string
 * @param error Error code to convert
 * @return Pointer to error description string
 */
const char* julia_error_string(julia_error_t error)
{
    switch (error) {
        case JULIA_SUCCESS:
            return "Success";
        case JULIA_ERROR_INVALID_PARAMS:
            return "Invalid parameters";
        case JULIA_ERROR_MEMORY_ALLOC:
            return "Memory allocation failed";
        case JULIA_ERROR_CUDA_ERROR:
            return "CUDA error";
        case JULIA_ERROR_FILE_IO:
            return "File I/O error";
        case JULIA_ERROR_GPU_INSUFFICIENT:
            return "Insufficient GPU resources";
        default:
            return "Unknown error";
    }
}