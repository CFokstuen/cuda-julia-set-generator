/**
 * @file    julia_utils.c
 * @author  Carl Fokstuen (220124191)
 * @course  COSC530 - Parallel and Distributed Computing
 * @assign  Assessment 4 - Julia Sets in CUDA
 * @date    August 22, 2024
 *
 * @brief   This file contains the utility functions for the Julia set.
 * @details This file implements 1. parameter validation, 2. CUDA device
 *          management, 3. memory estimation, and 4. mathematical helper
 *          functions for the Julia set.
 */

#include "utils.h"
#include "bmpfile.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>

/* =====================================================================
 * MATHEMATICAL AND MEMORY CONSTANTS
 * =====================================================================
 */

// Memory allocation for the overhead percentage for pitched CUDA memory
#define MEMORY_OVERHEAD_PERCENT 20

// The CUDA's runtime memory overhead in megabytes for both context and drivers
#define CUDA_RUNTIME_OVERHEAD_MB 64

// The colour wheel's segment size in degrees for the HSV-style gradients
#define COLOR_WHEEL_DEGREES 60.0

/**
 * The Julia set magnitude threshold for connectivity warnings.
 */
#define WARNING_MAGNITUDE_THRESHOLD 2.0

/* =====================================================================
 * PARAMETER MANAGEMENT FUNCTIONS
 * =====================================================================
 */

/**
 * This initialises the parameter's structure with validated defaults.
 */
void init_default_parameters(julia_params_t *params)
{
    if (!params) return;

    // Image dimensions - high resolution
    params->width = 1920;
    params->height = 1080;

    // The Julia set's constant from the julia.c file - creates a connected set
    params->x0 = DEFAULT_X0;
    params->y0 = DEFAULT_Y0;

    // View parameters for centering and scaling the fractal
    params->xcenter = DEFAULT_XCENTER;
    params->ycenter = DEFAULT_YCENTER;
    params->resolution = DEFAULT_RESOLUTION;

    // Iteration parameters for the escape time algorithm
    params->max_iter = DEFAULT_MAX_ITER;
    params->max_bound = DEFAULT_MAX_BOUND;

    // The default output filename with descriptive name
    strcpy(params->filename, DEFAULT_FILENAME);
}

/**
 * Validates the image dimensions against hardware and any practicable limits
 */
static julia_error_t validate_dimensions(const julia_params_t *params)
{
    // Validates the width within acceptable boundaries
    if (params->width < MIN_DIMENSION || params->width > MAX_DIMENSION) {
        fprintf(stderr, "Error: Width %d is outside a valid range [%d, %d]\n",
                params->width, MIN_DIMENSION, MAX_DIMENSION);
        return JULIA_ERROR_INVALID_PARAMS;
    }

    // Validates the height within acceptable boundaries
    if (params->height < MIN_DIMENSION || params->height > MAX_DIMENSION) {
        fprintf(stderr, "Error: Height %d is outside a valid range [%d, %d]\n",
                params->height, MIN_DIMENSION, MAX_DIMENSION);
        return JULIA_ERROR_INVALID_PARAMS;
    }

    /* Validate CUDA grid size constraints */
    if (!dimensions_within_cuda_limits(params->width, params->height)) {
        fprintf(stderr, "Error: Image dimension is too large for CUDA grid\n");
        fprintf(stderr, "Maximum supported: ~%d x %d pixels\n",
                MAX_BLOCKS_PER_DIM * BLOCK_SIZE, MAX_BLOCKS_PER_DIM
                                   * BLOCK_SIZE);
        return JULIA_ERROR_INVALID_PARAMS;
    }

    return JULIA_SUCCESS;
}

/**
 * Validates the Julia set's constants
 */
static julia_error_t validate_julia_constants(const julia_params_t *params)
{
    // Calculates the magnitude of the Julia constant
    double magnitude = sqrt(params->x0 * params->x0 + params->y0 * params->y0);

    if (magnitude > WARNING_MAGNITUDE_THRESHOLD) {
        printf("Warning: Julia constant magnitude %.3f > %.1f may produce a "
                "disconnected set\n",
               magnitude, WARNING_MAGNITUDE_THRESHOLD);
        printf("Consider values with |c| < 2 for any connected Julia sets\n");
        printf("Current c = %.6f + %.6fi (magnitude = %.6f)\n",
               params->x0, params->y0, magnitude);
    }

    return JULIA_SUCCESS;
}

/**
 * Validates the iteration parameters for stability and performance.
 */
static julia_error_t validate_iteration_params(const julia_params_t *params)
{
    // Validates the iteration count for performance
    if (params->max_iter < MIN_ITERATIONS || params->max_iter > MAX_ITERATIONS)
    {
        fprintf(stderr, "Error: Iterations %d outside valid range [%d, %d]\n",
                params->max_iter, MIN_ITERATIONS, MAX_ITERATIONS);
        return JULIA_ERROR_INVALID_PARAMS;
    }

    // Validates the escape radius for correctness
    if (params->max_bound < MIN_BOUND || params->max_bound > MAX_BOUND)
    {
        fprintf(stderr, "Error: The escape radius %.1f is outside valid range "
                        "[%.1f, %.1f]\n",
                params->max_bound, MIN_BOUND, MAX_BOUND);
        return JULIA_ERROR_INVALID_PARAMS;
    }

    // Validates the resolution's parameter for coords transformation
    if (params->resolution <= 0.0) {
        fprintf(stderr, "Error: Resolution must be positive (got %.1f)\n",
                params->resolution);
        return JULIA_ERROR_INVALID_PARAMS;
    }

    return JULIA_SUCCESS;
}

/**
 * Comprehensive parameter validation with error logging.
 */
julia_error_t validate_parameters(const julia_params_t *params)
{
    julia_error_t result;

    // A safety check for any null pointer inputs
    if (!params) {
        fprintf(stderr, "Error: NULL parameter structure\n");
        return JULIA_ERROR_INVALID_PARAMS;
    }

    // Stage 1: Validates the image dimensions
    result = validate_dimensions(params);
    if (result != JULIA_SUCCESS) return result;

    // Stage 2: Analyses the Julia set's properties
    result = validate_julia_constants(params);
    if (result != JULIA_SUCCESS) return result;

    // Stage 3: Validates any computational parameters
    result = validate_iteration_params(params);
    if (result != JULIA_SUCCESS) return result;

    // Stage 4: Checks the output file spec
    if (strlen(params->filename) == 0) {
        fprintf(stderr, "Error: Empty output filename\n");
        return JULIA_ERROR_INVALID_PARAMS;
    }

    return JULIA_SUCCESS;
}

/* =====================================================================
 * CUDA UTILITY FUNCTIONS
 * =====================================================================
 */

/**
 * CUDA device validation and capability assessment.
 */
julia_error_t check_cuda_device(void)
{
    int device_count = 0;
    cudaError_t error;

    // Queries the CUDAs runtime for any available devices
    error = cudaGetDeviceCount(&device_count);
    if (error != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(error));
        fprintf(stderr, "This may indicate:\n");
        fprintf(stderr, "  - CUDA drivers not installed\n");
        fprintf(stderr, "  - NVIDIA GPU not present\n");
        fprintf(stderr, "  - CUDA runtime not properly configured\n");
        return JULIA_ERROR_CUDA_ERROR;
    }

    if (device_count == 0) {
        fprintf(stderr, "No CUDA-capable devices found\n");
        fprintf(stderr, "This program requires an NVIDIA GPU with CUDA "
                        "support\n");
        fprintf(stderr, "Please verify:\n");
        fprintf(stderr, "  - NVIDIA GPU is properly installed\n");
        fprintf(stderr, "  - CUDA drivers are up to date\n");
        fprintf(stderr, "  - GPU is not being used exclusively by another "
                        "process\n");
        return JULIA_ERROR_CUDA_ERROR;
    }

    // Analyses the default device's capabilities
    struct cudaDeviceProp prop;
    error = cudaGetDeviceProperties(&prop, 0);
    if (error != cudaSuccess) {
        fprintf(stderr, "Failed to get device properties: %s\n",
                cudaGetErrorString(error));
        return JULIA_ERROR_CUDA_ERROR;
    }

    // Validates the minimum compute capability
    if (prop.major < 2) {
        fprintf(stderr, "GPU compute capability %d.%d too old (need >= 2.0)\n",
                prop.major, prop.minor);
        fprintf(stderr, "Julia set computation requires:\n");
        fprintf(stderr, "  - Double precision floating point support\n");
        fprintf(stderr, "  - Advanced memory management features\n");
        fprintf(stderr, "Please use a newer NVIDIA GPU (Fermi architecture or "
                        "later)\n");
        return JULIA_ERROR_CUDA_ERROR;
    }

    return JULIA_SUCCESS;
}

/**
 * Calculates the optimal CUDA grid configuration
 */
julia_error_t calculate_grid_dimensions(int width, int height,
                                       int *grid_x, int *grid_y)
{
    if (!grid_x || !grid_y) {
        return JULIA_ERROR_INVALID_PARAMS;
    }

    // Calculates the grid's dimensions
    *grid_x = (width + BLOCK_SIZE - 1) / BLOCK_SIZE;
    *grid_y = (height + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Validates against the CUDAs hardware limitations
    if (*grid_x > MAX_BLOCKS_PER_DIM || *grid_y > MAX_BLOCKS_PER_DIM) {
        fprintf(stderr, "Grid dimensions (%d, %d) exceed CUDA limits "
                        "(%d, %d)\n",
                *grid_x, *grid_y, MAX_BLOCKS_PER_DIM, MAX_BLOCKS_PER_DIM);
        fprintf(stderr, "Consider:\n");
        fprintf(stderr, "  - Reducing image size\n");
        fprintf(stderr, "  - Using grid-stride kernels for large images\n");
        fprintf(stderr, "  - Upgrading to newer GPU with larger grid limits\n");
        return JULIA_ERROR_INVALID_PARAMS;
    }

    return JULIA_SUCCESS;
}

/**
 * Estimates the GPUs memory requirements
 */
size_t estimate_gpu_memory_usage(int width, int height)
{
    size_t pixel_count = calculate_pixel_count(width, height);
    size_t pixel_memory = pixel_count * sizeof(rgb_pixel_t);

    /* Account for pitched memory alignment overhead */
    size_t pitched_overhead = pixel_memory / (100 / MEMORY_OVERHEAD_PERCENT);

    /* Add CUDA runtime and context overhead */
    size_t cuda_overhead = CUDA_RUNTIME_OVERHEAD_MB * 1024 * 1024;

    /* Total memory estimate with safety margin */
    return pixel_memory + pitched_overhead + cuda_overhead;
}

/* =====================================================================
 * COLOUR AND MATHEMATICAL FUNCTIONS
 * =====================================================================
 */

/**
 * The host implementation of the HSV-style colour gradient computation.
 */
void ground_color_mix_host(double *color, double x, double min, double max)
{
    // Calculates the interpolation slopes for linear colour transitions
    double pos_slope = (max - min) / COLOR_WHEEL_DEGREES;
    double neg_slope = (min - max) / COLOR_WHEEL_DEGREES;

    // The colour wheel segments - original GroundColorMix logic from julia.c
    if (x < 60.0) {
        color[0] = max;                              // Red - maximum
        color[1] = pos_slope * x + min;              // Green - increasing
        color[2] = min;                              // Blue - minimum
    }
    else if (x < 120.0) {
        color[0] = neg_slope * x + 2.0 * max + min;  // Red - decreasing
        color[1] = max;                              // Green - maximum
        color[2] = min;                              // Blue - minimum
    }
    else if (x < 180.0) {
        color[0] = min;                              // Red - minimum
        color[1] = max;                              // Green - maximum
        color[2] = pos_slope * x - 2.0 * max + min;  // Blue - increasing
    }
    else if (x < 240.0) {
        color[0] = min;                              // Red - minimum
        color[1] = neg_slope * x + 4.0 * max + min;  // Green - decreasing
        color[2] = max;                              // Blue - maximum
    }
    else if (x < 300.0) {
        color[0] = pos_slope * x - 4.0 * max + min;  // Red - increasing
        color[1] = min;                              // Green - minimum
        color[2] = max;                              // Blue - maximum
    }
    else {
        color[0] = max;                              // Red - maximum
        color[1] = min;                              // Green - minimum
        color[2] = neg_slope * x + 6.0 * max;        // Blue  decreasing
    }
}

/**
 * Converts the escape iteration count to the colour's gradient position
 */
double iterations_to_color_value(int iterations, int max_iterations)
{
    // The original colour calculation from julia.c - inverted
    return COLOUR_MAX - (((double)iterations / (double)max_iterations)
                      * GRADIENT_COLOUR_MAX);
}

/* =====================================================================
 * MEMORY MANAGEMENT AND ERROR HANDLING
 * =====================================================================
 */

/**
 * Safe memory allocation with error reporting
 */
void* safe_malloc(size_t size, const char *description)
{
    void *ptr = malloc(size);
    if (!ptr) {
        fprintf(stderr, "Failed to allocate %zu bytes for "
                        "%s\n", size, description);
        fprintf(stderr, "This may indicate:\n");
        fprintf(stderr, "  - Insufficient system memory\n");
        fprintf(stderr, "  - Memory fragmentation\n");
        fprintf(stderr, "  - Image size too large for available RAM\n");
    }
    return ptr;
}

/**
 * Converts Julia's error codes to readable strings
 */
const char* julia_error_string(julia_error_t error)
{
    switch (error) {
        case JULIA_SUCCESS:
            return "Success";
        case JULIA_ERROR_INVALID_PARAMS:
            return "Invalid parameters - check image dimensions and Julia "
                    "constants";
        case JULIA_ERROR_MEMORY_ALLOC:
            return "Memory allocation failed - reduce image size or free "
                    "system memory";
        case JULIA_ERROR_CUDA_ERROR:
            return "CUDA error - check GPU hardware and driver installation";
        case JULIA_ERROR_FILE_IO:
            return "File I/O error - check output path and disk space";
        case JULIA_ERROR_GPU_INSUFFICIENT:
            return "Insufficient GPU resources - reduce image size or close "
                   "other GPU applications";
        default:
            return "Unknown error - this may indicate a programming issue";
    }
}