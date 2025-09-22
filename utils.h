/**
 * @file    utils.h
 * @author  Carl Fokstuen (220124191)
 * @course  COSC530 - Parallel and Distributed Computing
 * @assign  Assessment 4 - Julia Sets in CUDA
 * @date    August 22, 2024
 *
 * @brief   The program's core definitions and utility functions for the Julia
 *          set computations.
 * @details This header file provides the interface for the Julia set fractal
 *          generation, which includes parameter structures, mathematical
 *          constants from the provided julia.c file, CUDA config parameters,
 *          and function prototypes for both validation and computation.
 */

#ifndef UTILS_H
#define UTILS_H

#ifdef __cplusplus
extern "C" {
#endif

#include "bmpfile.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =====================================================================
 * CONSTANTS FROM THE JULIA.C FILE
 * =====================================================================
 */

/**
 * Fractal zoom level and the coordinate scaling factor.
 */
#define DEFAULT_RESOLUTION 1000.0

/**
 *  The default view, center X coordinate, in the complex plane.
 */
#define DEFAULT_XCENTER 0.0

/**
 * The default view, center Y coordinate, in the complex plane.
 */
#define DEFAULT_YCENTER 0.0

/**
 * The maximum iteration count for the escape time.
 */
#define DEFAULT_MAX_ITER 1000

/**
 * The escape radius threshold for the divergence detection.
 */
#define DEFAULT_MAX_BOUND 10.0

/**
 * The Julia set's constant for the real component.
 */
#define DEFAULT_X0 0.285

/**
 * The Julia set's constant for the imaginary component.
 */
#define DEFAULT_Y0 0.01

/* =====================================================================
 * COLOUR SYSTEM CONSTANTS
 * =====================================================================
 */

/**
 * The maximum RGB colour component value for 8-bit.
 */
#define COLOUR_DEPTH 255

/**
 * The colour gradient's maximum position on the HSV colour wheel.
 */
#define COLOUR_MAX 240.0

/**
 * The color gradient's range for escape time mapping.
 */
#define GRADIENT_COLOUR_MAX 230.0

/* =====================================================================
 * FILE SYSTEM CONFIGURATION
 * =====================================================================
 */

// The output's filename for generated fractal images.
#define DEFAULT_FILENAME "julia_fractal.bmp"

/**
 * The maximum length for filename outputs.
 */
#define MAX_FILENAME_LENGTH 256

/* =====================================================================
 * CUDA GPU CONFIGURATION PARAMETERS
 * =====================================================================
 */

/**
 * CUDA's thread block dimension which creates 16×16 = 256 thread blocks.
 */
#define BLOCK_SIZE 16

/**
 * Maximum CUDA grid dimensions for compatibility with older GPUs.
 */
#define MAX_BLOCKS_PER_DIM 65535

/* =====================================================================
 * PARAMETER VALIDATION CONSTRAINTS
 * =====================================================================
 */

/**
 * A minimum image dimension for any  meaningful fractal visualisations.
 */
#define MIN_DIMENSION 64

/**
 * A maximum image dimension which is limited by GPU memory and performance.
 */
#define MAX_DIMENSION 8192

/**
 * A minimum iteration count for basic colour gradient resolutions.
 */
#define MIN_ITERATIONS 50

/**
 * The maximum iteration count.
 */
#define MAX_ITERATIONS 5000

/**
 * The minimum escape radius.
 */
#define MIN_BOUND 2.0

/**
 * The maximum escape radius.
 */
#define MAX_BOUND 100.0

/* =====================================================================
 * MATHEMATICAL CONSTANTS
 * =====================================================================
 */

/**
 * @brief High-precision PI constant for mathematical computations
 * @details Used in coordinate transformations and trigonometric functions
 *          where standard library constants may not be available or sufficiently precise.
 */
#define JULIA_PI 3.14159265358979323846

/* =====================================================================
 * DATA STRUCTURES
 * =====================================================================
 */

/**
 * The Julia set computation parameter structure
 */
typedef struct {

    /**
     * The image's width in pixels.
     */
    int width;
    /**
     * The image's height in pixels.
     */
    int height;

    /**
     * The real (real) component of the Julia constant.
     */
    double x0;
    /**
     * The imaginary (imag) component of Julia constant.
     */
    double y0;

    /**
     * Views the center `X` coordinate within the complex plane.
     */
    double xcenter;
    /**
     * Views the center `Y` coordinate within the complex plane.
     */
    double ycenter;
    /**
     * The zoom level and coordinate scaling factor.
     */
    double resolution;

    int max_iter;
    /**
     * The maximum iterations before declaring a convergence.
     */
    double max_bound;

    /**
     * Outputs the bitmap (BMP) filename with a path.
     */
    char filename[MAX_FILENAME_LENGTH];
} julia_params_t;

/**
 * An error code system for the Julia set.
 */
typedef enum {
    /**
     * The operation has sucessfully completed without errors.
     */
    JULIA_SUCCESS = 0,
    /**
     * If invalid input parameters are detected during validation.
     */
    JULIA_ERROR_INVALID_PARAMS = 1,
    /**
     * If memory allocation fails (host/device).
     */
    JULIA_ERROR_MEMORY_ALLOC = 2,
    /**
     * If CUDA operation fails (driver/hardware/API errors).
     */
    JULIA_ERROR_CUDA_ERROR = 3,
    /**
     * If file I/O operation fails (read/write/permissions).
     */
    JULIA_ERROR_FILE_IO = 4,
    /**
     * If insufficient GPU resources for the requested operation.
     */
    JULIA_ERROR_GPU_INSUFFICIENT = 5
} julia_error_t;

/* =====================================================================
 * PARAMETER MANAGEMENT FUNCTION PROTOTYPES
 * =====================================================================
 */

/**
 * Initialises the parameter's structure with validated defaults.
 */
void init_default_parameters(julia_params_t *params);

/**
 * Validates parameters with mathematical constraints.
 */
julia_error_t validate_parameters(const julia_params_t *params);

/**
 * Displays a formatted parameter summary to the user.
 */
void print_parameters(const julia_params_t *params);

/**
 * Parses command line arguments.
 */
julia_error_t parse_command_line(int argc, char **argv, julia_params_t *params);


/* =====================================================================
 * CUDA UTILITY FUNCTION PROTOTYPES
 * =====================================================================
 */

/**
 * A CUDA device validation.
 */
julia_error_t check_cuda_device(void);

/**
 * Calculates the CUDA grid configuration.
 */
julia_error_t calculate_grid_dimensions(int width, int height,
                                       int *grid_x, int *grid_y);

/**
 * Estimates the GPUs memory requirements
 */
size_t estimate_gpu_memory_usage(int width, int height);

/**
 * Displays CUDA device information.
 */
void print_cuda_device_info(void);

/* =====================================================================
 * COLOR AND MATHEMATICAL UTILITY PROTOTYPES
 * =====================================================================
 */

 /**
  * HSV-style colour gradient computations.
  */
 void ground_color_mix_host(double *color, double x, double min, double max);

/**
 * Converts the escape iteration count to a colour gradient position
 */
double iterations_to_color_value(int iterations, int max_iterations);

/* =====================================================================
 * MEMORY MANAGEMENT AND ERROR HANDLING PROTOTYPES
 * =====================================================================
 */

/**
 * Memory allocation with error logging.
 */
void* safe_malloc(size_t size, const char *description);

/**
 * This converts Julia error codes to strings.
 */
const char* julia_error_string(julia_error_t error);

/* =====================================================================
 * OPTIMISED INLINE UTILITY FUNCTIONS
 * =====================================================================
 */

/**
 * Validation relating to image dimensions against the CUDA grid constraints.
 */
static inline int dimensions_within_cuda_limits(int width, int height)
{
    int grid_x = (width + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int grid_y = (height + BLOCK_SIZE - 1) / BLOCK_SIZE;
    return (grid_x <= MAX_BLOCKS_PER_DIM && grid_y <= MAX_BLOCKS_PER_DIM);
}

/**
 * The calculation of total pixel counts.
 */
static inline size_t calculate_pixel_count(int width, int height)
{
    return (size_t)width * (size_t)height;
}

#ifdef __cplusplus
}
#endif

#endif /* UTILS_H */