/**
 * @file julia_utils.h
 * @author [Your Name]
 * @brief Core definitions and utility functions for Julia set CUDA implementation
 * @details Contains parameter structures, constants from original julia.c,
 *          and function prototypes for validation and helper functions.
 *
 *          To compile: make
 *          To run: ./julia_cuda <width> <height> [x0] [y0] [output.bmp]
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

/* Julia set parameters from original julia.c */
#define DEFAULT_RESOLUTION 1000.0       /* Zoom level */
#define DEFAULT_XCENTER 0.0             /* View center X coordinate */
#define DEFAULT_YCENTER 0.0             /* View center Y coordinate */
#define DEFAULT_MAX_ITER 1000           /* Maximum iterations */
#define DEFAULT_MAX_BOUND 10.0          /* Escape radius */
#define DEFAULT_X0 0.285                /* Julia constant real part */
#define DEFAULT_Y0 0.01                 /* Julia constant imaginary part */

/* Color parameters from original julia.c */
#define COLOUR_DEPTH 255                /* Maximum RGB value */
#define COLOUR_MAX 240.0                /* Color gradient maximum */
#define GRADIENT_COLOUR_MAX 230.0       /* Gradient color maximum */

/* File handling */
#define DEFAULT_FILENAME "julia_fractal.bmp"
#define MAX_FILENAME_LENGTH 256

/* CUDA configuration */
#define BLOCK_SIZE 16                   /* CUDA block dimension (16x16) */
#define MAX_BLOCKS_PER_DIM 65535        /* CUDA grid limit */

/* Parameter validation limits */
#define MIN_DIMENSION 64                /* Minimum image dimension */
#define MAX_DIMENSION 8192              /* Maximum image dimension */
#define MIN_ITERATIONS 50               /* Minimum iteration count */
#define MAX_ITERATIONS 5000             /* Maximum iteration count */
#define MIN_BOUND 2.0                   /* Minimum escape radius */
#define MAX_BOUND 100.0                 /* Maximum escape radius */

/* Mathematical constants */
#define JULIA_PI 3.14159265358979323846

/**
 * @brief Julia set computation parameters
 *
 * This structure holds all parameters needed for Julia set generation,
 * supporting arbitrary image dimensions as required by assignment.
 */
typedef struct {
    /* Image dimensions (user-specified) */
    int width;                          /* Image width in pixels */
    int height;                         /* Image height in pixels */

    /* Julia set parameters */
    double x0, y0;                      /* Julia constant c = x0 + iy0 */

    /* View parameters */
    double xcenter, ycenter;            /* View center coordinates */
    double resolution;                  /* Zoom level (higher = more zoomed) */

    /* Iteration parameters */
    int max_iter;                       /* Maximum iterations before escape */
    double max_bound;                   /* Escape radius threshold */

    /* Output configuration */
    char filename[MAX_FILENAME_LENGTH]; /* Output BMP filename */
} julia_params_t;

/**
 * @brief Error codes for Julia set operations
 */
typedef enum {
    JULIA_SUCCESS = 0,                  /* Operation successful */
    JULIA_ERROR_INVALID_PARAMS = 1,    /* Invalid input parameters */
    JULIA_ERROR_MEMORY_ALLOC = 2,      /* Memory allocation failed */
    JULIA_ERROR_CUDA_ERROR = 3,        /* CUDA operation failed */
    JULIA_ERROR_FILE_IO = 4,           /* File I/O error */
    JULIA_ERROR_GPU_INSUFFICIENT = 5    /* Insufficient GPU resources */
} julia_error_t;

/* === Parameter Handling Functions === */

/**
 * @brief Initialize parameter structure with default values
 * @param params Pointer to parameter structure to initialize
 */
void init_default_parameters(julia_params_t *params);

/**
 * @brief Validate all input parameters for correctness
 * @param params Pointer to parameter structure to validate
 * @return JULIA_SUCCESS if valid, error code otherwise
 */
julia_error_t validate_parameters(const julia_params_t *params);

/**
 * @brief Print parameter values for user verification
 * @param params Pointer to parameter structure to display
 */
void print_parameters(const julia_params_t *params);

/**
 * @brief Parse command line arguments into parameter structure
 * @param argc Number of command line arguments
 * @param argv Array of command line argument strings
 * @param params Pointer to parameter structure to populate
 * @return JULIA_SUCCESS if parsed successfully, error code otherwise
 */
julia_error_t parse_command_line(int argc, char **argv, julia_params_t *params);

/**
 * @brief Display usage information to user
 * @param program_name Name of the executable (argv[0])
 */
void print_usage(const char *program_name);

/* === CUDA Utility Functions === */

/**
 * @brief Check CUDA device availability and capabilities
 * @return JULIA_SUCCESS if suitable device found, error code otherwise
 */
julia_error_t check_cuda_device(void);

/**
 * @brief Calculate optimal CUDA grid dimensions for image size
 * @param width Image width in pixels
 * @param height Image height in pixels
 * @param grid_x Pointer to store calculated grid X dimension
 * @param grid_y Pointer to store calculated grid Y dimension
 * @return JULIA_SUCCESS if calculations successful, error code otherwise
 */
julia_error_t calculate_grid_dimensions(int width, int height,
                                       int *grid_x, int *grid_y);

/**
 * @brief Estimate GPU memory requirements for given image size
 * @param width Image width in pixels
 * @param height Image height in pixels
 * @return Estimated memory requirement in bytes
 */
size_t estimate_gpu_memory_usage(int width, int height);

/**
 * @brief Print CUDA device information for diagnostics
 */
void print_cuda_device_info(void);

/* === Color and Mathematical Utilities === */

/**
 * @brief Original color mixing function from julia.c (host version)
 * @param color Output RGB color array (3 elements)
 * @param x Color gradient position (0-360)
 * @param min Minimum RGB value
 * @param max Maximum RGB value
 *
 * Note: This is the CPU version. CUDA device version is in julia_kernel.cu
 */
void ground_color_mix_host(double *color, double x, double min, double max);

/**
 * @brief Convert iteration count to color gradient value
 * @param iterations Number of iterations before escape
 * @param max_iterations Maximum possible iterations
 * @return Color gradient value for use with ground_color_mix
 */
double iterations_to_color_value(int iterations, int max_iterations);

/* === Memory Management Helpers === */

/**
 * @brief Safely allocate host memory with error checking
 * @param size Number of bytes to allocate
 * @param description Description for error messages
 * @return Pointer to allocated memory, or NULL on failure
 */
void* safe_malloc(size_t size, const char *description);

/**
 * @brief Convert Julia error code to human-readable string
 * @param error Error code to convert
 * @return Pointer to error description string
 */
const char* julia_error_string(julia_error_t error);

/* === Inline Helper Functions === */

/**
 * @brief Check if image dimensions are within CUDA grid limits
 * @param width Image width
 * @param height Image height
 * @return 1 if within limits, 0 otherwise
 */
static inline int dimensions_within_cuda_limits(int width, int height)
{
    int grid_x = (width + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int grid_y = (height + BLOCK_SIZE - 1) / BLOCK_SIZE;
    return (grid_x <= MAX_BLOCKS_PER_DIM && grid_y <= MAX_BLOCKS_PER_DIM);
}

/**
 * @brief Calculate total number of pixels for memory calculations
 * @param width Image width
 * @param height Image height
 * @return Total pixel count
 */
static inline size_t calculate_pixel_count(int width, int height)
{
    return (size_t)width * (size_t)height;
}

#ifdef __cplusplus
}
#endif

#endif /* UTILS_H */