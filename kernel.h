/**
 * @file    kernel.h
 * @author  Carl Fokstuen (220124191)
 * @course  COSC530 - Parallel and Distributed Computing
 * @assign  Assessment 4 - Julia Sets in CUDA
 * @date    August 22, 2024
 *
 * @brief   The CUDA kernel function declarations and GPU optimisation utilities
 * @details This file contains the CUDA kernel's function prototypes, device
 *          constants, and launch utilities for parallel Julia set generations
 *          on the GPU.
 */

#ifndef KERNEL_H
#define KERNEL_H

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include "utils.h"
#include "bmpfile.h"

/* =====================================================================
 * CUDA KERNEL CONFIGURATION
 * =====================================================================
 */

// Optimal thread block `X` dimension for the GPU
#define THREADS_PER_BLOCK_X 16

// Optimal thread block `Y` dimension for the GPU
#define THREADS_PER_BLOCK_Y 16

// The total threads per block calculation
#define SHARED_MEMORY_SIZE (THREADS_PER_BLOCK_X * THREADS_PER_BLOCK_Y)

// The CUDA's grid dimension limit
#define MAX_BLOCKS_PER_DIM 65535

// The PI constant for the GPUs mathematical computations
#define DEVICE_PI 3.14159265358979323846

/* =====================================================================
 * PRIMARY CUDA KERNEL DECLARATIONS
 * =====================================================================
 */

/**
 * The standard grid/stride Julia set computation kernel.
 */
__global__ void compute_kernel_stride(rgb_pixel_t *pixels,
                                     int width, int height,
                                     size_t pitch,
                                     double x0, double y0);

/**
 * The shared memory is an optimised grid/stride Julia set computation kernel.
 */
__global__ void compute_kernel_shared_stride(rgb_pixel_t *pixels,
                                            int width, int height,
                                            size_t pitch,
                                            double x0, double y0);

/* =====================================================================
 * DEVICE UTILITY FUNCTION DECLARATIONS
 * =====================================================================
 */

/**
 * A device's function for the HSV-style colour's gradient computation
 */
__device__ void groundColorMix_device(double *color, double x,
                                       double min, double max);

/**
 *  A device function to transform pixel coordinates into complex plane.
 */
__device__ void transform_pixel_coords(int pixel_x, int pixel_y,
                                       int width, int height,
                                       double *real_comp, double *imag_comp);

/**
 * A device function to implement the Julia set escape time algorithm.
 */
__device__ int julia_escape_time(double real_start, double imag_start,
                                       double c_real, double c_imag);

/**
 * A device function to map escape iterations to colour gradient values.
 */
__device__ double gradient_mapping(int iterations, int max_iterations);

/* =====================================================================
 * HOST-SIDE KERNEL LAUNCH HELPER FUNCTIONS
 * =====================================================================
 */

/**
 * Calculates the optimal CUDA launch config for the image’s dimensions.
 */
julia_error_t calculate_launch_config(int width, int height,
                                     dim3 *grid, dim3 *block);

/**
 * Launches the Julia set's computation kernel.
 */
julia_error_t launch_julia_kernel(rgb_pixel_t *pixels,
                                 const julia_params_t *params,
                                 size_t pitch,
                                 cudaStream_t stream);

/**
 * Synchronises the GPUs execution and then performs error checking.
 */
julia_error_t synchronise_kernel(void);

/* =====================================================================
 * DEVICE CONSTANTS AND INLINE UTILITY FUNCTIONS
 * =====================================================================
 */

/**
 *  The pre-computed device constant for an optimised escape time calculation.
 */
__device__ static const double DEVICE_MAX_BOUND_SQUARED = DEFAULT_MAX_BOUND
                                                        * DEFAULT_MAX_BOUND;

/**
 * A device function for the magnitude squared calculation.
 */
__device__ static inline double complex_magnitude_squared(double real,
                                                          double imag)
{
    return real * real + imag * imag;
}

/**
 * A device function to clamp floating-point colours to valid RGB ranges.
 */
__device__ static inline uint8_t clamp_colour_value(double value)
{
    if (value < 0.0) return 0;
    if (value > 255.0) return 255;
    return (uint8_t)value;
}

/**
 * A device bounds checking for the thread coordinate validation.
 */
__device__ static inline int thread_in_bounds(int x, int y, int width,
                                                            int height)
{
    return (x < width && y < height && x >= 0 && y >= 0);
}

/* =====================================================================
 * COMPILE-TIME CONFIGURATION DIRECTIVES
 * =====================================================================
 */

/**
 * Enable or turn off any shared memory.
 */
#ifndef USE_SHARED_MEMORY
#define USE_SHARED_MEMORY 1
#endif

/**
 * Controls the floating-point precision for computations.
 */
#ifndef USE_DOUBLE_PRECISION
#define USE_DOUBLE_PRECISION 1
#endif

/**
 * The GPUs shared memory limit per thread block.
 */
#ifndef MAX_SHARED_MEMORY_PER_BLOCK
#define MAX_SHARED_MEMORY_PER_BLOCK 49152
#endif

/**
 * Enables for any detailed kernel execution timing.
 */
#ifndef ENABLE_KERNEL_TIMING
#define ENABLE_KERNEL_TIMING 0
#endif

/**
 * Enables the memory’s access debugging and validations.
 */
#ifndef ENABLE_MEMORY_DEBUG
#define ENABLE_MEMORY_DEBUG 0
#endif

/* =====================================================================
 * CONDITIONAL COMPILATION MACROS
 * =====================================================================
 */

/**
 * Kernel selection at compile-time based on shared memory configuration.
 */
#if USE_SHARED_MEMORY
    #define SELECTED_KERNEL compute_kernel_shared_stride
    #define KERNEL_TYPE_STRING "Shared Memory Optimized"
#else
    #define SELECTED_KERNEL compute_kernel_stride
    #define KERNEL_TYPE_STRING "Standard Global Memory"
#endif

/**
 * A compile-time control for mathematical operations
 */
#if USE_DOUBLE_PRECISION
    #define FLOAT_TYPE double
    #define PRECISION_STRING "Double Precision"
#else
    #define FLOAT_TYPE float
    #define PRECISION_STRING "Single Precision"
#endif

#endif /* KERNEL_H */