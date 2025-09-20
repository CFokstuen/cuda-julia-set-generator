/**
 * @file julia_kernel.h
 * @author [Your Name]
 * @brief CUDA kernel function declarations for Julia set computation
 * @details Contains device function prototypes, CUDA-specific constants,
 *          and kernel launch interfaces for parallel Julia set generation.
 *
 *          The kernels implement the Julia set algorithm from the original
 *          julia.c file using CUDA for GPU acceleration.
 */

#ifndef KERNEL_H
#define KERNEL_H

/* CUDA includes */
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

/* Project includes */
#include "utils.h"
#include "bmpfile.h"

/* CUDA kernel configuration constants */
#define THREADS_PER_BLOCK_X 16          /* Block X dimension */
#define THREADS_PER_BLOCK_Y 16          /* Block Y dimension */
#define SHARED_MEMORY_SIZE (THREADS_PER_BLOCK_X * THREADS_PER_BLOCK_Y)

/* Device constants for mathematical operations */
#define DEVICE_PI 3.14159265358979323846

/* === Primary CUDA Kernel === */

/**
 * @brief Main CUDA kernel for Julia set computation
 * @param pixels Output pixel array allocated on GPU with cudaMallocPitch
 * @param width Image width in pixels
 * @param height Image height in pixels
 * @param pitch Pitched memory width in pixels (not bytes)
 * @param x0 Real part of Julia set constant c
 * @param y0 Imaginary part of Julia set constant c
 *
 * @details This kernel parallelizes the Julia set computation across GPU threads.
 *          Each thread computes one pixel using the algorithm from julia.c:
 *          - Map pixel coordinates to complex plane
 *          - Iterate: z_{n+1} = z_n^2 + c where c = (x0, y0)
 *          - Convert iteration count to color
 *          - Store result using pitched memory for optimal access
 */
__global__ void julia_compute_kernel(rgb_pixel_t *pixels,
                                   int width, int height,
                                   size_t pitch,
                                   double x0, double y0);

/* === Device Utility Functions === */

/**
 * @brief Device function for color gradient computation (from julia.c)
 * @param color Output RGB color array (3 elements: R, G, B)
 * @param x Color gradient position (0-360 degrees)
 * @param min Minimum RGB channel value
 * @param max Maximum RGB channel value
 *
 * @details This is the GPU version of the GroundColorMix function from
 *          the original julia.c file, adapted for CUDA device execution.
 */
__device__ void ground_color_mix_device(double *color, double x,
                                       double min, double max);

/**
 * @brief Device function to map pixel coordinates to complex plane
 * @param pixel_x Pixel X coordinate (0 to width-1)
 * @param pixel_y Pixel Y coordinate (0 to height-1)
 * @param width Total image width
 * @param height Total image height
 * @param real_part Output: real part of complex number
 * @param imag_part Output: imaginary part of complex number
 *
 * @details Implements the coordinate mapping logic from julia.c:
 *          - Apply offset to center the view
 *          - Scale by resolution for zoom control
 *          - Add view center coordinates
 */
__device__ void pixel_to_complex_coords(int pixel_x, int pixel_y,
                                       int width, int height,
                                       double *real_part, double *imag_part);

/**
 * @brief Device function to compute Julia set iterations
 * @param real_start Real part of starting point (pixel coordinate)
 * @param imag_start Imaginary part of starting point (pixel coordinate)
 * @param c_real Real part of Julia constant (x0)
 * @param c_imag Imaginary part of Julia constant (y0)
 * @return Number of iterations before escape (0 to MAX_ITER)
 *
 * @details Implements the core Julia set algorithm from julia.c:
 *          z_0 = pixel coordinate (varies per pixel)
 *          c = (c_real, c_imag) constant for entire image
 *          z_{n+1} = z_n^2 + c
 *          Continue until |z_n| > MAX_BOUND or iterations exceed MAX_ITER
 */
__device__ int compute_julia_iterations(double real_start, double imag_start,
                                       double c_real, double c_imag);

/**
 * @brief Device function to convert iteration count to color value
 * @param iterations Number of iterations before escape
 * @param max_iterations Maximum possible iteration count
 * @return Color gradient value for use with ground_color_mix_device
 *
 * @details Implements the color calculation from julia.c:
 *          x_col = COLOUR_MAX - ((iterations/max_iterations) * GRADIENT_COLOUR_MAX)
 */
__device__ double iterations_to_color_gradient(int iterations, int max_iterations);

/* === Advanced Kernel Variants (Optional Optimizations) === */

/**
 * @brief Optimized kernel using shared memory for block-level optimization
 * @param pixels Output pixel array
 * @param width Image width
 * @param height Image height
 * @param pitch Pitched memory width
 * @param x0 Julia constant real part
 * @param y0 Julia constant imaginary part
 *
 * @details Uses shared memory to optimize memory access patterns within
 *          thread blocks, reducing global memory bandwidth requirements.
 */
__global__ void julia_compute_kernel_shared(rgb_pixel_t *pixels,
                                           int width, int height,
                                           size_t pitch,
                                           double x0, double y0);

/**
 * @brief High-precision kernel using double precision throughout
 * @param pixels Output pixel array
 * @param width Image width
 * @param height Image height
 * @param pitch Pitched memory width
 * @param x0 Julia constant real part (double precision)
 * @param y0 Julia constant imaginary part (double precision)
 * @param max_iter Maximum iterations (may be higher than default)
 *
 * @details Provides higher precision computation for detailed zoom levels
 *          or when exploring fine fractal structures.
 */
__global__ void julia_compute_kernel_high_precision(rgb_pixel_t *pixels,
                                                   int width, int height,
                                                   size_t pitch,
                                                   double x0, double y0,
                                                   int max_iter);

/* === Host-Side Kernel Launch Helpers === */

/**
 * @brief Calculate optimal CUDA launch configuration for image size
 * @param width Image width
 * @param height Image height
 * @param grid Output: calculated grid dimensions
 * @param block Output: calculated block dimensions
 * @return JULIA_SUCCESS if successful, error code otherwise
 */
julia_error_t calculate_launch_config(int width, int height,
                                     dim3 *grid, dim3 *block);

/**
 * @brief Launch Julia set kernel with error checking
 * @param pixels Device pixel array
 * @param params Julia set parameters
 * @param pitch Pitched memory width
 * @param stream CUDA stream for async execution (or 0 for default)
 * @return JULIA_SUCCESS if launched successfully, error code otherwise
 */
julia_error_t launch_julia_kernel(rgb_pixel_t *pixels,
                                 const julia_params_t *params,
                                 size_t pitch,
                                 cudaStream_t stream);

/**
 * @brief Synchronize GPU and check for kernel execution errors
 * @return JULIA_SUCCESS if no errors, error code otherwise
 */
julia_error_t synchronize_and_check_kernel(void);

/* === Device Constants and Inline Functions === */

/**
 * @brief Device constant for maximum iteration bound check
 */
__device__ static const double DEVICE_MAX_BOUND_SQUARED = DEFAULT_MAX_BOUND * DEFAULT_MAX_BOUND;

/**
 * @brief Inline device function to compute complex number magnitude squared
 * @param real Real part of complex number
 * @param imag Imaginary part of complex number
 * @return |z|^2 = real^2 + imag^2
 */
__device__ static inline double complex_magnitude_squared(double real, double imag)
{
    return real * real + imag * imag;
}

/**
 * @brief Inline device function to clamp color values to valid range
 * @param value Input color value
 * @return Clamped value between 0 and 255
 */
__device__ static inline uint8_t clamp_color_value(double value)
{
    if (value < 0.0) return 0;
    if (value > 255.0) return 255;
    return (uint8_t)value;
}

/**
 * @brief Inline device function to check thread bounds
 * @param x Thread X coordinate
 * @param y Thread Y coordinate
 * @param width Image width
 * @param height Image height
 * @return 1 if thread is within image bounds, 0 otherwise
 */
__device__ static inline int thread_in_bounds(int x, int y, int width, int height)
{
    return (x < width && y < height && x >= 0 && y >= 0);
}

/* === Compile-time Configuration === */

/* Enable/disable shared memory optimization */
#ifndef USE_SHARED_MEMORY
#define USE_SHARED_MEMORY 1
#endif

/* Enable/disable double precision mode */
#ifndef USE_DOUBLE_PRECISION
#define USE_DOUBLE_PRECISION 1
#endif

/* Maximum shared memory size per block (device dependent) */
#ifndef MAX_SHARED_MEMORY_PER_BLOCK
#define MAX_SHARED_MEMORY_PER_BLOCK 49152  /* 48KB typical limit */
#endif

#endif /* JULIA_KERNEL_H */