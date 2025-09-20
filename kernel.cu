/**
 * @file    kernel.cu
 * @author  Carl Fokstuen (220124191)
 * @course  COSC530 - Parallel and Distributed Computing
 * @assign  Assessment 4 - Julia Sets in CUDA
 * @date    22 August 2024
 *
 * @brief    This file is the CUDA kernel implementation of the Julia set
 *           computation for GPU.
 *
 * @details  Attribution: This file implements the Julia set algorithm from the
 *           supplied julia.c file
 *           (
 *           http://turing.une.edu.au/~cosc330/assignments/assignment_04/julia.c
 *           )
 *           using GPU acceleration with shared memory optimisation and
 *           pitched memory.
 */

#include "kernel.h"
#include "utils.h"
#include <math.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

/* === Device Utility Functions === */

/**
 * @brief Device function for color gradient computation (from julia.c)
 * @param color Output RGB color array (3 elements: R, G, B)
 * @param x Color gradient position (0-360 degrees)
 * @param min Minimum RGB channel value
 * @param max Maximum RGB channel value
 */
__device__ void ground_color_mix_device(double *color, double x,
                                       double min, double max)
{
    /* Original GroundColorMix function from julia.c adapted for CUDA */
    double pos_slope = (max - min) / 60.0;
    double neg_slope = (min - max) / 60.0;

    if (x < 60.0) {
        color[0] = max;                      /* Red */
        color[1] = pos_slope * x + min;      /* Green */
        color[2] = min;                      /* Blue */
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
 * @brief Device function to map pixel coordinates to complex plane
 * @param pixel_x Pixel X coordinate (0 to width-1)
 * @param pixel_y Pixel Y coordinate (0 to height-1)
 * @param width Total image width
 * @param height Total image height
 * @param real_part Output: real part of complex number
 * @param imag_part Output: imaginary part of complex number
 */
__device__ void pixel_to_complex_coords(int pixel_x, int pixel_y,
                                       int width, int height,
                                       double *real_part, double *imag_part)
{
    /* Coordinate mapping logic from original julia.c */
    int xoffset = -(width - 1) / 2;
    int yoffset = (height - 1) / 2;

    /* Map to complex plane */
    *real_part = DEFAULT_XCENTER + (xoffset + pixel_x) / DEFAULT_RESOLUTION;
    *imag_part = DEFAULT_YCENTER + (yoffset - pixel_y) / DEFAULT_RESOLUTION;
}

/**
 * @brief Device function to compute Julia set iterations
 * @param real_start Real part of starting point (pixel coordinate)
 * @param imag_start Imaginary part of starting point (pixel coordinate)
 * @param c_real Real part of Julia constant (x0)
 * @param c_imag Imaginary part of Julia constant (y0)
 * @return Number of iterations before escape (0 to MAX_ITER)
 */
__device__ int compute_julia_iterations(double real_start, double imag_start,
                                       double c_real, double c_imag)
{
    /* Julia set algorithm exactly from original julia.c */
    double a = 0.0;
    double b = 0.0;
    double aold = real_start;    /* Start at pixel coordinate (not 0!) */
    double bold = imag_start;    /* Start at pixel coordinate (not 0!) */
    double zmagsqr = 0.0;
    int iter = 0;

    /* Main Julia iteration loop - exactly from julia.c */
    while (iter < DEFAULT_MAX_ITER &&
           zmagsqr <= DEFAULT_MAX_BOUND * DEFAULT_MAX_BOUND) {
        ++iter;

        /* Julia set formula: z_{n+1} = z_n^2 + c */
        /* where c = (c_real, c_imag) is constant for entire image */
        /* and z_0 = (real_start, imag_start) varies per pixel */
        a = (aold * aold) - (bold * bold) + c_real;
        b = 2.0 * aold * bold + c_imag;

        zmagsqr = a * a + b * b;

        aold = a;
        bold = b;
    }

    return iter;
}

/**
 * @brief Device function to convert iteration count to color value
 * @param iterations Number of iterations before escape
 * @param max_iterations Maximum possible iteration count
 * @return Color gradient value for use with ground_color_mix_device
 */
__device__ double iterations_to_color_gradient(int iterations, int max_iterations)
{
    /* Original color calculation from julia.c */
    return COLOUR_MAX - (((double)iterations / (double)max_iterations) * GRADIENT_COLOUR_MAX);
}

/* === Main CUDA Kernel === */

/**
 * @brief Main CUDA kernel for Julia set computation
 * @param pixels Output pixel array allocated on GPU with cudaMallocPitch
 * @param width Image width in pixels
 * @param height Image height in pixels
 * @param pitch Pitched memory width in pixels (not bytes)
 * @param x0 Real part of Julia set constant c
 * @param y0 Imaginary part of Julia set constant c
 */
__global__ void julia_compute_kernel(rgb_pixel_t *pixels,
                                   int width, int height,
                                   size_t pitch,
                                   double x0, double y0)
{
    /* Shared memory for block-level optimization */
    __shared__ rgb_pixel_t shared_pixels[THREADS_PER_BLOCK_Y][THREADS_PER_BLOCK_X];

    /* Calculate global thread position */
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    /* Local thread indices for shared memory access */
    int local_x = threadIdx.x;
    int local_y = threadIdx.y;

    /* Bounds checking - return early if outside image */
    if (col >= width || row >= height) {
        return;
    }

    /* Map pixel coordinates to complex plane (from julia.c) */
    double real_part, imag_part;
    pixel_to_complex_coords(col, row, width, height, &real_part, &imag_part);

    /* Compute Julia set iterations for this pixel */
    int iterations = compute_julia_iterations(real_part, imag_part, x0, y0);

    /* Generate color based on iteration count (from julia.c) */
    double x_col = iterations_to_color_gradient(iterations, DEFAULT_MAX_ITER);

    double color[3];
    ground_color_mix_device(color, x_col, 1.0, COLOUR_DEPTH);

    /* Store result in shared memory first for coalesced access */
    shared_pixels[local_y][local_x].red = clamp_color_value(color[0]);
    shared_pixels[local_y][local_x].green = clamp_color_value(color[1]);
    shared_pixels[local_y][local_x].blue = clamp_color_value(color[2]);
    shared_pixels[local_y][local_x].alpha = 0;

    /* Synchronize threads in block before writing to global memory */
    __syncthreads();

    /* Write from shared memory to global memory using pitched memory */
    if (thread_in_bounds(col, row, width, height)) {
        size_t global_index = row * pitch + col;
        pixels[global_index] = shared_pixels[local_y][local_x];
    }
}

/**
 * @brief Optimized kernel using shared memory for block-level optimization
 * @param pixels Output pixel array
 * @param width Image width
 * @param height Image height
 * @param pitch Pitched memory width
 * @param x0 Julia constant real part
 * @param y0 Julia constant imaginary part
 */
__global__ void julia_compute_kernel_shared(rgb_pixel_t *pixels,
                                           int width, int height,
                                           size_t pitch,
                                           double x0, double y0)
{
    /* Extended shared memory usage for better cache utilization */
    __shared__ rgb_pixel_t tile[THREADS_PER_BLOCK_Y + 2][THREADS_PER_BLOCK_X + 2];
    __shared__ double shared_constants[4];  /* x0, y0, width, height */

    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int local_x = threadIdx.x;
    int local_y = threadIdx.y;

    /* Load constants to shared memory once per block */
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        shared_constants[0] = x0;
        shared_constants[1] = y0;
        shared_constants[2] = (double)width;
        shared_constants[3] = (double)height;
    }
    __syncthreads();

    if (!thread_in_bounds(col, row, width, height)) {
        return;
    }

    /* Use shared constants */
    double s_x0 = shared_constants[0];
    double s_y0 = shared_constants[1];

    /* Compute Julia set */
    double real_part, imag_part;
    pixel_to_complex_coords(col, row, width, height, &real_part, &imag_part);

    int iterations = compute_julia_iterations(real_part, imag_part, s_x0, s_y0);
    double x_col = iterations_to_color_gradient(iterations, DEFAULT_MAX_ITER);

    double color[3];
    ground_color_mix_device(color, x_col, 1.0, COLOUR_DEPTH);

    /* Store in extended tile with padding */
    tile[local_y + 1][local_x + 1].red = clamp_color_value(color[0]);
    tile[local_y + 1][local_x + 1].green = clamp_color_value(color[1]);
    tile[local_y + 1][local_x + 1].blue = clamp_color_value(color[2]);
    tile[local_y + 1][local_x + 1].alpha = 0;

    __syncthreads();

    /* Write to global memory */
    size_t global_index = row * pitch + col;
    pixels[global_index] = tile[local_y + 1][local_x + 1];
}

/* === Host-Side Kernel Launch Functions === */

/**
 * @brief Calculate optimal CUDA launch configuration for image size
 * @param width Image width
 * @param height Image height
 * @param grid Output: calculated grid dimensions
 * @param block Output: calculated block dimensions
 * @return JULIA_SUCCESS if successful, error code otherwise
 */
julia_error_t calculate_launch_config(int width, int height,
                                     dim3 *grid, dim3 *block)
{
    if (!grid || !block) {
        return JULIA_ERROR_INVALID_PARAMS;
    }

    /* Set block dimensions */
    block->x = THREADS_PER_BLOCK_X;
    block->y = THREADS_PER_BLOCK_Y;
    block->z = 1;

    /* Calculate grid dimensions to cover entire image */
    grid->x = (width + THREADS_PER_BLOCK_X - 1) / THREADS_PER_BLOCK_X;
    grid->y = (height + THREADS_PER_BLOCK_Y - 1) / THREADS_PER_BLOCK_Y;
    grid->z = 1;

    /* Check CUDA limits */
    if (grid->x > MAX_BLOCKS_PER_DIM || grid->y > MAX_BLOCKS_PER_DIM) {
        fprintf(stderr, "Grid dimensions (%d, %d) exceed CUDA limits\n",
                grid->x, grid->y);
        return JULIA_ERROR_INVALID_PARAMS;
    }

    return JULIA_SUCCESS;
}

/**
 * @brief Launch Julia set kernel with error checking
 * @param pixels Device pixel array
 * @param params Julia set parameters
 * @param pitch Pitched memory width in bytes
 * @param stream CUDA stream for async execution (or 0 for default)
 * @return JULIA_SUCCESS if launched successfully, error code otherwise
 */
julia_error_t launch_julia_kernel(rgb_pixel_t *pixels,
                                 const julia_params_t *params,
                                 size_t pitch,
                                 cudaStream_t stream)
{
    if (!pixels || !params) {
        return JULIA_ERROR_INVALID_PARAMS;
    }

    /* Calculate launch configuration */
    dim3 grid, block;
    julia_error_t result = calculate_launch_config(params->width, params->height,
                                                  &grid, &block);
    if (result != JULIA_SUCCESS) {
        return result;
    }

    /* Convert pitch from bytes to pixels */
    size_t pitch_in_pixels = pitch / sizeof(rgb_pixel_t);

    /* Choose kernel based on configuration */
#if USE_SHARED_MEMORY
    /* Launch optimized shared memory kernel */
    julia_compute_kernel_shared<<<grid, block, 0, stream>>>(
        pixels, params->width, params->height, pitch_in_pixels,
        params->x0, params->y0);
#else
    /* Launch standard kernel */
    julia_compute_kernel<<<grid, block, 0, stream>>>(
        pixels, params->width, params->height, pitch_in_pixels,
        params->x0, params->y0);
#endif

    /* Check for kernel launch errors */
    cudaError_t cuda_error = cudaPeekAtLastError();
    if (cuda_error != cudaSuccess) {
        fprintf(stderr, "Kernel launch failed: %s\n",
                cudaGetErrorString(cuda_error));
        return JULIA_ERROR_CUDA_ERROR;
    }

    return JULIA_SUCCESS;
}

/**
 * @brief Synchronize GPU and check for kernel execution errors
 * @return JULIA_SUCCESS if no errors, error code otherwise
 */
julia_error_t synchronize_and_check_kernel(void)
{
    /* Wait for kernel completion */
    cudaError_t cuda_error = cudaDeviceSynchronize();
    if (cuda_error != cudaSuccess) {
        fprintf(stderr, "Kernel execution failed: %s\n",
                cudaGetErrorString(cuda_error));
        return JULIA_ERROR_CUDA_ERROR;
    }

    /* Check for any errors during kernel execution */
    cuda_error = cudaPeekAtLastError();
    if (cuda_error != cudaSuccess) {
        fprintf(stderr, "Kernel execution error: %s\n",
                cudaGetErrorString(cuda_error));
        return JULIA_ERROR_CUDA_ERROR;
    }

    return JULIA_SUCCESS;
}