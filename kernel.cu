/**
 * @file    kernel.cu
 * @author  Carl Fokstuen (220124191)
 * @course  COSC530 - Parallel and Distributed Computing
 * @assign  Assessment 4 - Julia Sets in CUDA
 * @date    22 August 2024
 *
 * @brief    This file is the CUDA kernel implementation of the Julia set
 *           computation for GPUs.
 *
 * @details  Attribution: This file implements the Julia set algorithm from the
 *           supplied julia.c file
 *           (
 *           http://turing.une.edu.au/~cosc330/assignments/assignment_04/julia.c
 *           )
 *           using GPU acceleration with shared memory.
 */

#include "kernel.h"
#include "utils.h"
#include <math.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

/* =====================================================================
 * DEVICE UTILITY FUNCTIONS
 * =====================================================================
 */

/**
 * The device version of the GroundColorMix function
 * From the julia.c file and adapted for CUDA device
 * Computes the color gradiant
 * colour is the output vector
 * x is the gradiant (between 0 and 360)
 * min and max are variations of the RGB channels
 */
__device__ void groundColorMix_device(double *color, double x,
                                       double min, double max)
{
    /* julia.c GroundColorMix function */
    double pos_slope = (max - min) / 60.0;
    double neg_slope = (min - max) / 60.0;

    if (x < 60.0) {
        color[0] = max;                   // Red
        color[1] = pos_slope * x + min;   // Green
        color[2] = min;                   // Blue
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
 * Here we map pixel coordinates to the complex plane, the implementation of
 * which is based on julia.c's coordinate mapping logic
 */
__device__ void transform_pixel_coords(int pixel_x, int pixel_y,
                                       int width, int height,
                                       double *real_comp, double *imag_comp)
{
    // Coordinate mapping logic
    int xoffset = -(width - 1) / 2;
    int yoffset = (height - 1) / 2;

    // Maps to complex planes using the same formula as the julia.c file
    *real_comp = DEFAULT_XCENTER + (xoffset + pixel_x) / DEFAULT_RESOLUTION;
    *imag_comp = DEFAULT_YCENTER + (yoffset - pixel_y) / DEFAULT_RESOLUTION;
}

//  Computes the Julia set's iterations
__device__ int julia_escape_time(double real_start, double imag_start,
                                       double c_real, double c_imag)
{
    // 'Julia stuff' algorithm adapted from julia.c
    double a = 0.0;
    double b = 0.0;
    double aold = real_start;    // Starts at the pixel's coordinate (not at 0)
    double bold = imag_start;    // Starts at the pixel's coordinate (not at 0)
    double zmagsqr = 0.0;
    int iter = 0;

    // The main Julia iteration loop is derived from julia.c
    while (iter < DEFAULT_MAX_ITER &&
           zmagsqr <= DEFAULT_MAX_BOUND * DEFAULT_MAX_BOUND) {
        ++iter;

        // from julia.c
        a = (aold * aold) - (bold * bold) + c_real;
        b = 2.0 * aold * bold + c_imag;

        zmagsqr = a * a + b * b;

        aold = a;
        bold = b;
    }

    return iter;
}

// This converts the iteration count to the colour value
__device__ double gradient_mapping(int iterations,
											int max_iterations)
{
    // Colour calculation
    return COLOUR_MAX - (((double)iterations / (double)max_iterations) *
						GRADIENT_COLOUR_MAX);
}

/* =====================================================================
 * MAIN CUDA KERNELS
 * =====================================================================
 */

/**
 * Main CUDA kernel for Julia's computation which is CUDA-specific with
 * shared memory
 */
__global__ void compute_kernel(rgb_pixel_t *pixels,
                                   int width, int height,
                                   size_t pitch,
                                   double x0, double y0)
{
    // Shared memory
    __shared__ rgb_pixel_t shared_pixels[THREADS_PER_BLOCK_Y]
									[THREADS_PER_BLOCK_X];

    // This calculates the global thread position
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // Local thread indices for memory
    int local_x = threadIdx.x;
    int local_y = threadIdx.y;

    // Bounds checking
    if (col >= width || row >= height) {
        return;
    }

    // Maps the pixel coordinates to the complex plane
    double real_comp, imag_comp;
    transform_pixel_coords(col, row, width, height, &real_comp, &imag_comp);

    // Computes Julia set iterations
    int iterations = julia_escape_time(real_comp, imag_comp, x0, y0);

    // Generates colour based on the iteration count
    double x_col = gradient_mapping(iterations, DEFAULT_MAX_ITER);

    double color[3];
    groundColorMix_device(color, x_col, 1.0, COLOUR_DEPTH);

    // Stores the result in shared memory
    shared_pixels[local_y][local_x].red = clamp_colour_value(color[0]);
    shared_pixels[local_y][local_x].green = clamp_colour_value(color[1]);
    shared_pixels[local_y][local_x].blue = clamp_colour_value(color[2]);
    shared_pixels[local_y][local_x].alpha = 0;

    // Synchronises threads within the block prior to writing to global memory
    __syncthreads();

    // Writes from shared memory to global memory
    if (thread_in_bounds(col, row, width, height)) {
        size_t global_index = row * pitch + col;
        pixels[global_index] = shared_pixels[local_y][local_x];
    }
}

// The kernel uses shared memory
__global__ void compute_kernel_shared(rgb_pixel_t *pixels,
                                           int width, int height,
                                           size_t pitch,
                                           double x0, double y0)
{
    // Extends shared memory usage to improve the utilisation of the cache
    __shared__ rgb_pixel_t tile[THREADS_PER_BLOCK_Y + 2][THREADS_PER_BLOCK_X + 2];
    __shared__ double shared_constants[4];  // x0, y0, width, height

    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int local_x = threadIdx.x;
    int local_y = threadIdx.y;

    // Loads the constants to shared memory - once per block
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

    // Uses shared constants
    double s_x0 = shared_constants[0];
    double s_y0 = shared_constants[1];

    // Computes the Julia set
    double real_comp, imag_comp;
    transform_pixel_coords(col, row, width, height, &real_comp, &imag_comp);

    int iterations = julia_escape_time(real_comp, imag_comp, s_x0, s_y0);
    double x_col = gradient_mapping(iterations, DEFAULT_MAX_ITER);

    double color[3];
    groundColorMix_device(color, x_col, 1.0, COLOUR_DEPTH);

    // Stores within tile
    tile[local_y + 1][local_x + 1].red = clamp_colour_value(color[0]);
    tile[local_y + 1][local_x + 1].green = clamp_colour_value(color[1]);
    tile[local_y + 1][local_x + 1].blue = clamp_colour_value(color[2]);
    tile[local_y + 1][local_x + 1].alpha = 0;

    __syncthreads();

    // Writes to global memory
    size_t global_index = row * pitch + col;
    pixels[global_index] = tile[local_y + 1][local_x + 1];
}

/* =====================================================================
 * KERNEL LAUNCH FUNCTIONS
 * =====================================================================
 */

// Calculates an optimal CUDA launch config.
julia_error_t calculate_launch_config(int width, int height,
                                     dim3 *grid, dim3 *block)
{
    if (!grid || !block) {
        return JULIA_ERROR_INVALID_PARAMS;
    }

    // Sets the block dimensions
    block->x = THREADS_PER_BLOCK_X;
    block->y = THREADS_PER_BLOCK_Y;
    block->z = 1;

    // Calculates for grid dimensions to cover the completed image
    grid->x = (width + THREADS_PER_BLOCK_X - 1) / THREADS_PER_BLOCK_X;
    grid->y = (height + THREADS_PER_BLOCK_Y - 1) / THREADS_PER_BLOCK_Y;
    grid->z = 1;

    // Checks for any CUDA limits
    if (grid->x > MAX_BLOCKS_PER_DIM || grid->y > MAX_BLOCKS_PER_DIM) {
        fprintf(stderr, "The grid's dimensions (%d, %d) exceeds CUDA limits\n",
                grid->x, grid->y);
        return JULIA_ERROR_INVALID_PARAMS;
    }

    return JULIA_SUCCESS;
}

// Launches the Julia set kernel with error checking
julia_error_t launch_julia_kernel(rgb_pixel_t *pixels,
                                 const julia_params_t *params,
                                 size_t pitch,
                                 cudaStream_t stream)
{
    if (!pixels || !params) {
        return JULIA_ERROR_INVALID_PARAMS;
    }

    // Calculate launch configuration
    dim3 grid, block;
    julia_error_t result = calculate_launch_config(params->width, params->height,
                                                  &grid, &block);
    if (result != JULIA_SUCCESS) {
        return result;
    }

    // Converts the pitch from bytes to pixels
    size_t pitch_in_pixels = pitch / sizeof(rgb_pixel_t);

    // Chooses the kernel based on the config.
#if USE_SHARED_MEMORY
    // Launches the shared memory kernel
    compute_kernel_shared<<<grid, block, 0, stream>>>(
        pixels, params->width, params->height, pitch_in_pixels,
        params->x0, params->y0);
#else
    // Launches the standard kernel
    compute_kernel<<<grid, block, 0, stream>>>(
        pixels, params->width, params->height, pitch_in_pixels,
        params->x0, params->y0);
#endif

    // This checks for any kernel launch errors
    cudaError_t cuda_error = cudaPeekAtLastError();
    if (cuda_error != cudaSuccess) {
        fprintf(stderr, "The kernel's launch failed: %s\n",
                cudaGetErrorString(cuda_error));
        return JULIA_ERROR_CUDA_ERROR;
    }

    return JULIA_SUCCESS;
}

// Synchronises the GPU and checks for any kernel execution errors present
julia_error_t synchronise_kernel(void)
{
    // Awaits for the kernel's completion
    cudaError_t cuda_error = cudaDeviceSynchronize();
    if (cuda_error != cudaSuccess) {
        fprintf(stderr, "The kernel's execution has failed: %s\n",
                cudaGetErrorString(cuda_error));
        return JULIA_ERROR_CUDA_ERROR;
    }

    // Checks for any errors during the kernel's execution
    cuda_error = cudaPeekAtLastError();
    if (cuda_error != cudaSuccess) {
        fprintf(stderr, "A kernel execution error has occured: %s\n",
                cudaGetErrorString(cuda_error));
        return JULIA_ERROR_CUDA_ERROR;
    }

    return JULIA_SUCCESS;
}