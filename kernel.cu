/**
 * @file    kernel.cu
 * @author  Carl Fokstuen (220124191)
 * @course  COSC530 - Parallel and Distributed Computing
 * @assign  Assessment 4 - Julia Sets in CUDA
 * @date    August 22, 2024
 *
 * @brief   The CUDA kernel implementation for the Julia set fractal computation
 * @details This file implements the Julia set algorithm which has been adapted
 *          from the supplied julia.c file (see reference below).
 *
 * @attribution Based on julia.c reference implementation from:
 *              http://turing.une.edu.au/../../../julia.c
 */

#include "kernel.h"
#include "utils.h"
#include <math.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#ifndef min
// A simple minimum macro for integer comparison
#define min(a,b) ((a) < (b) ? (a) : (b))
#endif

/* =====================================================================
 * DEVICE UTILITY FUNCTIONS
 * =====================================================================
 */

/**
 * A device function for computing RGB colour values from the HSV-style gradient
 * Adaption from the julia.c GroundColorMix function for GPU execution.
 */
__device__ void groundColorMix_device(double *color, double x,
                                       double min, double max)
{
    //Julia.c GroundColorMix function - creates sHSV-style color wheel
    double pos_slope = (max - min) / 60.0;
    double neg_slope = (min - max) / 60.0;

    // Color wheel segments, where each 60 degrees covers one color transition
    if (x < 60.0) {
        color[0] = max;                   // Red - maximum
        color[1] = pos_slope * x + min;   // Green - increasing
        color[2] = min;                   // Blue - minimum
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
        color[2] = neg_slope * x + 6.0 * max;        // Blue - decreasing
    }
}

/**
 * This transforms pixel coordinates into complex plane coordinates, and maps
 * any discrete pixel positions into a continuous complex number space for the
 * Julia set computation.
 */
__device__ void transform_pixel_coords(int pixel_x, int pixel_y,
                                       int width, int height,
                                       double *real_comp, double *imag_comp)
{
    // Calculates the coordinate offsets in order to center the complex plane
    int xoffset = -(width - 1) / 2;
    int yoffset = (height - 1) / 2;

    // Maps pixel coordinates to the complex plane utilising julia.c formular
    *real_comp = DEFAULT_XCENTER + (xoffset + pixel_x) / DEFAULT_RESOLUTION;
    *imag_comp = DEFAULT_YCENTER + (yoffset - pixel_y) / DEFAULT_RESOLUTION;
}

/**
 * Computes the escape time for a point within the Julia set, and implements the
 * core Julia set iteration algorithm: z = z² + c, and counts iterations until
 * |z| exceeds the threshold or maximum iterations are reached.
 */
__device__ int julia_escape_time(double real_start, double imag_start,
                                       double c_real, double c_imag)
{
    // Julia set iteration variables - from julia.c
    double a = 0.0;
    double b = 0.0;
    double aold = real_start;    // Starts at the pixel coordinate - not origin
    double bold = imag_start;    // Starts at the pixel coordinate - not origin
    double zmagsqr = 0.0;        // |z|² for efficiency
    int iter = 0;

    // The main Julia set iteration loop
    while (iter < DEFAULT_MAX_ITER &&
           zmagsqr <= DEFAULT_MAX_BOUND * DEFAULT_MAX_BOUND) {
        ++iter;

        a = (aold * aold) - (bold * bold) + c_real;
        b = 2.0 * aold * bold + c_imag;

        zmagsqr = a * a + b * b;

        aold = a;
        bold = b;
    }

    return iter;
}

/**
 * Maps counted iterations to its colour gradient position, and converts the raw
 * iteration count to a colour wheel position for smoother visual gradients.
 */
__device__ double gradient_mapping(int iterations, int max_iterations)
{
    // Maps the iteration count in order to colour the gradient
    return COLOUR_MAX - (((double)iterations / (double)max_iterations) *
                        GRADIENT_COLOUR_MAX);
}

/* =====================================================================
 * MAIN CUDA KERNELS
 * =====================================================================
 */

/**
 * The grid/stride loop Julia set computation kernel, where each thread
 * processes multiple pixels by utilising the grid-stride pattern for optimal
 * GPU utilisation.
 */
__global__ void compute_kernel_stride(rgb_pixel_t *pixels,
                                     int width, int height,
                                     size_t pitch,
                                     double x0, double y0)
{
    // Calculates the unique thread index across the entire grid
    int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    int total_threads = gridDim.x * blockDim.x;

    // A grid/stride loop where each thread processes multiple pixels
    // This pattern ensures for optimal GPU utilisation for any image size
    for (int pixel_idx = thread_id; pixel_idx < width * height; pixel_idx
                                                      += total_threads) {
        // Converts a linear pixel index to 2D coords
        int col = pixel_idx % width;
        int row = pixel_idx / width;

        // Transforms the pixel coordinates into a complex plane
        double real_comp, imag_comp;
        transform_pixel_coords(col, row, width, height, &real_comp, &imag_comp);

        // Computes the Julia set escape time for this point
        int iterations = julia_escape_time(real_comp, imag_comp, x0, y0);

        // Maps the iteration count to the colour gradient position
        double x_col = gradient_mapping(iterations, DEFAULT_MAX_ITER);

        // Generates RGB colour values from gradient positions
        double color[3];
        groundColorMix_device(color, x_col, 1.0, COLOUR_DEPTH);

        // Stores computed pixels within global memory using a pitched layout
        size_t global_index = row * pitch + col;
        pixels[global_index].red = clamp_colour_value(color[0]);
        pixels[global_index].green = clamp_colour_value(color[1]);
        pixels[global_index].blue = clamp_colour_value(color[2]);
        pixels[global_index].alpha = 0;
    }
}

/**
 * A grid/stride loop for the Julia set kernel that stores frequently accessed
 * constants in shared memory to reduce any global memory access overheads.
 */
__global__ void compute_kernel_shared_stride(rgb_pixel_t *pixels,
                                            int width, int height,
                                            size_t pitch,
                                            double x0, double y0)
{
    // Shared memory for caching any frequently accessed constants
    __shared__ double shared_constants[4];

    // Loads the constants to shared memory once per block for the first thread
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        shared_constants[0] = x0;
        shared_constants[1] = y0;
        shared_constants[2] = (double)width;
        shared_constants[3] = (double)height;
    }

    // Synchronises to ensure for all threads to see the loaded constants
    __syncthreads();

    // Calculates the thread's index for a 1D grid launch with 2D blocks
    int thread_id = blockIdx.x * (blockDim.x * blockDim.y) +
                    (threadIdx.y * blockDim.x + threadIdx.x);
    int total_threads = gridDim.x * blockDim.x * blockDim.y;

    // Loads the constants from the shared memory instead of any parameters
    double s_x0 = shared_constants[0];
    double s_y0 = shared_constants[1];

    // A grid/stride loop with shared memory
    for (int pixel_idx = thread_id; pixel_idx < width * height; pixel_idx
                                                      += total_threads) {
        // Converts the linear index to 2D coords
        int col = pixel_idx % width;
        int row = pixel_idx / width;

        // Computes the Julia set utilising shared memory
        double real_comp, imag_comp;
        transform_pixel_coords(col, row, width, height, &real_comp, &imag_comp);

        int iterations = julia_escape_time(real_comp, imag_comp, s_x0, s_y0);
        double x_col = gradient_mapping(iterations, DEFAULT_MAX_ITER);

        // Generates the colour and stores the result
        double color[3];
        groundColorMix_device(color, x_col, 1.0, COLOUR_DEPTH);

        size_t global_index = row * pitch + col;
        pixels[global_index].red = clamp_colour_value(color[0]);
        pixels[global_index].green = clamp_colour_value(color[1]);
        pixels[global_index].blue = clamp_colour_value(color[2]);
        pixels[global_index].alpha = 0;
    }
}

/* =====================================================================
 * KERNEL LAUNCH
 * =====================================================================
 */

/**
 * Calculates the optimal CUDA launch configuration for given image dimensions,
 *  and the determines the best grid and block sizes while within CUDAs limits.
 */
julia_error_t calculate_launch_config(int width, int height,
                                     dim3 *grid, dim3 *block)
{
    if (!grid || !block) {
        return JULIA_ERROR_INVALID_PARAMS;
    }

    // Sets the block dimensions to the optimal values
    block->x = THREADS_PER_BLOCK_X;
    block->y = THREADS_PER_BLOCK_Y;
    block->z = 1;

    // Calculates the grid's dimensions to cover the entire image
    grid->x = (width + THREADS_PER_BLOCK_X - 1) / THREADS_PER_BLOCK_X;
    grid->y = (height + THREADS_PER_BLOCK_Y - 1) / THREADS_PER_BLOCK_Y;
    grid->z = 1;

    // Validates against any CUDA hardware limits
    if (grid->x > MAX_BLOCKS_PER_DIM || grid->y > MAX_BLOCKS_PER_DIM) {
        fprintf(stderr, "Grid dimensions (%d, %d) exceed CUDA limits\n",
                grid->x, grid->y);
        return JULIA_ERROR_INVALID_PARAMS;
    }

    return JULIA_SUCCESS;
}

/**
 * Launches the Julia set's kernel with the optimal GPU config, and selects for
 * the appropriate kernel variant based on any compilation flags and GPU
 * properties.
 */
julia_error_t launch_julia_kernel(rgb_pixel_t *pixels,
                                 const julia_params_t *params,
                                 size_t pitch,
                                 cudaStream_t stream)
{
    if (!pixels || !params) {
        return JULIA_ERROR_INVALID_PARAMS;
    }

    // Uses a fixed block size which is optimised for the GPUs architecture
    dim3 block(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y);

    // Queries the GPUs properties to optimise the grid's size
    int device;
    cudaGetDevice(&device);
    struct cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);

    // Calculates the best grid size based on the GPUs capabilities, and not
    // the image's size. Grid/stride loops will handle image size effectively
    int max_blocks = prop.multiProcessorCount * 8;
    dim3 grid(min(max_blocks, (params->width * params->height + 255) / 256));

    // Converts the pitch from bytes to pixels
    size_t pitch_in_pixels = pitch / sizeof(rgb_pixel_t);

#if USE_SHARED_MEMORY
    // Launches optimised shared memory kernel variants
    compute_kernel_shared_stride<<<grid, block, 0, stream>>>(
        pixels, params->width, params->height, pitch_in_pixels,
        params->x0, params->y0);
#else
    // Launchs the standard grid/stride kernel
    compute_kernel_stride<<<grid, block, 0, stream>>>(
        pixels, params->width, params->height, pitch_in_pixels,
        params->x0, params->y0);
#endif

    // Checks for the kernel's launch errors
    cudaError_t cuda_error = cudaPeekAtLastError();
    if (cuda_error != cudaSuccess) {
        fprintf(stderr, "Kernel launch failed: %s\n",
                cudaGetErrorString(cuda_error));
        return JULIA_ERROR_CUDA_ERROR;
    }

    return JULIA_SUCCESS;
}

/**
 * Synchronises for the GPUs execution and validates the kernel's completion
 * status. This will blocks until all of the GPUs operations are complete and
 * then checks for any execution errors.
 */
julia_error_t synchronise_kernel(void)
{
    // Blocks until all GPU operations are complete
    cudaError_t cuda_error = cudaDeviceSynchronize();
    if (cuda_error != cudaSuccess) {
        fprintf(stderr, "Kernel synchronization failed: %s\n",
                cudaGetErrorString(cuda_error));
        return JULIA_ERROR_CUDA_ERROR;
    }

    // Checks for any errors that have occurred during the kernel's execution
    cuda_error = cudaPeekAtLastError();
    if (cuda_error != cudaSuccess) {
        fprintf(stderr, "Kernel execution error detected: %s\n",
                cudaGetErrorString(cuda_error));
        return JULIA_ERROR_CUDA_ERROR;
    }

    return JULIA_SUCCESS;
}