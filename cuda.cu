/**
 * @file    cuda.cu
 * @author  Carl Fokstuen (220124191)
 * @course  COSC530 - Parallel and Distributed Computing
 * @assign  Assessment 4 - Julia Sets in CUDA
 * @date    August 22, 2024
 *
 * @brief   The main program for the Julia set generation using CUDA
 * @details This file implements Julia set fractal generation on the GPU with
 *          configurable parameters.
 *
 * @compile nvcc -o julia cuda.cu kernel.cu utils.cu bmpfile.c -I.
 * @usage   ./julia <width> <height> [x0] [y0] [filename]
 * @example ./julia 1024 1024 0.285 0.01 julia.bmp
 * @note    Requires CUDA-capable GPU and sufficient device memory
 */

#include "kernel.h"
#include "utils.h"
#include "bmpfile.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

/* =====================================================================
 * GLOBAL VARIABLES AND MACROS
 * =====================================================================
 */

// Global bitmap structure for the output image
static bmpfile_t *g_bmp = NULL;

// Host memory buffer for pixel data
static rgb_pixel_t *g_host_pixels = NULL;

// Device memory buffer for GPU computation
static rgb_pixel_t *g_device_pixels = NULL;

// CUDA stream
static cudaStream_t g_stream = 0;

// CUDA event for measuring the kernel's start time
static cudaEvent_t g_start_event = 0;

// CUDA event for measuring the kernel's end time
static cudaEvent_t g_stop_event = 0;

// Forward declarations
void releaseResources(void);

/**
 * A macro for CUDA error checking with cleanup.
 */
#define CUDA_CHECK(call) \
    do { \
        cudaError_t cuda_err = call; \
        if (cuda_err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d - %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(cuda_err)); \
            releaseResources(); \
            exit(JULIA_ERROR_CUDA_ERROR); \
        } \
    } while(0)

/* =====================================================================
 * CUDA EVENTS MANAGEMENT
 * =====================================================================
 */

/**
 * Initialises CUDA events for the kernel's execution timing, and creates start
 * and stop events for GPU timing measurements.
 */
julia_error_t create_cuda_events(void)
{
    CUDA_CHECK(cudaEventCreate(&g_start_event));
    CUDA_CHECK(cudaEventCreate(&g_stop_event));
    return JULIA_SUCCESS;
}

/**
 * Destroys any CUDA events and releases the associated resources, and prevents
 * any memory leaks.
 */
void destroy_cuda_events(void)
{
    if (g_start_event) {
        cudaEventDestroy(g_start_event);
        g_start_event = 0;
    }
    if (g_stop_event) {
        cudaEventDestroy(g_stop_event);
        g_stop_event = 0;
    }
}

/* =====================================================================
 * CUDA STREAMS MANAGEMENT
 * =====================================================================
 */

/**
 * Initialises a CUDA stream for asynchronous kernel and memory operations.
 */
julia_error_t create_cuda_streams(void)
{
    CUDA_CHECK(cudaStreamCreate(&g_stream));
    return JULIA_SUCCESS;
}

/**
 * Tears down CUDA streams when we're done with them.
 */
void destroy_cuda_streams(void)
{
    if (g_stream) {
        cudaStreamDestroy(g_stream);
        g_stream = 0;
    }
}

/**
 * Synchronises with the CUDA stream and validates the execution status, while
 * blocking until all operations within the stream until complete and checks for
 * errors.
 */
julia_error_t synchronise_stream(cudaStream_t stream)
{
    // Awaits for the stream to finish
    cudaError_t cuda_error = cudaStreamSynchronize(stream);
    if (cuda_error != cudaSuccess) {
        fprintf(stderr, "Stream sync failed: %s\n",
                cudaGetErrorString(cuda_error));
        return JULIA_ERROR_CUDA_ERROR;
    }

    // Double-checks that nothing unexpected happened during execution
    cuda_error = cudaPeekAtLastError();
    if (cuda_error != cudaSuccess) {
        fprintf(stderr, "Stream execution error: %s\n",
                cudaGetErrorString(cuda_error));
        return JULIA_ERROR_CUDA_ERROR;
    }

    return JULIA_SUCCESS;
}

/* =====================================================================
 * RESOURCE MANAGEMENT
 * =====================================================================
 */

/**
 * Releases all allocated resources including 1. device memory, 2. host memory,
 * and 3. bitmap data. This is called during error handling and normal program
 * termination to prevent memory leaks.
 */
void releaseResources(void)
{
    // Destroys CUDA events and streams
    destroy_cuda_events();
    destroy_cuda_streams();

    // Releases the device memory
    if (g_device_pixels) {
        cudaFree(g_device_pixels);
        g_device_pixels = NULL;
    }

    // Releases any page-locked host memory
    if (g_host_pixels) {
        cudaFreeHost(g_host_pixels);
        g_host_pixels = NULL;
    }

    // Releases the bitmap structure
    if (g_bmp) {
        bmp_destroy(g_bmp);
        g_bmp = NULL;
    }
}

/* =====================================================================
 * ARGUMENT PARSING
 * =====================================================================
 */

/**
 * This parses command line arguments and then populates the parameter structure
 * Validates all input parameters and sets defaults for any optional arguments.
 */
julia_error_t parse_arguments(int argc, char **argv, julia_params_t *params)
{
    // Initialize with default parameter values
    init_default_parameters(params);

    // Validate minimum argument count - width and height required
    if (argc < 3) {
        fprintf(stderr, "Error: Insufficient arguments. Need width and height.\n");
        return JULIA_ERROR_INVALID_PARAMS;
    }

    // Parse required image dimensions
    params->width = atoi(argv[1]);
    params->height = atoi(argv[2]);

    // Validate dimensions
    if (params->width <= 0 || params->height <= 0) {
        fprintf(stderr, "Error: Width and height must be positive integers\n");
        return JULIA_ERROR_INVALID_PARAMS;
    }

    // Parse optional Julia constants - real part
    if (argc > 3) {
        params->x0 = atof(argv[3]);
    }

    // Parse optional Julia constants - imaginary part
    if (argc > 4) {
        params->y0 = atof(argv[4]);
    }

    // Parse optional output filename
    if (argc > 5) {
        strncpy(params->filename, argv[5], MAX_FILENAME_LENGTH - 1);
        params->filename[MAX_FILENAME_LENGTH - 1] = '\0';
    }

    // Validate parameter consistency and ranges
    return validate_parameters(params);
}

/* =====================================================================
 * MEMORY ALLOCATION
 * =====================================================================
 */

/**
 * Allocates the CUDA device and host memory for pixel data.
 */
julia_error_t allocate_cuda_memory(const julia_params_t *params, size_t *pitch)
{
    size_t pixel_count = calculate_pixel_count(params->width, params->height);
    size_t host_memory_size = pixel_count * sizeof(rgb_pixel_t);

    // Validates the memory's requirements against the available GPU memory
    size_t estimated_gpu_memory = estimate_gpu_memory_usage(params->width,
                                                           params->height);

    // Allocates host memory for any asynchronous transfers
    CUDA_CHECK(cudaHostAlloc(&g_host_pixels, host_memory_size,
                            cudaHostAllocDefault));

    if (!g_host_pixels) {
        fprintf(stderr, "Failed to allocate page-locked host memory\n");
        return JULIA_ERROR_MEMORY_ALLOC;
    }

    // Allocates the pitched device memory for access
    CUDA_CHECK(cudaMallocPitch(&g_device_pixels, pitch,
                               params->width * sizeof(rgb_pixel_t),
                               params->height));

    return JULIA_SUCCESS;
}

/* =====================================================================
 * DATA TRANSFER
 * =====================================================================
 */

/**
 * Transfers the computed pixel data from device to host and then populates the
 * bitmap structure, and performs an asynchronous 2D memory copy to create the
 * final bitmap image data.
 */
julia_error_t transfer_and_populate_bmp(const julia_params_t *params,
                                       size_t pitch)
{
    // Initiates a asynchronous device/host memory transfer
    CUDA_CHECK(cudaMemcpy2DAsync(
        g_host_pixels, params->width * sizeof(rgb_pixel_t),
        g_device_pixels, pitch,
        params->width * sizeof(rgb_pixel_t), params->height,
        cudaMemcpyDeviceToHost, g_stream));

    // Synchronises the stream to ensure for a transfer completion
    julia_error_t result = synchronise_stream(g_stream);
    if (result != JULIA_SUCCESS) {
        return result;
    }

    // Populates the bitmap with the transferred pixel data
    for (int col = 0; col < params->width; col++) {
        for (int row = 0; row < params->height; row++) {
            int index = row * params->width + col;

            if (!bmp_set_pixel(g_bmp, col, row, g_host_pixels[index])) {
                fprintf(stderr, "Failed to set pixel at (%d,%d)\n",
						col, row);
                return JULIA_ERROR_FILE_IO;
            }
        }
    }

    return JULIA_SUCCESS;
}

/* =====================================================================
 * MAIN PROGRAM
 * =====================================================================
 */

/**
 * Creates the output directory structure if it already doesn't exist.
 */
static int create_output_directory(const char *filepath) {
    // Creates a copy of the filepath for truncation
    char *dir_path = strdup(filepath);

    // Finds the last occurrence of '/' to separate directory from the filename
    char *last_slash = strrchr(dir_path, '/');

    if (last_slash) {
        // Truncates the string at the last slash to get only the directory path
        *last_slash = '\0';

        // Builds a `mkdir` command with a -p flag to create parent directories
        char command[512];
        snprintf(command, sizeof(command), "mkdir -p %s", dir_path);

        // Executes the `mkdir` command and checks if it succeeded
        int result = system(command);
        free(dir_path);

        // The system() returns 0 on success
        return result == 0;
    }

    // If there is no directory separator found -  file is in current directory
    free(dir_path);
    return 1;  // Success - no directory creation needed
}

/**
 * The main program's entry point for the CUDA Julia set generator. This
 * orchestrates the complete Julia set computation from the argument parsing
 * through to the GPUs computation and final image output.
 */
int main(int argc, char **argv)
{
    julia_params_t params;
    size_t pitch;
    julia_error_t result;
    float kernel_time_ms = 0.0f;

    // Parses command line arguments, and validates input parameters
    result = parse_arguments(argc, argv, &params);
    if (result != JULIA_SUCCESS) {
        fprintf(stderr, "Error: %s\n", julia_error_string(result));
        return result;
    }

    // Check's that we've got a CUDA device available
    result = check_cuda_device();
    if (result != JULIA_SUCCESS) {
        fprintf(stderr, "Error: No CUDA device available\n");
        return result;
    }

    // Gets the device properties for performance reporting
    struct cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    // Informs the user of the computation's parameters
    printf("CUDA Julia Set Generator\n");
    printf("Computing %dx%d Julia set...\n", params.width, params.height);

    // Initialises CUDA resources for computations
    create_cuda_streams();
    create_cuda_events();
    g_bmp = bmp_create(params.width, params.height, 32);
    allocate_cuda_memory(&params, &pitch);

    // Launches the Julia set kernel with performance timing
    CUDA_CHECK(cudaEventRecord(g_start_event, g_stream));
    result = launch_julia_kernel(g_device_pixels, &params, pitch, g_stream);
    CUDA_CHECK(cudaEventRecord(g_stop_event, g_stream));

    if (result != JULIA_SUCCESS) {
        fprintf(stderr, "Kernel launch failed: %s\n",
                julia_error_string(result));
        releaseResources();
        return result;
    }

    // Awaits for the computation's completion and then measures execution time
    synchronise_stream(g_stream);
    CUDA_CHECK(cudaEventElapsedTime(&kernel_time_ms, g_start_event,
                                    g_stop_event));

    // Transfers the results and then creates an output image
    transfer_and_populate_bmp(&params, pitch);
    bmp_save(g_bmp, params.filename);

    // Creates an output directory if required
    create_output_directory(params.filename);
    bmp_save(g_bmp, params.filename);

    // Displays the computation's results and performance metrics
    printf("Success: %s\n", params.filename);
    printf("Julia constant: c = %.3f + %.3fi\n", params.x0, params.y0);
    printf("GPU: %s\n", prop.name);
    printf("Kernel execution: %.2f ms\n", kernel_time_ms);
    printf("Threads launched: %d\n",
           prop.multiProcessorCount * 8 * THREADS_PER_BLOCK_X
                                        * THREADS_PER_BLOCK_Y);

    // Then cleans up all allocated resources
    releaseResources();
    return JULIA_SUCCESS;
}