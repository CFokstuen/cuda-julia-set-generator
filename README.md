# CUDA Julia Set Generator

## Overview

This CUDA program renders Julia set fractals as 32-bit BMP images. Each pixel represents a point in the complex plane. The GPU repeatedly applies `z = z² + c` to that point and colours the pixel according to how quickly the sequence escapes.

## Author

- **Carl Fokstuen**

## Features

- Parallel rendering on an NVIDIA GPU
- Configurable image dimensions and complex constant
- Colour gradients based on escape time
- GPU model and kernel execution time reported in the terminal

## Requirements

- A Unix-like environment with Make and a CUDA-compatible host compiler
- An NVIDIA GPU and compatible driver
- The CUDA Toolkit with `nvcc` support for the makefile's architecture targets (`sm_50`, `sm_60`, `sm_70`, `sm_80` and `sm_86`)

## Compilation

From the repository root, run

```sh
make
```

The executable is `build/julia_cuda`. Use `make info` to display the configured paths.

## Usage

```sh
./build/julia_cuda <width> <height> [real] [imaginary] [output.bmp]
```

### Parameters

| Argument | Meaning | Default |
| --- | --- | --- |
| `width` | Image width in pixels, from 64 to 8192 | Required |
| `height` | Image height in pixels, from 64 to 8192 | Required |
| `real` | Real part of the constant c | 0.285 |
| `imaginary` | Imaginary part of c | 0.01 |
| `output.bmp` | Destination bitmap | `julia_fractal.bmp` |

### Examples

```sh
# Render with the default constant and filename
./build/julia_cuda 1920 1080

# Compare two constants at the same image size
mkdir -p images
./build/julia_cuda 2048 2048 -0.4 0.6 images/spiral.bmp
./build/julia_cuda 2048 2048 -0.8 0.156 images/detail.bmp
```

## File Structure

```text
.
├── cuda.cu           # Program entry point, GPU memory and timing
├── kernel.cu         # Pixel mapping, iteration and colouring
├── kernel.h          # Kernel declarations and constants
├── utils.c           # Parameter validation and device checks
├── utils.h           # Parameter types and defaults
├── bmpfile.c         # Bitmap library
├── bmpfile.h         # Bitmap library interface
├── makefile          # Build, test and cleanup targets
└── README.md
```

## Algorithm

1. Validate the requested dimensions and check the CUDA device.
2. Allocate the image buffers on the host and GPU.
3. Map each pixel to a complex starting value centred around the origin.
4. Iterate `z = z² + c` until the magnitude exceeds 10 or the point reaches 1,000 iterations.
5. Map the iteration count to a colour and copy the pixels back to the host.
6. Save the bitmap and report the elapsed kernel time.

## Example Output

The following lines illustrate a run with `make test`. The GPU name, timing and thread count depend on the device.

```text
CUDA Julia Set Generator
Computing 1024x768 Julia set...
Success: images/test.bmp
Julia constant: c = 0.285 + 0.010i
```

## Implementation Details

The kernel uses a grid-stride loop so each thread can process multiple pixels. CUDA events measure kernel execution separately from the file write.

## Technical Notes

The mapping uses a fixed scale of 1,000 pixels per unit. Increasing the image dimensions shows more of the complex plane. Keep the dimensions fixed when comparing constants.

The bundled BMP library retains its original copyright and licence notices in `bmpfile.c` and `bmpfile.h`.

## Cleaning Up

```sh
make clean-build   # Keep rendered images
make clean-images  # Delete the entire images directory
make clean         # Remove both build and images directories and object files
```

## Testing

```sh
make test          # Write images/test.bmp at 1024 × 768
make run           # Write images/julia_fractal.bmp at 1920 × 1080
file images/test.bmp images/julia_fractal.bmp
```

Open both bitmaps to compare the area visible at each size.
