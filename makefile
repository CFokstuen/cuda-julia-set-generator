# Julia Set CUDA Implementation Makefile
# Fixed for CUDA 12.x compatibility

# Compiler and tools
NVCC = nvcc
CC = gcc

# CUDA architecture support (CUDA 12.x compatible)
# Removed compute_35 which is no longer supported in CUDA 12
CUDA_ARCH = -gencode arch=compute_50,code=sm_50 \
            -gencode arch=compute_60,code=sm_60 \
            -gencode arch=compute_70,code=sm_70 \
            -gencode arch=compute_80,code=sm_80 \
            -gencode arch=compute_86,code=sm_86

# Compiler flags
NVCCFLAGS = $(CUDA_ARCH) -O3 -Xcompiler -Wall -Xcompiler -Wextra
CFLAGS = -Wall -Wextra -O3
LDFLAGS = -lm

# Project configuration
TARGET = julia_cuda
SOURCES = cuda.cu kernel.cu utils.c bmpfile.c
HEADERS = kernel.h utils.h bmpfile.h

# Object files
CUDA_OBJS = cuda.o kernel.o
C_OBJS = utils.o bmpfile.o
ALL_OBJS = $(CUDA_OBJS) $(C_OBJS)

# Default target
all: $(TARGET)

# Main executable - link all objects
$(TARGET): $(ALL_OBJS)
	$(NVCC) $(CUDA_ARCH) $(ALL_OBJS) -o $@ $(LDFLAGS)

# CUDA source compilation
%.o: %.cu $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# C source compilation
%.o: %.c $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# Development targets
debug: NVCCFLAGS += -g -G -lineinfo
debug: $(TARGET)

# Test targets
test-small: $(TARGET)
	./$(TARGET) 800 600 0.285 0.01 test_small.bmp

test-medium: $(TARGET)
	./$(TARGET) 1920 1080 0.285 0.01 test_medium.bmp

# Default run target (required by assignment)
run: $(TARGET)
	./$(TARGET) 1920 1080 0.285 0.01 julia_fractal.bmp

# Cleanup
clean:
	rm -f $(ALL_OBJS) $(TARGET) *.bmp

# Help target
help:
	@echo "Usage: ./julia_cuda <width> <height> [x0] [y0] [output.bmp]"
	@echo "Example: ./julia_cuda 1024 768 0.285 0.01 my_julia.bmp"

# Phony targets
.PHONY: all debug clean run help test-small test-medium

# Dependency tracking
cuda.o: cuda.cu kernel.h utils.h bmpfile.h
kernel.o: kernel.cu kernel.h utils.h
utils.o: utils.c utils.h bmpfile.h
bmpfile.o: bmpfile.c bmpfile.h