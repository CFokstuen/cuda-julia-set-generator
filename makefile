# Julia Set CUDA Implementation Makefile
# Fixed for CUDA 12.x compatibility with build directory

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

# Directory configuration
BUILD_DIR = build
IMAGES_DIR = images
TARGET = $(BUILD_DIR)/julia_cuda

# Source files
SOURCES = cuda.cu kernel.cu utils.c bmpfile.c
HEADERS = kernel.h utils.h bmpfile.h

# Object files with build directory paths
CUDA_OBJS = $(BUILD_DIR)/cuda.o $(BUILD_DIR)/kernel.o
C_OBJS = $(BUILD_DIR)/utils.o $(BUILD_DIR)/bmpfile.o
ALL_OBJS = $(CUDA_OBJS) $(C_OBJS)

# Default target
all: $(TARGET)

# Create build and images directories
$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(IMAGES_DIR):
	mkdir -p $(IMAGES_DIR)

# Main executable - link all objects
$(TARGET): $(ALL_OBJS)
	$(NVCC) $(CUDA_ARCH) $(ALL_OBJS) -o $@ $(LDFLAGS)

# CUDA source compilation
$(BUILD_DIR)/%.o: %.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# C source compilation
$(BUILD_DIR)/%.o: %.c $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# Development targets
debug: NVCCFLAGS += -g -G -lineinfo
debug: $(TARGET)

# Test targets
test-small: $(TARGET) | $(IMAGES_DIR)
	$(TARGET) 800 600 0.285 0.01 $(IMAGES_DIR)/test_small.bmp

test-medium: $(TARGET) | $(IMAGES_DIR)
	$(TARGET) 1920 1080 0.285 0.01 $(IMAGES_DIR)/test_medium.bmp

# Default run target (required by assignment)
run: $(TARGET) | $(IMAGES_DIR)
	$(TARGET) 1920 1080 0.285 0.01 $(IMAGES_DIR)/julia_fractal.bmp

# Cleanup
clean:
	rm -rf $(BUILD_DIR) $(IMAGES_DIR) *.o

# Clean only build files (keep images)
clean-build:
	rm -rf $(BUILD_DIR) *.o

# Clean only images (keep executable)
clean-images:
	rm -rf $(IMAGES_DIR)

# Deep clean (removes build directory completely)
distclean: clean

# Help target
help:
	@echo "Usage: $(TARGET) <width> <height> [x0] [y0] [output.bmp]"
	@echo "Example: $(TARGET) 1024 768 0.285 0.01 $(IMAGES_DIR)/my_julia.bmp"
	@echo ""
	@echo "Build targets:"
	@echo "  make          - Build executable"
	@echo "  make run      - Generate default Julia set"
	@echo "  make test-small - Generate 800x600 test image"
	@echo "  make test-medium - Generate 1920x1080 test image"
	@echo ""
	@echo "Clean targets:"
	@echo "  make clean       - Remove all build and image files"
	@echo "  make clean-build - Remove only build files"
	@echo "  make clean-images - Remove only image files"

# Show build info
info:
	@echo "Build directory: $(BUILD_DIR)"
	@echo "Images directory: $(IMAGES_DIR)"
	@echo "Target: $(TARGET)"
	@echo "Objects: $(ALL_OBJS)"

# Phony targets
.PHONY: all debug clean clean-build clean-images distclean run help test-small test-medium info

# Dependency tracking
$(BUILD_DIR)/cuda.o: cuda.cu kernel.h utils.h bmpfile.h
$(BUILD_DIR)/kernel.o: kernel.cu kernel.h utils.h
$(BUILD_DIR)/utils.o: utils.c utils.h bmpfile.h
$(BUILD_DIR)/bmpfile.o: bmpfile.c bmpfile.h