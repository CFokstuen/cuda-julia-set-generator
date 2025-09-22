# Makefile for the ulia Set CUDA Implementation

# Compiler
NVCC = nvcc
CC = gcc

# CUDA architecture support (CUDA 12.x compatible)
CUDA_ARCH = -gencode arch=compute_50,code=sm_50 \
            -gencode arch=compute_60,code=sm_60 \
            -gencode arch=compute_70,code=sm_70 \
            -gencode arch=compute_80,code=sm_80 \
            -gencode arch=compute_86,code=sm_86

# Compiler flags
NVCCFLAGS = $(CUDA_ARCH) -O3 -Xcompiler -Wall -Xcompiler -Wextra
# Separate flags for BMP library to suppress any sign warnings
BMP_FLAGS = $(CUDA_ARCH) -O3 -Xcompiler -Wall -Xcompiler -Wextra -Xcompiler -Wno-sign-compare
LDFLAGS = -lm

# Directory config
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

# The default target
all: $(TARGET)

# Creates both build and images directories
$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(IMAGES_DIR):
	mkdir -p $(IMAGES_DIR)

# The main executable; link all objects
$(TARGET): $(ALL_OBJS)
	$(NVCC) $(CUDA_ARCH) $(ALL_OBJS) -o $@ $(LDFLAGS)

# The CUDAs source compilation
$(BUILD_DIR)/%.o: %.cu $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# The C's source compilation
$(BUILD_DIR)/utils.o: utils.c $(HEADERS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# Bitmap (BMP) library compilation, which suppresses the warnings
$(BUILD_DIR)/bmpfile.o: bmpfile.c bmpfile.h | $(BUILD_DIR)
	$(NVCC) $(BMP_FLAGS) -c $< -o $@

# Development targets
debug: NVCCFLAGS += -g -G -lineinfo
debug: BMP_FLAGS += -g -G -lineinfo
debug: $(TARGET)

# A basic test target with default params
test: $(TARGET) | $(IMAGES_DIR)
	$(TARGET) 1024 768 0.285 0.01 $(IMAGES_DIR)/test.bmp

# A quick run target with Julia set
run: $(TARGET) | $(IMAGES_DIR)
	$(TARGET) 1920 1080 0.285 0.01 $(IMAGES_DIR)/julia_fractal.bmp

# The project's cleanup targets
clean:
	rm -rf $(BUILD_DIR) $(IMAGES_DIR) *.o

# Clean only build files and keep images
clean-build:
	rm -rf $(BUILD_DIR) *.o

# Clean only images and keep executable
clean-images:
	rm -rf $(IMAGES_DIR)

# The deepest clean
distclean: clean

# Shows build info
info:
	@echo "Build directory: $(BUILD_DIR)"
	@echo "Images directory: $(IMAGES_DIR)"
	@echo "Target: $(TARGET)"

# Phony targets
.PHONY: all debug clean clean-build clean-images distclean run test help info

# Tracking for the dependencies
$(BUILD_DIR)/cuda.o: cuda.cu kernel.h utils.h bmpfile.h
$(BUILD_DIR)/kernel.o: kernel.cu kernel.h utils.h
$(BUILD_DIR)/utils.o: utils.c utils.h bmpfile.h
$(BUILD_DIR)/bmpfile.o: bmpfile.c bmpfile.h