cmake_minimum_required(VERSION 4.0)
project(COSC530_Assessment_4)

set(CMAKE_CXX_STANDARD 23)

add_executable(COSC530_Assessment_4 main.cpp
        bmpfile.c
        bmpfile.h
        bmpfile.c
        cuda.cu
        utils.h
        kernel.h
        utils.c
        kernel.cu)
