# SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
# SPDX-License-Identifier: GPL-3.0-only

cmake_minimum_required(VERSION 3.24)

set(CMAKE_CXX_STANDARD 20)

project(nam-cpu-trainer VERSION 0.4.0)

if (MSVC)
	add_compile_options(
		"$<$<CONFIG:DEBUG>:/W4>"
		"$<$<CONFIG:RELEASE>:/O2>"
	)
else()
	add_compile_options(
		-Wall 
		# -Wpedantic -Wextra -Wstrict-aliasing -Wunreachable-code -Weffc++ -Wno-unused-parameter
		"$<$<CONFIG:DEBUG>:-Og;-ggdb>"
		"$<$<CONFIG:RELWITHDEBINFO>:-O3>"
		"$<$<CONFIG:RELEASE>:-O3>"
	)
endif()

if (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    add_compile_options(/arch:AVX2 /fp:fast)
    message(STATUS "Enabling Windows MSVC optimization: /arch:AVX2")       
elseif (CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang" AND (CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64" OR "arm64" IN_LIST CMAKE_OSX_ARCHITECTURES))
    set(TARGET_ARCH "apple-latest" CACHE STRING "Target Apple Silicon CPU for optimization (e.g., apple-latest, apple-m1, apple-m2)")
    add_compile_options("-mcpu=${TARGET_ARCH}")
    message(STATUS "Enabling Apple Silicon optimization: -mcpu=${TARGET_ARCH}")
else()
    set(TARGET_ARCH "native" CACHE STRING "Target architecture for optimization (e.g., native, x86-64-v3)")
    add_compile_options("-march=${TARGET_ARCH}")
    message(STATUS "Enabling standard architecture optimization: -march=${TARGET_ARCH}")
endif()

set(BUILD_NAMCORE OFF CACHE BOOL "") 

# GPU training (--gpu) comes with cpugrad's Vulkan backend, which is built when the Vulkan SDK is found (CPUGRAD_GPU:
# AUTO, ON or OFF)
add_subdirectory(deps/cpugrad cpugrad)
add_subdirectory(deps/AudioDecode AudioDecode)

# The parts of nam-cpu-trainer that other trainers can use
add_subdirectory(nam-train)

add_subdirectory(nam-eval)

set(SOURCES
	NeuralCpuTrainer.cpp
	TrainerConfig.h SystemInfo.h Tuning.h)

add_executable(nam-cpu-trainer ${SOURCES})

target_compile_definitions(nam-cpu-trainer PRIVATE NCT_VERSION_STRING="${PROJECT_VERSION}")

# One trainer for each channel count and activation (and with gpugrad, a GPU trainer for each too) is more sections
# than an MSVC object file allows by default
if (MSVC)
	target_compile_options(nam-cpu-trainer PRIVATE /bigobj)
endif()

target_include_directories(nam-cpu-trainer SYSTEM PRIVATE deps/argparse/include/argparse)
target_link_libraries(nam-cpu-trainer PRIVATE nam-train)

if (TARGET gpugrad)
	target_compile_definitions(nam-cpu-trainer PRIVATE NCT_GPU)
	target_link_libraries(nam-cpu-trainer PRIVATE gpugrad)
endif()

source_group(nam-cpu-trainer FILES ${SOURCES})

