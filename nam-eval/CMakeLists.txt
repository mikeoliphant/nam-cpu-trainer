# SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
# SPDX-License-Identifier: GPL-3.0-only

set(SOURCES
	NamEval.cpp
	FadeTest.h
)

add_executable(nam-eval ${SOURCES})

# Released with the trainer, so it has the trainer's version
target_compile_definitions(nam-eval PRIVATE NCT_VERSION_STRING="${PROJECT_VERSION}")

target_include_directories(nam-eval PUBLIC ../deps/cpugrad/cpugrad)
target_include_directories(nam-eval SYSTEM PRIVATE ../deps/cpugrad/NeuralAudio/NeuralAudio)
target_include_directories(nam-eval PRIVATE ../nam-train)
target_include_directories(nam-eval SYSTEM PRIVATE ../deps/argparse/include/argparse)

# NeuralAudio is an object library, so it has to be linked directly (cpugrad, being header-only, does not bring its objects)
target_link_libraries(nam-eval PRIVATE NeuralAudio cpugrad AudioDecode)

source_group(nam-eval FILES ${SOURCES})

