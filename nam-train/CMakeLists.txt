# nam-train: the parts of nam-cpu-trainer that other NAM trainers can use. Header-only: the A2 model, reading captures,
# reading and writing .nam files, stopping early and command-line help. Link the nam-train target.
#
# It needs the cpugrad and AudioDecode targets, which are added from nam-cpu-trainer's deps/ unless the including
# project has added them already. Compile options (such as /arch:AVX2 /fp:fast) are the including project's.

set(NAM_TRAIN_DEPS ${CMAKE_CURRENT_SOURCE_DIR}/../deps)

if (NOT TARGET cpugrad)
	set(BUILD_NAMCORE OFF CACHE BOOL "")
	add_subdirectory(${NAM_TRAIN_DEPS}/cpugrad cpugrad)
endif()

if (NOT TARGET AudioDecode)
	add_subdirectory(${NAM_TRAIN_DEPS}/AudioDecode AudioDecode)
endif()

set(SOURCES
	NAM.h
	a2json.h
	Util.h
	Audio.h
	Capture.h
	NamFile.h
	TrainingStop.h
	CommandLine.h)

add_library(nam-train INTERFACE ${SOURCES})

target_include_directories(nam-train INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(nam-train INTERFACE ${NAM_TRAIN_DEPS}/cpugrad/cpugrad)
target_include_directories(nam-train INTERFACE ${NAM_TRAIN_DEPS}/cpugrad/deps/AudioFFT)
target_include_directories(nam-train SYSTEM INTERFACE ${NAM_TRAIN_DEPS}/cpugrad/deps/NeuralAudio/deps/RTNeural/modules/Eigen)
target_include_directories(nam-train SYSTEM INTERFACE ${NAM_TRAIN_DEPS}/cpugrad/deps/NeuralAudio/deps/RTNeural/modules/json)

target_link_libraries(nam-train INTERFACE cpugrad AudioDecode)

source_group(nam-train FILES ${SOURCES})
