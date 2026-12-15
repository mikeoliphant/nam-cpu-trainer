set(SOURCES
	NamEval.cpp
)

add_executable(nam-eval ${SOURCES})

target_include_directories(nam-eval PUBLIC ../deps/cpugrad/cpugrad)
target_include_directories(nam-eval SYSTEM PRIVATE ../deps/cpugrad/NeuralAudio/NeuralAudio)
target_include_directories(nam-eval SYSTEM PRIVATE ../deps/cpugrad/deps/NeuralAudio/deps/RTNeural/modules/Eigen)
target_include_directories(nam-eval SYSTEM PRIVATE ../deps/cpugrad/deps/NeuralAudio/deps/RTNeural/modules/json)
target_include_directories(nam-eval PRIVATE ../nam-train)
target_include_directories(nam-eval SYSTEM PRIVATE ../deps/argparse/include/argparse)

# NeuralAudio is an object library, so it has to be linked directly (cpugrad, being header-only, does not bring its objects)
target_link_libraries(nam-eval PRIVATE NeuralAudio cpugrad AudioDecode)

source_group(nam-eval FILES ${SOURCES})

