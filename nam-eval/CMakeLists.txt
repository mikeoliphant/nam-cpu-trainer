set(SOURCES
	NamEval.cpp
)

add_executable(nam-eval ${SOURCES})

target_include_directories(nam-eval PUBLIC ../deps/cpugrad/cpugrad)
target_include_directories(nam-eval PUBLIC ../deps/cpugrad/deps/AudioFFT)
target_include_directories(nam-eval SYSTEM PRIVATE ../deps/cpugrad/NeuralAudio/NeuralAudio)
target_include_directories(nam-eval SYSTEM PRIVATE ../deps/cpugrad/deps/NeuralAudio/deps/RTNeural/modules/Eigen)
target_include_directories(nam-eval SYSTEM PRIVATE ../deps/cpugrad/deps/NeuralAudio/deps/RTNeural/modules/json)
target_include_directories(nam-eval PRIVATE ../nam-train)
target_include_directories(nam-eval SYSTEM PRIVATE ../deps/argparse/include/argparse)

target_link_libraries(nam-eval PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,cpugrad>" AudioDecode)

source_group(nam-eval FILES ${SOURCES})

