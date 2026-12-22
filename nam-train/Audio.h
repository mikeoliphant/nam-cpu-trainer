// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

// Reading audio files (with AudioDecode: WAV of any common sample format, and Ogg Vorbis)

#include <cstdint>
#include <filesystem>
#include <format>
#include <stdexcept>
#include <vector>

#include "AudioDecode/Decoder.h"
#include "Util.h"

namespace namtrain
{
	// The standard sample rate of NAM models. Models can be trained at others, by using files with that sample rate.
	constexpr uint32_t NamSampleRate = 48000;

	struct MonoAudio
	{
		std::vector<float> Samples;
		uint32_t SampleRate = NamSampleRate;
	};

	// Reads a mono audio file of any sample rate as float samples. Throws std::runtime_error (AudioDecode::DecodeError, or
	// for a file that isn't mono) with a message naming the file.
	inline MonoAudio ReadMonoAudio(const std::filesystem::path& path)
	{
		AudioDecode::DecodedAudio audio = AudioDecode::DecodeFile(path);

		if (audio.NumChannels != 1)
			throw std::runtime_error(std::format("{} has {} channels: it should be mono", PathToUtf8(path), audio.NumChannels));

		if (audio.SampleRate == 0)
			throw std::runtime_error(std::format("{} has no sample rate", PathToUtf8(path)));

		return { std::move(audio.Samples), (uint32_t)audio.SampleRate };
	}

	// ReadMonoAudio(), for programs that only work at 48 kHz: also throws if the file has another sample rate
	inline std::vector<float> LoadMonoAudio(const std::filesystem::path& path)
	{
		MonoAudio audio = ReadMonoAudio(path);

		if (audio.SampleRate != NamSampleRate)
			throw std::runtime_error(std::format("{} has a sample rate of {} Hz: it should be {} Hz", PathToUtf8(path), audio.SampleRate, NamSampleRate));

		return std::move(audio.Samples);
	}
}
