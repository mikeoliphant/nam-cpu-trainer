// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

// Reading audio files (with AudioDecode: WAV of any common sample format, and Ogg Vorbis)

#include <filesystem>
#include <format>
#include <stdexcept>
#include <vector>

#include "AudioDecode/Decoder.h"
#include "Util.h"

namespace namtrain
{
	// NAM models run at 48 kHz
	constexpr uint32_t NamSampleRate = 48000;

	// Reads a mono 48 kHz audio file as float samples. Throws std::runtime_error (AudioDecode::DecodeError, or for a file
	// that isn't mono or 48 kHz) with a message naming the file.
	inline std::vector<float> LoadMonoAudio(const std::filesystem::path& path)
	{
		AudioDecode::DecodedAudio audio = AudioDecode::DecodeFile(path);

		if (audio.NumChannels != 1)
			throw std::runtime_error(std::format("{} has {} channels: it should be mono", PathToUtf8(path), audio.NumChannels));

		if (audio.SampleRate != NamSampleRate)
			throw std::runtime_error(std::format("{} has a sample rate of {} Hz: it should be {} Hz", PathToUtf8(path), audio.SampleRate, NamSampleRate));

		return std::move(audio.Samples);
	}
}
