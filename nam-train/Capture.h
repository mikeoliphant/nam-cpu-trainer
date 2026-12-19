// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

// A capture (input and target audio) prepared for training the way NAM's trainer prepares it

#include <cmath>
#include <filesystem>
#include <format>
#include <stdexcept>
#include <vector>

#include "Audio.h"

namespace namtrain
{
	// Training starts 13 s in, and the last 9 s are for validation, as in NAM's standard captures
	constexpr size_t NamTrainStartFrames = NamSampleRate * 13;
	constexpr size_t NamValidationFrames = NamSampleRate * 9;

	// The target is normalized to this RMS level over the training region, like NAM's normalize_joint_dataset_output
	constexpr double NamTargetNormalizeDb = -18.0;

	struct NamCapture
	{
		std::vector<float> Input;
		std::vector<float> Target;	// normalized: multiplied by TargetScale

		size_t TrainStart = 0;
		size_t TrainFrames = 0;
		size_t ValidationStart = 0;
		size_t ValidationFrames = 0;

		double TargetRMS = 0;	// the training region's RMS before normalization
		double TargetScale = 1;	// what the target was multiplied by. A model trained on it is undone with it at export.

		float* TrainInput() { return Input.data() + TrainStart; }
		float* TrainTarget() { return Target.data() + TrainStart; }
		float* ValidationInput() { return Input.data() + ValidationStart; }
		float* ValidationTarget() { return Target.data() + ValidationStart; }
	};

	// Reads a capture's input and target (mono, 48 kHz), splits it into training and validation regions and normalizes
	// the target (the input is left alone). The input may be longer than the target: the target's length is used.
	// Throws std::runtime_error with a readable message.
	inline NamCapture LoadNamCapture(const std::filesystem::path& inputPath, const std::filesystem::path& targetPath)
	{
		NamCapture capture;

		capture.Input = LoadMonoAudio(inputPath);
		capture.Target = LoadMonoAudio(targetPath);

		const size_t numFrames = capture.Target.size();

		if (capture.Input.size() < numFrames)
			throw std::runtime_error(std::format("{} ({} samples) is shorter than {} ({} samples)", PathToUtf8(inputPath), capture.Input.size(), PathToUtf8(targetPath), numFrames));

		if (numFrames <= (NamTrainStartFrames + NamValidationFrames))
			throw std::runtime_error(std::format("{} is {:.1f} s long: it needs to be longer than {} s (the first {} s are skipped, and the last {} s are for validation)", PathToUtf8(targetPath),
				(double)numFrames / NamSampleRate, (NamTrainStartFrames + NamValidationFrames) / NamSampleRate, NamTrainStartFrames / NamSampleRate, NamValidationFrames / NamSampleRate));

		capture.TrainStart = NamTrainStartFrames;
		capture.TrainFrames = numFrames - NamValidationFrames - NamTrainStartFrames;
		capture.ValidationStart = numFrames - NamValidationFrames;
		capture.ValidationFrames = NamValidationFrames;

		double targetSumSquares = 0;

		for (size_t i = 0; i < capture.TrainFrames; i++)
		{
			double sample = capture.Target[capture.TrainStart + i];

			targetSumSquares += sample * sample;
		}

		capture.TargetRMS = std::sqrt(targetSumSquares / (double)capture.TrainFrames);

		if (!(capture.TargetRMS > 0) || !std::isfinite(capture.TargetRMS))
			throw std::runtime_error("Training target is silent or contains invalid samples - cannot normalize");

		capture.TargetScale = std::pow(10.0, NamTargetNormalizeDb / 20.0) / capture.TargetRMS;

		for (size_t i = 0; i < numFrames; i++)
		{
			capture.Target[i] = (float)(capture.Target[i] * capture.TargetScale);
		}

		return capture;
	}
}
