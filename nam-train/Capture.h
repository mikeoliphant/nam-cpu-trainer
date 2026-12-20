// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

// A capture (input and target audio) prepared for training the way NAM's trainer prepares it

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "Audio.h"

namespace namtrain
{
	// Training starts 13 s in, and the last 9 s are for validation, as in NAM's standard captures
	constexpr size_t NamTrainStartFrames = NamSampleRate * 13;
	constexpr size_t NamValidationFrames = NamSampleRate * 9;

	// The length of NAM's standard (v3) input file: 190 s
	constexpr size_t NamStandardInputFrames = 9'120'000;

	// A section of a capture, as "start:end" in seconds (like "13:", "-9:" or "0:9.5"). Either side can be left out. A
	// negative offset counts back from the end of the capture. A section with no start starts at the start of the
	// capture, or at the end of the other section if that comes before it. One with no end ends at the end of the
	// capture, or at the start of the other section if that comes after it.
	struct CaptureSection
	{
		std::optional<double> Start;	// seconds
		std::optional<double> End;
	};

	// NAM's standard layout: training from 13 s to the validation section, validation the last 9 s
	inline constexpr std::string_view NamTrainSection = "13:";
	inline constexpr std::string_view NamValidationSection = "-9:";

	// Seconds with up to 3 decimals, without trailing zeros ("13", "9.5", "100.05")
	inline std::string FormatSeconds(double seconds)
	{
		std::string text = std::format("{:.3f}", seconds);

		text.erase(text.find_last_not_of('0') + 1);

		if (text.back() == '.')
			text.pop_back();

		return text;
	}

	// Text without the spaces around it
	inline std::string_view TrimSpaces(std::string_view text)
	{
		const size_t first = text.find_first_not_of(' ');

		if (first == std::string_view::npos)
			return {};

		return text.substr(first, text.find_last_not_of(' ') - first + 1);
	}

	// Parses a "start:end" section (spaces around it are ignored). Throws std::invalid_argument with a readable message.
	inline CaptureSection ParseCaptureSection(std::string_view text)
	{
		text = TrimSpaces(text);

		const size_t colon = text.find(':');

		if ((colon == std::string_view::npos) || (text.find(':', colon + 1) != std::string_view::npos))
			throw std::invalid_argument(std::format("\"{}\" should be start:end in seconds, either of them left out (like \"13:\", \"-9:\" or \"0:9.5\")", text));

		auto parseOffset = [&](std::string_view offset) -> std::optional<double>
		{
			if (offset.empty())
				return std::nullopt;

			// std::strtod, not std::from_chars: macOS only has the floating-point from_chars from macOS 26. It needs a
			// terminated string, and reads "." as the decimal point since the program keeps the "C" locale.
			const std::string offsetString(offset);

			char* end = nullptr;

			const double seconds = std::strtod(offsetString.c_str(), &end);

			if ((end != (offsetString.c_str() + offsetString.size())) || !std::isfinite(seconds))
				throw std::invalid_argument(std::format("\"{}\" in \"{}\" isn't a number of seconds", offset, text));

			return seconds;
		};

		CaptureSection section { parseOffset(text.substr(0, colon)), parseOffset(text.substr(colon + 1)) };

		if (!section.Start && !section.End)
			throw std::invalid_argument(std::format("\"{}\" needs a start, an end or both", text));

		return section;
	}

	// The frames a capture's training and validation sections cover, from start (included) to end (excluded)
	struct CaptureRegions
	{
		size_t TrainStart = 0;
		size_t TrainEnd = 0;
		size_t ValidationStart = 0;
		size_t ValidationEnd = 0;
	};

	// Works out where the training and validation sections are in a capture numFrames long. Either can come first.
	// Throws std::runtime_error with a readable message if they don't fit in it, are empty or overlap.
	inline CaptureRegions ResolveCaptureSections(const CaptureSection& train, const CaptureSection& validation, size_t numFrames)
	{
		const double seconds = (double)numFrames / NamSampleRate;

		auto frameSeconds = [](size_t frame) { return FormatSeconds((double)frame / NamSampleRate); };

		// An offset as a frame, a negative one from the end
		auto toFrame = [&](std::string_view name, double offset) -> size_t
		{
			const double frame = std::round(((offset < 0) ? (seconds + offset) : offset) * NamSampleRate);

			if ((frame < 0) || (frame > (double)numFrames))
				throw std::runtime_error(std::format("The {} section's {} s is outside the {} s capture", name, FormatSeconds(offset), FormatSeconds(seconds)));

			return (size_t)frame;
		};

		struct Section
		{
			std::string_view Name;
			std::optional<size_t> Start;
			std::optional<size_t> End;
		};

		Section trainSection { "training" };
		Section validationSection { "validation" };

		for (auto [section, given] : { std::pair { &trainSection, &train }, std::pair { &validationSection, &validation } })
		{
			if (given->Start)
				section->Start = toFrame(section->Name, *given->Start);

			if (given->End)
				section->End = toFrame(section->Name, *given->End);
		}

		// Which comes first, by the point each is known by (its start, or its end if it has no start). At the same point,
		// one known by its end comes before one known by its start.
		auto knownPoint = [](const Section& section) { return section.Start ? *section.Start : *section.End; };

		const size_t trainPoint = knownPoint(trainSection);
		const size_t validationPoint = knownPoint(validationSection);

		const bool trainFirst = (trainPoint < validationPoint) || ((trainPoint == validationPoint) && !trainSection.Start);

		Section& first = trainFirst ? trainSection : validationSection;
		Section& second = trainFirst ? validationSection : trainSection;

		if (!first.Start)
			first.Start = 0;

		if (!second.End)
			second.End = numFrames;

		if (!first.End && !second.Start)
			throw std::runtime_error(std::format("The {} section has no end and the {} section after it no start: give one of them", first.Name, second.Name));

		if (!first.End)
			first.End = second.Start;

		if (!second.Start)
			second.Start = first.End;

		for (const Section* section : { &first, &second })
		{
			if (*section->End <= *section->Start)
				throw std::runtime_error(std::format("The {} section ({} s to {} s) is empty", section->Name, frameSeconds(*section->Start), frameSeconds(*section->End)));
		}

		if (*first.End > *second.Start)
			throw std::runtime_error(std::format("The {} section ({} s to {} s) and the {} section ({} s to {} s) overlap", first.Name, frameSeconds(*first.Start), frameSeconds(*first.End),
				second.Name, frameSeconds(*second.Start), frameSeconds(*second.End)));

		return { *trainSection.Start, *trainSection.End, *validationSection.Start, *validationSection.End };
	}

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

	// A capture from its input and target (mono, 48 kHz), split into the given training and validation sections, with
	// the target normalized (the input is left alone). The input may be longer than the target: the target's length is
	// used. targetName is the target's name in messages. Throws std::runtime_error with a readable message.
	inline NamCapture MakeNamCapture(std::vector<float> input, std::vector<float> target, const std::string& targetName, const CaptureSection& trainSection,
		const CaptureSection& validationSection)
	{
		NamCapture capture;

		capture.Input = std::move(input);
		capture.Target = std::move(target);

		const size_t numFrames = capture.Target.size();

		if (capture.Input.size() < numFrames)
			throw std::runtime_error(std::format("The input ({} samples) is shorter than {} ({} samples)", capture.Input.size(), targetName, numFrames));

		CaptureRegions regions;

		try
		{
			regions = ResolveCaptureSections(trainSection, validationSection, numFrames);
		}
		catch (const std::runtime_error& e)
		{
			throw std::runtime_error(std::format("{} ({} s): {}", targetName, FormatSeconds((double)numFrames / NamSampleRate), e.what()));
		}

		capture.TrainStart = regions.TrainStart;
		capture.TrainFrames = regions.TrainEnd - regions.TrainStart;
		capture.ValidationStart = regions.ValidationStart;
		capture.ValidationFrames = regions.ValidationEnd - regions.ValidationStart;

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

	// Reads a capture's input and target files: see MakeNamCapture()
	inline NamCapture LoadNamCapture(const std::filesystem::path& inputPath, const std::filesystem::path& targetPath, const CaptureSection& trainSection, const CaptureSection& validationSection)
	{
		std::vector<float> input = LoadMonoAudio(inputPath);
		std::vector<float> target = LoadMonoAudio(targetPath);

		if (input.size() < target.size())
			throw std::runtime_error(std::format("{} ({} samples) is shorter than {} ({} samples)", PathToUtf8(inputPath), input.size(), PathToUtf8(targetPath), target.size()));

		return MakeNamCapture(std::move(input), std::move(target), PathToUtf8(targetPath), trainSection, validationSection);
	}

	// NAM's standard layout (NamTrainSection and NamValidationSection)
	inline NamCapture LoadNamCapture(const std::filesystem::path& inputPath, const std::filesystem::path& targetPath)
	{
		return LoadNamCapture(inputPath, targetPath, ParseCaptureSection(NamTrainSection), ParseCaptureSection(NamValidationSection));
	}
}
