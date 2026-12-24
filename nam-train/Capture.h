// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

// A capture (input and target audio) prepared for training the way NAM's trainer prepares it

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <iterator>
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

	// A number of frames at 48 kHz as the frames that take the same time at another sample rate
	constexpr size_t FramesAtRate(size_t frames, uint32_t sampleRate)
	{
		return (size_t)((((uint64_t)frames * sampleRate) + (NamSampleRate / 2)) / NamSampleRate);
	}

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
	inline CaptureRegions ResolveCaptureSections(const CaptureSection& train, const CaptureSection& validation, size_t numFrames, uint32_t sampleRate = NamSampleRate)
	{
		const double seconds = (double)numFrames / sampleRate;

		auto frameSeconds = [&](size_t frame) { return FormatSeconds((double)frame / sampleRate); };

		// An offset as a frame, a negative one from the end
		auto toFrame = [&](std::string_view name, double offset) -> size_t
		{
			const double frame = std::round(((offset < 0) ? (seconds + offset) : offset) * sampleRate);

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

	// NAM's standard (v3) input file has two blips (single-sample spikes) in silence, at 10.5 s and 11.5 s, for measuring
	// how far a capture lags behind it. These and the frames below are at 48 kHz: see FramesAtRate().
	constexpr size_t NamBlipFrames[] = { 504'000, 552'000 };

	// Silence before the first blip, where a capture's noise level is measured
	constexpr size_t NamBlipNoiseStart = 492'000;
	constexpr size_t NamBlipNoiseEnd = 498'000;

	// How far before and after each blip its response is looked for. After the second blip, there's silence for 0.6 s.
	constexpr size_t NamBlipLookBefore = 1'000;
	constexpr size_t NamBlipLookAfter = NamSampleRate / 2;

	constexpr size_t NamBlipsEnd = NamBlipFrames[1] + NamBlipLookAfter;

	// Resampling the input file adds ringing around the blips: up to 3 ms of it with SoX's resampler, less with others
	constexpr double NamBlipRingingSeconds = 0.005;

	// The ringing to allow for on each side of a blip. None at 48 kHz, where the file is used as it is.
	constexpr size_t NamBlipRingingFrames(uint32_t sampleRate)
	{
		return (sampleRate == NamSampleRate) ? 0 : (size_t)(NamBlipRingingSeconds * sampleRate);
	}

	// Responses to the two blips this far apart (or more) can't both be right, as in NAM's trainer
	constexpr size_t NamBlipMaxDisagreement = 20;

	// How far a capture lags behind its input: a number of samples (negative if it's ahead), or measured from the blips
	struct CaptureDelay
	{
		bool Auto = false;
		bool NeedBlips = false;	// for Auto: fail if the files don't have the blips, instead of using no delay
		int64_t Samples = 0;	// if not Auto
	};

	// The delay a capture was aligned by
	struct AppliedDelay
	{
		int64_t Samples = 0;
		std::optional<int64_t> Measured;	// where the blips' response starts, if it was measured
	};

	// Parses a delay: "auto" or a whole number of samples (spaces around it are ignored). Throws std::invalid_argument
	// with a readable message.
	inline CaptureDelay ParseCaptureDelay(std::string_view text)
	{
		text = TrimSpaces(text);

		CaptureDelay delay;

		if (text == "auto")
		{
			delay.Auto = true;

			return delay;
		}

		int32_t samples = 0;

		const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), samples);

		if ((error != std::errc()) || (end != (text.data() + text.size())))
			throw std::invalid_argument(std::format("\"{}\" should be a whole number of samples, or \"auto\"", text));

		delay.Samples = samples;

		return delay;
	}

	// Whether the input has the standard file's two blips, with silence around them (but for the ringing of a resampled file)
	inline bool HasNamBlips(const std::vector<float>& input, uint32_t sampleRate = NamSampleRate)
	{
		const size_t end = FramesAtRate(NamBlipsEnd, sampleRate);

		if (input.size() < end)
			return false;

		const size_t blips[] = { FramesAtRate(NamBlipFrames[0], sampleRate), FramesAtRate(NamBlipFrames[1], sampleRate) };
		const size_t ringing = NamBlipRingingFrames(sampleRate);

		const float blipLevel = std::min(std::abs(input[blips[0]]), std::abs(input[blips[1]]));

		if (!(blipLevel > 0.1f))
			return false;

		auto isNearBlip = [&](size_t frame)
		{
			return std::any_of(std::begin(blips), std::end(blips), [&](size_t blip) { return ((frame + ringing) >= blip) && (frame <= (blip + ringing)); });
		};

		for (size_t i = FramesAtRate(NamBlipNoiseStart, sampleRate); i < end; i++)
		{
			if (isNearBlip(i))
				continue;

			if (std::abs(input[i]) > (0.01f * blipLevel))
				return false;
		}

		return true;
	}

	// Measures how many samples after the input's blips the target's response to them starts. The input must have them
	// (HasNamBlips()), and the target be long enough to. Throws std::runtime_error if the response isn't clear.
	//
	// It's looked for around roughDelay: from NamBlipLookBefore before it to NamBlipLookAfter after.
	//
	// If the input was resampled, the response starts with the ringing before the blip, so the delay comes out a little
	// short. That's the safe side: it leaves some delay, where too long would have the model predict its input.
	inline int64_t MeasureBlipDelay(const std::vector<float>& target, uint32_t sampleRate = NamSampleRate, int64_t roughDelay = 0)
	{
		const int64_t noiseStart = (int64_t)FramesAtRate(NamBlipNoiseStart, sampleRate) + roughDelay;
		const int64_t noiseEnd = (int64_t)FramesAtRate(NamBlipNoiseEnd, sampleRate) + roughDelay;

		if ((noiseStart < 0) || (((int64_t)FramesAtRate(NamBlipsEnd, sampleRate) + roughDelay) > (int64_t)target.size()))
			throw std::runtime_error("the output doesn't cover the blips");

		float noisePeak = 0;

		for (int64_t i = noiseStart; i < noiseEnd; i++)
			noisePeak = std::max(noisePeak, std::abs(target[i]));

		// Well above the noise's peak: many more samples are searched than it's measured over, so some of the noise there
		// is likely to be a little louder
		const float threshold = (1.5f * noisePeak) + 0.0003f;

		int64_t delays[2] = {};

		for (size_t blip = 0; blip < 2; blip++)
		{
			const size_t blipFrame = FramesAtRate(NamBlipFrames[blip], sampleRate);
			const size_t start = (size_t)((int64_t)(blipFrame - FramesAtRate(NamBlipLookBefore, sampleRate)) + roughDelay);
			const size_t end = (size_t)((int64_t)(blipFrame + FramesAtRate(NamBlipLookAfter, sampleRate)) + roughDelay);

			size_t frame = start;

			while ((frame < end) && !(std::abs(target[frame]) > threshold))
				frame++;

			if (frame == end)
				throw std::runtime_error(std::format("the output has no clear response to blip {} (at {} s)", blip + 1, FormatSeconds((double)NamBlipFrames[blip] / NamSampleRate)));

			if (frame == start)
				throw std::runtime_error(std::format("the output isn't silent before blip {} (at {} s)", blip + 1, FormatSeconds((double)NamBlipFrames[blip] / NamSampleRate)));

			delays[blip] = (int64_t)frame - (int64_t)blipFrame;
		}

		if (std::abs(delays[0] - delays[1]) >= (int64_t)FramesAtRate(NamBlipMaxDisagreement, sampleRate))
			throw std::runtime_error(std::format("the two blips give different delays ({} and {} samples)", delays[0], delays[1]));

		// Noise can hide the start of a response, which makes it seem later than it is
		return std::min(delays[0], delays[1]);
	}

	// Audio's level (dB) in each hop of hopFrames, down to 60 dB below its loudest, so silence and quiet noise are alike
	inline std::vector<float> LevelEnvelope(const std::vector<float>& audio, size_t hopFrames)
	{
		std::vector<float> levels(audio.size() / hopFrames);

		float loudest = -200.0f;

		for (size_t hop = 0; hop < levels.size(); hop++)
		{
			double sumSquares = 0;

			for (size_t i = hop * hopFrames; i < ((hop + 1) * hopFrames); i++)
				sumSquares += (double)audio[i] * audio[i];

			levels[hop] = (float)(10.0 * std::log10((sumSquares / (double)hopFrames) + 1e-20));

			loudest = std::max(loudest, levels[hop]);
		}

		for (float& level : levels)
			level = std::max(level, loudest - 60.0f);

		return levels;
	}

	// Finds roughly (within about 10 ms) how many samples the target lags behind the input, whatever it is, by matching how their
	// levels go up and down. Only good for knowing where to look for the blips' response: an amp changes the levels, and its
	// filtering would count as delay. Only looks at delays where the target covers the blips, and at least half of the shorter
	// of the two overlaps (the standard input ends with the same signal it starts with). Nothing if there is no such delay.
	inline std::optional<int64_t> FindRoughDelay(const std::vector<float>& input, const std::vector<float>& target, uint32_t sampleRate = NamSampleRate)
	{
		const size_t hopFrames = sampleRate / 100;

		const std::vector<float> inputLevels = LevelEnvelope(input, hopFrames);
		const std::vector<float> targetLevels = LevelEnvelope(target, hopFrames);

		const int64_t inputHops = (int64_t)inputLevels.size();
		const int64_t targetHops = (int64_t)targetLevels.size();
		const int64_t minOverlap = std::max<int64_t>(std::min(inputHops, targetHops) / 2, 2);

		const int64_t firstLag = -(int64_t)(FramesAtRate(NamBlipNoiseStart, sampleRate) / hopFrames);
		const int64_t lastLag = targetHops - (int64_t)(FramesAtRate(NamBlipsEnd, sampleRate) / hopFrames);

		std::optional<int64_t> bestLag;
		double bestCorrelation = 0;

		for (int64_t lag = firstLag; lag <= lastLag; lag++)
		{
			const int64_t start = std::max<int64_t>(0, -lag);
			const int64_t end = std::min(inputHops, targetHops - lag);
			const double count = (double)(end - start);

			if ((end - start) < minOverlap)
				continue;

			double inputSum = 0;
			double targetSum = 0;
			double inputSquares = 0;
			double targetSquares = 0;
			double products = 0;

			for (int64_t hop = start; hop < end; hop++)
			{
				const double x = inputLevels[hop];
				const double y = targetLevels[hop + lag];

				inputSum += x;
				targetSum += y;
				inputSquares += x * x;
				targetSquares += y * y;
				products += x * y;
			}

			const double inputVariance = inputSquares - (inputSum * inputSum / count);
			const double targetVariance = targetSquares - (targetSum * targetSum / count);

			if (!(inputVariance > 0) || !(targetVariance > 0))
				continue;

			const double correlation = (products - (inputSum * targetSum / count)) / std::sqrt(inputVariance * targetVariance);

			if (correlation > bestCorrelation)
			{
				bestCorrelation = correlation;
				bestLag = lag;
			}
		}

		if (!bestLag)
			return std::nullopt;

		return *bestLag * (int64_t)hopFrames;
	}

	// How much before a rough delay to look for the blips: an amp's decay can make it come out late
	constexpr size_t NamRoughDelayMargin = NamSampleRate / 20;

	// Measures the target's delay from the blips: first around no delay, where nearly all captures are, then around wherever
	// the rest of the capture lines up. Throws std::runtime_error if neither gives a clear one, saying why the first didn't.
	inline int64_t MeasureCaptureDelay(const std::vector<float>& input, const std::vector<float>& target, uint32_t sampleRate = NamSampleRate)
	{
		std::string error;

		try
		{
			return MeasureBlipDelay(target, sampleRate);
		}
		catch (const std::runtime_error& e)
		{
			error = e.what();
		}

		if (const std::optional<int64_t> roughDelay = FindRoughDelay(input, target, sampleRate))
		{
			try
			{
				return MeasureBlipDelay(target, sampleRate, *roughDelay - (int64_t)FramesAtRate(NamRoughDelayMargin, sampleRate));
			}
			catch (const std::runtime_error&)
			{
			}
		}

		throw std::runtime_error(error);
	}

	// Works out the delay to align a capture by. Throws std::runtime_error with a readable message if it should be
	// measured but can't be.
	inline AppliedDelay ResolveCaptureDelay(const CaptureDelay& delay, const std::vector<float>& input, const std::vector<float>& target, uint32_t sampleRate = NamSampleRate)
	{
		AppliedDelay applied;

		if (!delay.Auto)
		{
			applied.Samples = delay.Samples;

			return applied;
		}

		if (!HasNamBlips(input, sampleRate) || (target.size() < FramesAtRate(NamBlipsEnd, sampleRate)))
		{
			if (delay.NeedBlips)
				throw std::runtime_error("Can't measure the capture's delay: that needs NAM's standard (v3) input file, with blips at 10.5 s and 11.5 s, and an output of at least 12 s. Give the delay with --delay <samples>");

			return applied;
		}

		try
		{
			applied.Measured = MeasureCaptureDelay(input, target, sampleRate);
		}
		catch (const std::runtime_error& e)
		{
			throw std::runtime_error(std::format("Can't measure the capture's delay: {}. Check that the output is a capture of this input, or give the delay with --delay <samples> (0 if they're already aligned)", e.what()));
		}

		// One sample less than measured, as in NAM's trainer: a model can't predict its input, so it's better to leave a
		// sample of delay than to remove one too many. An aligned capture is left as it is.
		applied.Samples = (*applied.Measured == 0) ? 0 : (*applied.Measured - 1);

		return applied;
	}

	// The delay for printing: "1023 samples (measured 1024, less 1 for safety)"
	inline std::string DescribeDelay(const CaptureDelay& delay, const AppliedDelay& applied, uint32_t sampleRate = NamSampleRate)
	{
		std::string text = std::format("{} samples", applied.Samples);

		if (!delay.Auto)
			return text;

		if (!applied.Measured)
			return text + " (not measured: the files don't have the standard NAM input's blips. If the output lags, give --delay <samples>)";

		if (*applied.Measured == applied.Samples)
			return text + " (measured)";

		text += std::format(" (measured {}, less 1 for safety)", *applied.Measured);

		// Within a resampled input's ringing, being ahead means nothing
		if (*applied.Measured < -(int64_t)NamBlipRingingFrames(sampleRate))
			text += ". The output is ahead of the input, which is unusual: check that they're the right files";

		return text;
	}

	// The length a capture's sections are worked out for: up to where its input or its target ends. A target can be longer than
	// its input (a recording with a tail, say), and the default validation section counts back from the end. One that's ahead
	// of its input (a recording started late) ends that much later in it. One that lags isn't shortened by its delay, so the
	// sections of a capture as long as its input are where they'd be without it.
	inline size_t CaptureFrames(size_t inputFrames, size_t targetFrames, int64_t delay)
	{
		return std::min(inputFrames, targetFrames + (size_t)std::max<int64_t>(-delay, 0));
	}

	// Moves the target earlier by delay samples (later if it's negative), so it lines up with the input, then drops what's past
	// the input's end (in that order: the end of a late target is still the input's). Sections stay at the same place in the
	// input: regions, worked out for CaptureFrames(), lose only the part the moved target no longer covers. Returns how many
	// samples a target longer than the input had past its end. Throws std::runtime_error with a readable message if there's
	// nothing left of a section.
	inline size_t AlignTarget(std::vector<float>& target, CaptureRegions& regions, int64_t delay, size_t inputFrames)
	{
		const size_t targetFrames = target.size();
		const size_t numFrames = CaptureFrames(inputFrames, targetFrames, delay);
		const size_t distance = (size_t)std::abs(delay);

		if (distance >= targetFrames)
			throw std::runtime_error(std::format("The delay ({} samples) is longer than the output ({} samples)", delay, targetFrames));

		size_t coveredStart = 0;

		if (delay >= 0)
		{
			target.erase(target.begin(), target.begin() + distance);
		}
		else
		{
			target.insert(target.begin(), distance, 0.0f);

			coveredStart = distance;
		}

		const size_t extraFrames = ((targetFrames > inputFrames) && (target.size() > inputFrames)) ? (target.size() - inputFrames) : 0;

		if (target.size() > numFrames)
			target.resize(numFrames);

		const size_t coveredEnd = target.size();

		for (auto [start, end] : { std::pair { &regions.TrainStart, &regions.TrainEnd }, std::pair { &regions.ValidationStart, &regions.ValidationEnd } })
		{
			*start = std::max(*start, coveredStart);
			*end = std::min(*end, coveredEnd);

			if (*end <= *start)
				throw std::runtime_error(std::format("The delay ({} samples) leaves nothing of the {} section", delay, (start == &regions.TrainStart) ? "training" : "validation"));
		}

		return extraFrames;
	}

	// More than this past the input's end may mean they're the wrong files. NAM's trainer refuses it.
	constexpr double NamMaxExtraSeconds = 1.0;

	// The samples AlignTarget() dropped, for printing: "the output's last 24000 samples (0.5 s), past the end of the input".
	// Empty under a millisecond: a late capture usually has a sample left, as it's aligned by one less than its delay.
	inline std::string DescribeExtra(size_t extraFrames, uint32_t sampleRate = NamSampleRate)
	{
		const double seconds = (double)extraFrames / sampleRate;

		if (seconds < 0.001)
			return {};

		std::string text = std::format("the output's last {} samples ({} s), past the end of the input", extraFrames, FormatSeconds(seconds));

		if (seconds > NamMaxExtraSeconds)
			text += ". That's a lot: check that they're the right files";

		return text;
	}

	// The target is normalized to this RMS level over the training region, like NAM's normalize_joint_dataset_output
	constexpr double NamTargetNormalizeDb = -18.0;

	struct NamCapture
	{
		std::vector<float> Input;
		std::vector<float> Target;	// aligned with the input, and normalized: multiplied by TargetScale

		AppliedDelay Delay;	// what the target was aligned by
		size_t ExtraFrames = 0;	// what the target had past the input's end, dropped

		size_t TrainStart = 0;
		size_t TrainFrames = 0;
		size_t ValidationStart = 0;
		size_t ValidationFrames = 0;

		uint32_t SampleRate = NamSampleRate;

		double TargetRMS = 0;	// the training region's RMS before normalization
		double TargetScale = 1;	// what the target was multiplied by. A model trained on it is undone with it at export.

		float* TrainInput() { return Input.data() + TrainStart; }
		float* TrainTarget() { return Target.data() + TrainStart; }
		float* ValidationInput() { return Input.data() + ValidationStart; }
		float* ValidationTarget() { return Target.data() + ValidationStart; }
	};

	// A capture from its input and target (mono, both at sampleRate), split into the given training and validation sections, with
	// the target moved earlier by the delay and normalized (the input is left alone). Either can be longer than the other: what
	// both cover is used. targetName is the target's name in messages. Throws std::runtime_error with a readable message.
	inline NamCapture MakeNamCapture(std::vector<float> input, std::vector<float> target, const std::string& targetName, const CaptureSection& trainSection,
		const CaptureSection& validationSection, const CaptureDelay& delay = {}, uint32_t sampleRate = NamSampleRate)
	{
		NamCapture capture;

		capture.SampleRate = sampleRate;

		capture.Input = std::move(input);
		capture.Target = std::move(target);

		capture.Delay = ResolveCaptureDelay(delay, capture.Input, capture.Target, sampleRate);

		const size_t numFrames = CaptureFrames(capture.Input.size(), capture.Target.size(), capture.Delay.Samples);

		CaptureRegions regions;

		try
		{
			regions = ResolveCaptureSections(trainSection, validationSection, numFrames, sampleRate);
		}
		catch (const std::runtime_error& e)
		{
			throw std::runtime_error(std::format("{} ({} s): {}", targetName, FormatSeconds((double)numFrames / sampleRate), e.what()));
		}

		capture.ExtraFrames = AlignTarget(capture.Target, regions, capture.Delay.Samples, capture.Input.size());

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

		for (float& sample : capture.Target)
			sample = (float)(sample * capture.TargetScale);

		return capture;
	}

	// Throws std::runtime_error if a capture's input and target files have different sample rates
	inline void CheckSameSampleRate(const std::filesystem::path& inputPath, const MonoAudio& input, const std::filesystem::path& targetPath, const MonoAudio& target)
	{
		if (input.SampleRate != target.SampleRate)
			throw std::runtime_error(std::format("{} has a sample rate of {} Hz, but {} has {} Hz: they should be the same", PathToUtf8(inputPath), input.SampleRate, PathToUtf8(targetPath), target.SampleRate));
	}

	// Reads a capture's input and target files, which can have any sample rate as long as it's the same: see MakeNamCapture()
	inline NamCapture LoadNamCapture(const std::filesystem::path& inputPath, const std::filesystem::path& targetPath, const CaptureSection& trainSection, const CaptureSection& validationSection,
		const CaptureDelay& delay = {})
	{
		MonoAudio input = ReadMonoAudio(inputPath);
		MonoAudio target = ReadMonoAudio(targetPath);

		CheckSameSampleRate(inputPath, input, targetPath, target);

		return MakeNamCapture(std::move(input.Samples), std::move(target.Samples), PathToUtf8(targetPath), trainSection, validationSection, delay, input.SampleRate);
	}

	// NAM's standard layout (NamTrainSection and NamValidationSection)
	inline NamCapture LoadNamCapture(const std::filesystem::path& inputPath, const std::filesystem::path& targetPath)
	{
		return LoadNamCapture(inputPath, targetPath, ParseCaptureSection(NamTrainSection), ParseCaptureSection(NamValidationSection));
	}
}
