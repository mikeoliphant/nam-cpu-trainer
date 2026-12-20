// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "NeuralModel.h"
#include "argparse.hpp"
#include "json.hpp"
#include "Audio.h"
#include "Capture.h"
#include "CommandLine.h"
#include "FadeTest.h"
#include "Loss.h"
#include "LossSpec.h"
#include "MrStft.h"

// How far the capture's level is above the level the trainer normalizes its target to, in dB, measured from start to
// end (the training section, where the trainer measures it)
static double GetLevelAboveNormalizedDb(const std::vector<float>& capture, size_t start, size_t end)
{
	double sumSquares = 0;

	for (size_t i = start; i < end; i++)
		sumSquares += (double)capture[i] * capture[i];

	const double rms = std::sqrt(sumSquares / (double)(end - start));

	if (!(rms > 0) || !std::isfinite(rms))
		throw std::runtime_error("The output is silent or contains invalid samples");

	return (20.0 * std::log10(rms)) - namtrain::NamTargetNormalizeDb;
}

// The model's MR-STFT settings in training, from the loss that nam-cpu-trainer and hypertrainer save in its metadata.
// Nothing if it has none, or wasn't trained with MR-STFT.
static std::optional<cpugrad::LossTerm> ReadTrainedMrStft(const std::filesystem::path& namPath)
{
	std::ifstream stream(namPath);

	const nlohmann::json file = nlohmann::json::parse(stream);

	if (!file.contains("metadata") || !file["metadata"].is_object())
		return std::nullopt;

	const nlohmann::json& metadata = file["metadata"];

	for (const char* trainerKey : { "nam_cpu_trainer", "hypertrainer" })
	{
		if (!metadata.contains(trainerKey) || !metadata[trainerKey].contains("loss"))
			continue;

		const std::string lossStr = metadata[trainerKey]["loss"].get<std::string>();

		for (cpugrad::LossTerm& term : cpugrad::ParseLossSpec(lossStr))
		{
			if ((term.Name != "mrstft") || (term.Weight == 0))
				continue;

			// Saved losses have every parameter, so one without a floor is from before there was one
			if (lossStr.find("floor=") == std::string::npos)
				term.Params["floor"] = MrStftNoFloorDb;

			return term;
		}
	}

	return std::nullopt;
}

// Prints the delay, MSE, ESR and MR-STFT of a model's output against the capture over numFrames from offset. MR-STFT is
// given as auraloss computes it, and also with the settings the model was trained with, if they're known. The trained
// floor is for a target at the trainer's normalized level, which the capture is levelDb above.
static void EvaluateModel(NeuralAudio::NeuralModel& model, const std::vector<float>& inData, const std::vector<float>& targetData, size_t offset, size_t numFrames, const std::optional<cpugrad::LossTerm>& trainedMrStft, double levelDb)
{
	const float* input = inData.data() + offset;
	const float* target = targetData.data() + offset;

	// Delays up to 128 samples either way, where the shifted target stays inside the capture (at its start or end, the
	// target can't be shifted past it)
	const int minDelayTried = (int)std::max<int64_t>(-128, (int64_t)(offset + numFrames) - (int64_t)targetData.size());
	const int maxDelayTried = (int)std::min<int64_t>(127, (int64_t)offset);

	std::vector<float> namOutput(numFrames);

	model.Process(input, namOutput.data(), numFrames);

	MSELossT<float> mseLoss;

	int minDelay = 0;
	double minMSEErr = std::numeric_limits<double>::max();

	for (int delay = minDelayTried; delay <= maxDelayTried; delay++)
	{
		double delayErr = mseLoss.GetMeanLoss(namOutput.data(), target - delay, numFrames);

		if (delayErr < minMSEErr)
		{
			minMSEErr = delayErr;
			minDelay = delay;
		}
	}

	std::cout << "Delay samples: " << minDelay << std::endl;

	std::cout << "MSE: " << std::format("{:.8f}", minMSEErr) << std::endl;

	ESRLossT<float> esrLoss;

	double esrErr = esrLoss.GetMeanLoss(namOutput.data(), target - minDelay, numFrames);

	std::cout << "ESR: " << std::format("{:.8f}", esrErr) << std::endl;

	MultiResolutionStftLossT<float> mrstftLoss;
	mrstftLoss.SetWeights(1.0, 1.0);	// full auraloss-style MRSTFT (SC + log-mag) for comparability

	double mrstftErr = mrstftLoss.GetMeanLoss(namOutput.data(), target - minDelay, numFrames);

	std::cout << "MR-STFT: " << std::format("{:.8f}", mrstftErr) << std::endl;

	if (trainedMrStft)
	{
		const double specWeight = trainedMrStft->Params.at("sc");
		const double logMagWeight = trainedMrStft->Params.at("logmag");
		const double floorDb = trainedMrStft->Params.at("floor");

		mrstftLoss.SetWeights(specWeight, logMagWeight);
		mrstftLoss.SetFloor(floorDb + levelDb);

		double trainedErr = mrstftLoss.GetMeanLoss(namOutput.data(), target - minDelay, numFrames);

		std::cout << "Trained MR-STFT (" << std::format("sc={:g} logmag={:g} floor={:g}", specWeight, logMagWeight, floorDb) << "): " << std::format("{:.8f}", trainedErr) << std::endl;
	}
}

// Prints how much zippering the model adds to slowly fading notes (see FadeTest.h). Lower is smoother.
static void EvaluateFades(NeuralAudio::NeuralModel& model)
{
	const nameval::FadeTest::Result result = nameval::FadeTest::Run(model);

	std::string notes;

	for (size_t i = 0; i < result.NoteDb.size(); i++)
		notes += std::format("{}{:g} Hz: {:.1f}", (i > 0) ? ", " : "", nameval::FadeTest::NoteFrequencies[i], result.NoteDb[i]);

	std::cout << "Zippering: " << std::format("{:.1f} dB ({})", result.MeanDb, notes) << std::endl;
}

// Writes mono 32-bit float samples as a WAV file
static void WriteFloatWav(const std::filesystem::path& path, const std::vector<float>& samples, uint32_t sampleRate)
{
	std::ofstream stream(path, std::ios::binary);

	if (!stream)
		throw std::runtime_error(std::format("Couldn't create {}", path.string()));

	auto write32 = [&](uint32_t value) { stream.write(reinterpret_cast<const char*>(&value), 4); };
	auto write16 = [&](uint16_t value) { stream.write(reinterpret_cast<const char*>(&value), 2); };

	const uint32_t dataBytes = (uint32_t)(samples.size() * sizeof(float));

	stream.write("RIFF", 4);
	write32(36 + dataBytes);
	stream.write("WAVE", 4);

	stream.write("fmt ", 4);
	write32(16);
	write16(3);		// IEEE float
	write16(1);		// mono
	write32(sampleRate);
	write32(sampleRate * sizeof(float));
	write16(sizeof(float));
	write16(32);

	stream.write("data", 4);
	write32(dataBytes);
	stream.write(reinterpret_cast<const char*>(samples.data()), dataBytes);

	if (!stream)
		throw std::runtime_error(std::format("Couldn't write {}", path.string()));
}

static std::unique_ptr<NeuralAudio::NeuralModel> LoadModel(const std::filesystem::path& namPath, float quality)
{
	NeuralAudio::NeuralModelLoader loader;

	// For a packed model, NeuralAudio uses this to pick which of its models is active
	loader.SetDefaultQualityScaleFactor(quality);

	std::unique_ptr<NeuralAudio::NeuralModel> model(loader.CreateFromFile(namPath));

	if (!model)
		throw std::runtime_error(std::format("Couldn't load {}", namPath.string()));

	return model;
}

int main(int argc, char* argv[])
{
	argparse::ArgumentParser program("nam-eval", NCT_VERSION_STRING);

	program.add_argument("-n", "--nam")
		.nargs(1)
		.required()
		.metavar("<model.nam>")
		.help("NAM model to evaluate");

	program.add_argument("-i", "--input")
		.nargs(1)
		.required()
		.metavar("<input.wav>")
		.help("Input .wav file used for the capture");

	program.add_argument("-o", "--output")
		.nargs(1)
		.metavar("<output.wav>")
		.help("Output (captured) .wav file: evaluates the model over its validation section (the last 9 s by default), and measures its zippering on slowly fading notes");

	program.add_argument("-r", "--render")
		.nargs(1)
		.metavar("<render.wav>")
		.help("Writes the model's output over the whole input (from a prewarmed start) as a 32-bit float .wav file");

	program.add_argument("--train-section")
		.default_value(std::string(namtrain::NamTrainSection))
		.nargs(1)
		.metavar("<start:end>")
		.help("The capture's training section, as nam-cpu-trainer's --train-section. The output's level is measured over it, as the trainer measures it to normalize its target");

	program.add_argument("--validation-section")
		.default_value(std::string(namtrain::NamValidationSection))
		.nargs(1)
		.metavar("<start:end>")
		.help("The section of the capture to evaluate the model over, as nam-cpu-trainer's --validation-section. Without either section option, an output of 22 s or less is evaluated over its last 9 s, with the level measured over all of it");

	program.add_argument("-q", "--quality")
		.default_value(1.0f)
		.nargs(1)
		.metavar("<0-1>")
		.help("Quality setting, which picks the model used from a packed model (as a player's setting would)")
		.scan<'g', float>();

	try
	{
		program.parse_args(namtrain::ArgumentsWithDashValues(argc, argv, { "--train-section", "--validation-section" }));
	}
	catch (const std::exception& e)
	{
		std::cerr << std::endl << "Commandline parse error: " << e.what() << std::endl << std::endl;
		std::cerr << program;

		return 1;
	}
	catch (...)
	{
		std::cerr << std::endl << "Commandline parse error" << std::endl << std::endl;

		std::cerr << program;

		return 1;
	}

	if (!program.is_used("--output") && !program.is_used("--render"))
	{
		std::cerr << "Give an output file to evaluate against (-o), a file to render to (-r), or both" << std::endl << std::endl;
		std::cerr << program;

		return 1;
	}

	std::filesystem::path namPath = program.get("--nam");
	std::filesystem::path inputPath = program.get("--input");
	float quality = program.get<float>("--quality");

	// A value starting with "-" has a space before it (ArgumentsWithDashValues), which ParseCaptureSection() ignores
	namtrain::CaptureSection trainSection;
	namtrain::CaptureSection validationSection;

	for (auto [option, section] : { std::pair { "--train-section", &trainSection }, std::pair { "--validation-section", &validationSection } })
	{
		try
		{
			*section = namtrain::ParseCaptureSection(program.get(option));
		}
		catch (const std::exception& e)
		{
			std::cerr << "Invalid " << option << ": " << e.what() << std::endl;

			return 1;
		}
	}

	const bool sectionsGiven = program.is_used("--train-section") || program.is_used("--validation-section");

	try
	{
		std::vector<float> inData = namtrain::LoadMonoAudio(inputPath);

		// Each gets its own model, so neither's state carries into the other
		if (program.is_used("--render"))
		{
			std::filesystem::path renderPath = program.get("--render");

			auto model = LoadModel(namPath, quality);

			std::vector<float> rendered(inData.size());

			model->Process(inData.data(), rendered.data(), inData.size());

			WriteFloatWav(renderPath, rendered, namtrain::NamSampleRate);

			std::cout << "Rendered " << inData.size() << " samples to " << renderPath.string() << std::endl;
		}

		if (program.is_used("--output"))
		{
			std::filesystem::path capturePath = program.get("--output");

			std::vector<float> targetData = namtrain::LoadMonoAudio(capturePath);

			const size_t numFrames = targetData.size();

			if (inData.size() < numFrames)
			{
				std::cerr << "The input must be at least as long as the output" << std::endl;

				return 1;
			}

			namtrain::CaptureRegions regions;

			if (!sectionsGiven && (numFrames <= (namtrain::NamTrainStartFrames + namtrain::NamValidationFrames)))
			{
				// Too short for NAM's standard layout (like AmpCreator's short rigs): the last 9 s, with the level measured
				// over the whole capture
				if (numFrames < namtrain::NamValidationFrames)
				{
					std::cerr << "The output must be at least 9 s long" << std::endl;

					return 1;
				}

				regions = { 0, numFrames, numFrames - namtrain::NamValidationFrames, numFrames };
			}
			else
			{
				try
				{
					regions = namtrain::ResolveCaptureSections(trainSection, validationSection, numFrames);
				}
				catch (const std::runtime_error& e)
				{
					std::cerr << namtrain::PathToUtf8(capturePath) << " (" << namtrain::FormatSeconds((double)numFrames / namtrain::NamSampleRate) << " s): " << e.what() << std::endl;

					return 1;
				}
			}

			const size_t verifyOffset = regions.ValidationStart;
			const size_t verifyFrames = regions.ValidationEnd - regions.ValidationStart;

			auto seconds = [](size_t frames) { return namtrain::FormatSeconds((double)frames / namtrain::NamSampleRate); };

			std::cout << "Validation section: " << seconds(regions.ValidationStart) << " s to " << seconds(regions.ValidationEnd) << " s (" << seconds(verifyFrames) << " s)" << std::endl;

			auto model = LoadModel(namPath, quality);

			if (model->HasQualityScaling())
				std::cout << "Packed model, quality setting: " << model->GetQualityScaleFactor() << std::endl;

			EvaluateModel(*model, inData, targetData, verifyOffset, verifyFrames, ReadTrainedMrStft(namPath), GetLevelAboveNormalizedDb(targetData, regions.TrainStart, regions.TrainEnd));

			// A new model, so the capture's audio isn't still in its state
			auto fadeModel = LoadModel(namPath, quality);

			EvaluateFades(*fadeModel);
		}
	}
	catch (const std::exception& e)
	{
		std::cerr << e.what() << std::endl;

		return 1;
	}

	return 0;
}