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

static nlohmann::json ReadJsonFile(const std::filesystem::path& path)
{
	std::ifstream stream(path);

	return nlohmann::json::parse(stream);
}

// The model's MR-STFT settings in training, from the loss that nam-cpu-trainer and hypertrainer save in its metadata.
// Nothing if it has none, or wasn't trained with MR-STFT.
static std::optional<cpugrad::LossTerm> ReadTrainedMrStft(const nlohmann::json& file)
{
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

// A value from the "data" that nam-cpu-trainer saved in a model's metadata ("train/section"). A packed model's own
// metadata has none, so it comes from its first submodel that has it (all its sizes train on the same data). Null for a
// model trained elsewhere, or before the trainer saved it.
static nlohmann::json ReadTrainedData(const nlohmann::json& file, const std::string& name)
{
	const nlohmann::json::json_pointer pointer("/metadata/nam_cpu_trainer/data/" + name);

	if (file.contains(pointer))
		return file[pointer];

	const nlohmann::json::json_pointer submodelsPointer("/config/submodels");

	if (!file.contains(submodelsPointer) || !file[submodelsPointer].is_array())
		return nullptr;

	for (const nlohmann::json& submodel : file[submodelsPointer])
	{
		if (!submodel.is_object() || !submodel.contains("model"))
			continue;

		nlohmann::json value = ReadTrainedData(submodel["model"], name);

		if (!value.is_null())
			return value;
	}

	return nullptr;
}

// A section ("train" or "validation") the model was trained with ("13:"), if it's known
static std::optional<std::string> ReadTrainedSection(const nlohmann::json& file, const std::string& name)
{
	const nlohmann::json section = ReadTrainedData(file, name + "/section");

	if (!section.is_string())
		return std::nullopt;

	return section.get<std::string>();
}

// The delay the model's capture was aligned by, if it's known
static std::optional<int64_t> ReadTrainedDelay(const nlohmann::json& file)
{
	const nlohmann::json samples = ReadTrainedData(file, "delay/samples");

	if (!samples.is_number_integer())
		return std::nullopt;

	return samples.get<int64_t>();
}

// The activation's name: a NAM activation is a name or { "type": name, ... }, and a list of them is shown as one name if
// they're all the same
static std::string ActivationName(const nlohmann::json& activation)
{
	if (activation.is_string())
		return activation.get<std::string>();

	if (activation.is_object())
		return activation.at("type").get<std::string>();

	if (!activation.is_array() || activation.empty())
		return "unknown activation";

	const std::string first = ActivationName(activation[0]);

	for (const nlohmann::json& each : activation)
	{
		if (ActivationName(each) != first)
			return "mixed activations";
	}

	return first;
}

// Adds the weights of a model and of the models in it
static size_t CountWeights(const nlohmann::json& model)
{
	size_t count = model.contains("weights") ? model["weights"].size() : 0;

	if (!model.contains("config"))
		return count;

	const nlohmann::json& config = model["config"];

	if (config.contains("submodels"))
	{
		for (const nlohmann::json& submodel : config["submodels"])
			count += CountWeights(submodel.at("model"));
	}

	if (config.contains("models"))
	{
		for (const nlohmann::json& part : config["models"])
			count += CountWeights(part);
	}

	return count;
}

// The sample rate in a parsed model file, if it has one
static std::optional<double> ReadSampleRate(const nlohmann::json& model)
{
	if (!model.contains("sample_rate") || !model["sample_rate"].is_number())
		return std::nullopt;

	const double sampleRate = model["sample_rate"].get<double>();

	if (!(sampleRate >= 1))
		return std::nullopt;

	return sampleRate;
}

// One line on a model's structure (not a packed one's: see PrintModelSummary()). Throws nlohmann::json::exception if
// the file isn't laid out as expected.
static std::string ModelSummary(const nlohmann::json& model)
{
	const std::string architecture = model.at("architecture").get<std::string>();
	const nlohmann::json& config = model.at("config");

	if (architecture == "WaveNet")
	{
		std::string summary = "WaveNet";
		size_t receptiveField = 0;	// the samples before the current one that it uses, as cpugrad counts it

		for (const nlohmann::json& layers : config.at("layers"))
		{
			const nlohmann::json& dilations = layers.at("dilations");

			// A2 gives each layer's kernel size, standard WaveNet one for all of them
			for (size_t i = 0; i < dilations.size(); i++)
			{
				const size_t kernelSize = layers.contains("kernel_sizes") ? layers["kernel_sizes"].at(i).get<size_t>() : layers.at("kernel_size").get<size_t>();

				receptiveField += (kernelSize - 1) * dilations[i].get<size_t>();
			}

			summary += std::format("{} {} channels x {} layer{}, {}", (summary == "WaveNet") ? ":" : ";", layers.at("channels").get<size_t>(), dilations.size(), (dilations.size() == 1) ? "" : "s", ActivationName(layers.at("activation")));

			const bool gated = (layers.contains("gated") && layers["gated"].is_boolean() && layers["gated"].get<bool>()) ||
				(layers.contains("gating_mode") && std::ranges::any_of(layers["gating_mode"], [](const nlohmann::json& mode) { return mode != "none"; }));

			if (gated)
				summary += ", gated";

			// NAM Core can run it with fewer channels (its quality setting)
			if (layers.contains("slimmable") && !layers["slimmable"].is_null())
				summary += ", slimmable";

			// An A2 head convolution (a standard WaveNet layer array's head is 1x1)
			if (layers.contains("head") && layers["head"].is_object() && layers["head"].contains("kernel_size"))
			{
				const size_t headTaps = layers["head"]["kernel_size"].get<size_t>();

				summary += std::format(", head {} taps", headTaps);

				receptiveField += headTaps - 1;
			}
		}

		const double sampleRate = ReadSampleRate(model).value_or(namtrain::NamSampleRate);

		return summary + std::format(" (receptive field {} samples, {:.1f} ms)", receptiveField, 1000.0 * (double)receptiveField / sampleRate);
	}

	if (architecture == "Linear")
		return std::format("impulse response, {} taps", config.at("receptive_field").get<size_t>());

	if (architecture == "LSTM")
		return std::format("LSTM, {} x {} hidden", config.at("num_layers").get<size_t>(), config.at("hidden_size").get<size_t>());

	if (architecture == "Sequential")
	{
		std::string summary;

		for (const nlohmann::json& part : config.at("models"))
			summary += (summary.empty() ? "" : ", then ") + ModelSummary(part);

		return summary;
	}

	return architecture;
}

// Prints the model's structure: one line, or one per size for a packed model, with the quality settings each size is
// used for (as NeuralAudio and NAM Core pick them: each covers settings below its max_value, and the largest also those
// at or above it). evaluatesOneQuality is for -q, which picks one of them.
static void PrintModelSummary(const nlohmann::json& namFile, bool evaluatesOneQuality)
{
	try
	{
		// Like a Keras (RTNeural) .json model
		if (!namFile.contains("architecture"))
		{
			std::cout << "Model: not in NAM's format (no summary)" << std::endl;

			return;
		}

		if (namFile.at("architecture") != "SlimmableContainer")
		{
			std::cout << "Model: " << ModelSummary(namFile) << std::format(", {} weights", CountWeights(namFile)) << std::endl;

			return;
		}

		std::vector<const nlohmann::json*> submodels;

		for (const nlohmann::json& submodel : namFile.at("config").at("submodels"))
			submodels.push_back(&submodel);

		std::ranges::sort(submodels, [](const nlohmann::json* a, const nlohmann::json* b) { return a->at("max_value").get<double>() < b->at("max_value").get<double>(); });

		std::cout << "Model: packed, " << submodels.size() << " sizes" << std::endl;

		double low = 0;

		for (size_t i = 0; i < submodels.size(); i++)
		{
			const double maxValue = submodels[i]->at("max_value").get<double>();
			const nlohmann::json& model = submodels[i]->at("model");

			std::string range;

			if (submodels.size() == 1)
				range = "all";
			else if (i == 0)
				range = std::format("< {:g}", maxValue);
			else if (i == submodels.size() - 1)
				range = std::format(">= {:g}", low);
			else
				range = std::format("{:g} to < {:g}", low, maxValue);

			std::cout << "  Quality " << range << ": " << ModelSummary(model) << std::format(", {} weights", CountWeights(model)) << std::endl;

			low = maxValue;
		}

		if ((submodels.size() > 2) && !evaluatesOneQuality)
			std::cout << "  (without -q, only the smallest and largest sizes are evaluated)" << std::endl;
	}
	catch (const nlohmann::json::exception& e)
	{
		std::cout << "Model: couldn't read its structure (" << e.what() << ")" << std::endl;
	}
}

enum class SectionSource
{
	CommandLine,
	Model,
	Default
};

struct ChosenSection
{
	namtrain::CaptureSection Section;
	std::string Text;
	SectionSource Source;
};

// A section from the command line if it was given there, else from the model's metadata if it has it, else the default.
// Throws std::runtime_error if the model's is invalid.
static ChosenSection ChooseSection(const std::optional<ChosenSection>& fromCommandLine, const nlohmann::json& namFile, const std::string& name, std::string_view defaultText)
{
	if (fromCommandLine)
		return *fromCommandLine;

	const std::optional<std::string> fromModel = ReadTrainedSection(namFile, name);

	if (!fromModel)
		return { namtrain::ParseCaptureSection(defaultText), std::string(defaultText), SectionSource::Default };

	try
	{
		return { namtrain::ParseCaptureSection(*fromModel), std::string(namtrain::TrimSpaces(*fromModel)), SectionSource::Model };
	}
	catch (const std::exception& e)
	{
		throw std::runtime_error(std::format("Invalid data.{}.section in the model's metadata: {}", name, e.what()));
	}
}

static bool IsSameSection(const namtrain::CaptureSection& section, std::string_view text)
{
	const namtrain::CaptureSection other = namtrain::ParseCaptureSection(text);

	return (section.Start == other.Start) && (section.End == other.End);
}

// Prints the remaining delay (of the model's output, against the aligned capture), MSE, ESR and MR-STFT of a model's output against the capture over numFrames from offset. MR-STFT is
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
static void EvaluateFades(NeuralAudio::NeuralModel& model, uint32_t sampleRate)
{
	const nameval::FadeTest::Result result = nameval::FadeTest(sampleRate).Run(model);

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

// sampleRate is the model's
static std::unique_ptr<NeuralAudio::NeuralModel> LoadModel(const std::filesystem::path& namPath, float quality, uint32_t sampleRate)
{
	NeuralAudio::NeuralModelLoader loader;

	// NeuralAudio adapts a model to play at a multiple of its sample rate, so it has to know it isn't
	loader.SetExternalSampleRate((int)sampleRate);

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

	program.set_usage_max_line_width(namtrain::TerminalWidth() - 2);

	program.add_argument("-n", "--nam")
		.nargs(1)
		.required()
		.metavar("<model.nam>")
		.help(namtrain::WrapHelp("NAM model to evaluate", "[required]"));

	program.add_argument("-i", "--input")
		.nargs(1)
		.metavar("<input.wav>")
		.help(namtrain::WrapHelp("Input .wav file used for the capture (needed for -o and -r)"));

	program.add_argument("-o", "--output")
		.nargs(1)
		.metavar("<output.wav>")
		.help(namtrain::WrapHelp("Output (captured) .wav file: evaluates the model over its validation section (the last 9 s by default). The model's zippering on slowly fading notes is measured with or without it, but not when only rendering (-r)"));

	program.add_argument("-r", "--render")
		.nargs(1)
		.metavar("<render.wav>")
		.help(namtrain::WrapHelp("Writes the model's output over the whole input (from a prewarmed start) as a 32-bit float .wav file"));

	program.add_argument("--train-section")
		.nargs(1)
		.metavar("<start:end>")
		.help(namtrain::WrapHelp("The capture's training section, as nam-cpu-trainer's --train-section. The output's level is measured over it, as the trainer measures it to normalize its target. Without it, the one saved in the model's metadata by nam-cpu-trainer, else \"13:\""));

	program.add_argument("--validation-section")
		.nargs(1)
		.metavar("<start:end>")
		.help(namtrain::WrapHelp("The section of the capture to evaluate the model over, as nam-cpu-trainer's --validation-section. Without it, the one saved in the model's metadata by nam-cpu-trainer, else \"-9:\". With both sections the defaults, an output of 22 s or less is evaluated over its last 9 s, with the level measured over all of it"));

	program.add_argument("--delay")
		.nargs(1)
		.metavar("<samples|auto>")
		.help(namtrain::WrapHelp("How many samples the output lags behind the input, as nam-cpu-trainer's --delay. The output is moved by this much to line up before evaluating. \"auto\" measures it from the blips in NAM's standard (v3) input file. Without it, the delay saved in the model's metadata by nam-cpu-trainer, else 0"));

	program.add_argument("-q", "--quality")
		.default_value(1.0f)
		.nargs(1)
		.metavar("<0-1>")
		.help(namtrain::WrapHelp("Quality setting, which picks the model used from a packed model (as a player's setting would). Without it, a packed model is evaluated at 0 and 1 (its smallest and largest sizes), and rendered at 1", "[default: 1]"))
		.scan<'g', float>();

	try
	{
		program.parse_args(namtrain::ArgumentsWithDashValues(argc, argv, { "--train-section", "--validation-section", "--delay" }));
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

	if ((program.is_used("--output") || program.is_used("--render")) && !program.is_used("--input"))
	{
		std::cerr << "-o and -r need the input file (-i)" << std::endl << std::endl;
		std::cerr << program;

		return 1;
	}

	std::filesystem::path namPath = program.get("--nam");
	float quality = program.get<float>("--quality");

	// The sections given on the command line. Those not given come from the model's metadata, or the defaults
	// (ChooseSection()). A value starting with "-" has a space before it (ArgumentsWithDashValues), which
	// ParseCaptureSection() ignores.
	std::optional<ChosenSection> trainOption;
	std::optional<ChosenSection> validationOption;

	for (auto [option, section] : { std::pair { "--train-section", &trainOption }, std::pair { "--validation-section", &validationOption } })
	{
		if (!program.is_used(option))
			continue;

		const std::string text = program.get(option);

		try
		{
			*section = ChosenSection { namtrain::ParseCaptureSection(text), std::string(namtrain::TrimSpaces(text)), SectionSource::CommandLine };
		}
		catch (const std::exception& e)
		{
			std::cerr << "Invalid " << option << ": " << e.what() << std::endl;

			return 1;
		}
	}

	std::optional<namtrain::CaptureDelay> delayOption;

	if (program.is_used("--delay"))
	{
		try
		{
			delayOption = namtrain::ParseCaptureDelay(program.get("--delay"));
			delayOption->NeedBlips = true;
		}
		catch (const std::exception& e)
		{
			std::cerr << "Invalid --delay: " << e.what() << std::endl;

			return 1;
		}
	}

	try
	{
		const nlohmann::json namFile = ReadJsonFile(namPath);

		// Only rendering evaluates nothing, and renders at one quality
		PrintModelSummary(namFile, program.is_used("--quality") || (program.is_used("--render") && !program.is_used("--output")));

		const std::optional<double> modelSampleRate = ReadSampleRate(namFile);

		namtrain::MonoAudio input;

		if (program.is_used("--input"))
		{
			input = namtrain::ReadMonoAudio(program.get("--input"));

			// A model without a sample rate (such as a Keras one) is taken to be for the input's
			if (modelSampleRate && (*modelSampleRate != (double)input.SampleRate))
				throw std::runtime_error(std::format("The model is for a sample rate of {} Hz, but {} has {} Hz", *modelSampleRate, program.get("--input"), input.SampleRate));
		}
		else if (modelSampleRate)
		{
			input.SampleRate = (uint32_t)std::lround(*modelSampleRate);
		}

		const std::vector<float>& inData = input.Samples;
		const uint32_t sampleRate = input.SampleRate;

		// Each gets its own model, so no model's state carries into another
		if (program.is_used("--render"))
		{
			std::filesystem::path renderPath = program.get("--render");

			auto model = LoadModel(namPath, quality, sampleRate);

			std::vector<float> rendered(inData.size());

			model->Process(inData.data(), rendered.data(), inData.size());

			WriteFloatWav(renderPath, rendered, sampleRate);

			std::cout << "Rendered " << inData.size() << " samples to " << renderPath.string() << std::endl;

			// Only rendering
			if (!program.is_used("--output"))
				return 0;
		}

		const bool scoreCapture = program.is_used("--output");

		std::vector<float> targetData;
		namtrain::CaptureRegions regions {};

		if (scoreCapture)
		{
			std::filesystem::path capturePath = program.get("--output");

			namtrain::MonoAudio target = namtrain::ReadMonoAudio(capturePath);

			namtrain::CheckSameSampleRate(program.get("--input"), input, capturePath, target);

			targetData = std::move(target.Samples);

			namtrain::CaptureDelay delay;

			if (delayOption)
				delay = *delayOption;
			else
				delay.Samples = ReadTrainedDelay(namFile).value_or(0);

			const namtrain::AppliedDelay applied = namtrain::ResolveCaptureDelay(delay, inData, targetData, sampleRate);

			const size_t numFrames = namtrain::CaptureFrames(inData.size(), targetData.size(), applied.Samples);

			const ChosenSection train = ChooseSection(trainOption, namFile, "train", namtrain::NamTrainSection);
			const ChosenSection validation = ChooseSection(validationOption, namFile, "validation", namtrain::NamValidationSection);

			std::string fromModel;

			if (train.Source == SectionSource::Model)
				fromModel += " --train-section " + train.Text;

			if (validation.Source == SectionSource::Model)
				fromModel += " --validation-section " + validation.Text;

			if (!fromModel.empty())
				std::cout << "Sections from the model:" << fromModel << std::endl;

			// NAM's standard layout, unless a section was given on the command line (a model's saved sections are its
			// trainer's defaults when none were given there)
			const bool standardLayout = (train.Source != SectionSource::CommandLine) && (validation.Source != SectionSource::CommandLine) &&
				IsSameSection(train.Section, namtrain::NamTrainSection) && IsSameSection(validation.Section, namtrain::NamValidationSection);

			const size_t validationFrames = namtrain::FramesAtRate(namtrain::NamValidationFrames, sampleRate);

			if (standardLayout && (numFrames <= (namtrain::FramesAtRate(namtrain::NamTrainStartFrames, sampleRate) + validationFrames)))
			{
				// Too short for NAM's standard layout (like AmpCreator's short rigs): the last 9 s, with the level measured
				// over the whole capture
				if (numFrames < validationFrames)
				{
					std::cerr << "The output must be at least 9 s long" << std::endl;

					return 1;
				}

				regions = { 0, numFrames, numFrames - validationFrames, numFrames };
			}
			else
			{
				try
				{
					regions = namtrain::ResolveCaptureSections(train.Section, validation.Section, numFrames, sampleRate);
				}
				catch (const std::runtime_error& e)
				{
					std::cerr << namtrain::PathToUtf8(capturePath) << " (" << namtrain::FormatSeconds((double)numFrames / sampleRate) << " s): " << e.what() << std::endl;

					return 1;
				}
			}

			const size_t extraFrames = namtrain::AlignTarget(targetData, regions, applied.Samples, inData.size());

			if (delayOption || (applied.Samples != 0))
				std::cout << "Capture delay" << (delayOption ? "" : " from the model") << ": " << namtrain::DescribeDelay(delay, applied, sampleRate) << std::endl;

			const std::string extra = namtrain::DescribeExtra(extraFrames, sampleRate);

			if (!extra.empty())
				std::cout << "Ignoring " << extra << std::endl;

			auto seconds = [&](size_t frames) { return namtrain::FormatSeconds((double)frames / sampleRate); };

			std::cout << "Validation section: " << seconds(regions.ValidationStart) << " s to " << seconds(regions.ValidationEnd) << " s (" << seconds(regions.ValidationEnd - regions.ValidationStart) << " s)" << std::endl;
		}

		const std::optional<cpugrad::LossTerm> trainedMrStft = scoreCapture ? ReadTrainedMrStft(namFile) : std::nullopt;
		const double levelDb = scoreCapture ? GetLevelAboveNormalizedDb(targetData, regions.TrainStart, regions.TrainEnd) : 0;

		// Without -q, a packed model is evaluated at quality 0 and 1.
		// TODO: that's its smallest and largest sizes only. NeuralAudio doesn't expose a composite model's submodels (their
		// max_value thresholds), so a pack of three or more sizes isn't fully covered. Evaluate every size once it does.
		std::vector<float> qualities = { program.is_used("--quality") ? quality : 0.0f };

		for (size_t i = 0; i < qualities.size(); i++)
		{
			auto model = LoadModel(namPath, qualities[i], sampleRate);

			if (model->HasQualityScaling())
			{
				if (!program.is_used("--quality") && (qualities.size() == 1))
					qualities.push_back(1.0f);

				std::cout << std::endl << "Packed model, quality setting: " << model->GetQualityScaleFactor() << std::endl;
			}

			if (scoreCapture)
			{
				EvaluateModel(*model, inData, targetData, regions.ValidationStart, regions.ValidationEnd - regions.ValidationStart, trainedMrStft, levelDb);

				// A new model, so the capture's audio isn't still in its state
				model = LoadModel(namPath, qualities[i], sampleRate);
			}

			EvaluateFades(*model, sampleRate);
		}
	}
	catch (const std::exception& e)
	{
		std::cerr << e.what() << std::endl;

		return 1;
	}

	return 0;
}