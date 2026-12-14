#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "NeuralModel.h"
#include "argparse.hpp"
#include "Audio.h"
#include "Loss.h"
#include "MrStft.h"

// Prints the delay, MSE, ESR and MR-STFT of a model's output against the capture over the given stretch
static void EvaluateModel(NeuralAudio::NeuralModel& model, const float* input, const float* target, size_t numFrames)
{
	std::vector<float> namOutput(numFrames);

	model.Process(input, namOutput.data(), numFrames);

	MSELossT<float> mseLoss;

	int minDelay = 0;
	double minMSEErr = std::numeric_limits<double>::max();

	for (int delay = -128; delay < 128; delay++)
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
	argparse::ArgumentParser program("nam-eval", "0.0.1");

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
		.help("Output (captured) .wav file: evaluates the model over its last 9 s");

	program.add_argument("-r", "--render")
		.nargs(1)
		.metavar("<render.wav>")
		.help("Writes the model's output over the whole input (from a prewarmed start) as a 32-bit float .wav file");

	program.add_argument("-q", "--quality")
		.default_value(1.0f)
		.nargs(1)
		.metavar("<0-1>")
		.help("Quality setting, which picks the model used from a packed model (as a player's setting would)")
		.scan<'g', float>();

	try
	{
		program.parse_args(argc, argv);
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

			size_t numFrames = targetData.size();
			size_t verifyFrames = 48000 * 9;

			if ((inData.size() < numFrames) || (numFrames < verifyFrames))
			{
				std::cerr << "The input must be at least as long as the output, which must be at least 9 s long" << std::endl;

				return 1;
			}

			size_t verifyOffset = numFrames - verifyFrames;

			auto model = LoadModel(namPath, quality);

			if (model->HasQualityScaling())
				std::cout << "Packed model, quality setting: " << model->GetQualityScaleFactor() << std::endl;

			EvaluateModel(*model, inData.data() + verifyOffset, targetData.data() + verifyOffset, verifyFrames);
		}
	}
	catch (const std::exception& e)
	{
		std::cerr << e.what() << std::endl;

		return 1;
	}

	return 0;
}