// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

#include <iostream>
#include <vector>
#include <random>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <optional>
#include <algorithm>
#include <cstdlib>
#include <variant>
#include <chrono>

#include "NeuralModel.h"
#include "argparse.hpp"
#include "ModelTrainer.h"
#include "NAM.h"

#ifdef NCT_GPU
#include "NAMGpu.h"
#endif

#include "Dataset.h"
#include "Capture.h"
#include "NamFile.h"
#include "TrainingStop.h"
#include "CommandLine.h"
#include "TrainerConfig.h"
#include "Tuning.h"

using namespace NeuralAudio;
using namespace cpugrad;
using namespace namtrain;

// The section of the .nam metadata that nam-cpu-trainer writes
static constexpr std::string_view TrainerKey = "nam_cpu_trainer";

[[maybe_unused]] static void TestNAM(std::filesystem::path modelPath)
{
	NeuralAudio::NeuralModelLoader loader;

	auto namModel = loader.CreateFromFile(modelPath);

	size_t numSamples = 24000; //48000 * 3;

	auto modelTrainer = new ModelTrainerT<float, A2BackpropT<float, 1, 3, A2KernelSizes, A2Dilations>>();

	DataGen dataGen;

	auto input = dataGen.GenerateSin(numSamples, numSamples);

	std::vector<float> namOutput(numSamples);

	namModel->Process(input.data(), namOutput.data(), numSamples);

	std::ifstream jsonStream(modelPath, std::ifstream::binary);

	nlohmann::json modelJson;
	jsonStream >> modelJson;

	std::vector<float> weights = modelJson.at("weights");

	auto it = weights.begin();

	modelTrainer->GetModel().SetWeights(it);
	modelTrainer->GetModel().SetHeadScale(*it);

	std::vector<float> verifyOutput(numSamples);

	modelTrainer->VerifyModel(input.data(), verifyOutput.data(), numSamples);

	MSELossT<float> mseLoss;

	size_t receptiveField = modelTrainer->GetReceptiveField();

	double err = mseLoss.GetMeanLoss(verifyOutput.data() + receptiveField, namOutput.data() + receptiveField, numSamples - receptiveField) / (double)(numSamples - receptiveField);

	std::cout << "MSE: " << err << std::endl;
}

// The --init model: its parsed .nam file, and its file name (UTF-8), for messages and the metadata
struct InitSource
{
	std::string Name;
	nlohmann::json File;
};

// The impulse response to train after the A2 model
// The training loss when none is given
constexpr const char* DefaultLossSpec = "mse:1,mrstft:0.0005";

struct IROptions
{
	size_t Taps = 0;	// 0 for none
	float LearningRateScale = 1;
};

// --patience: stop training a model once its validation ESR hasn't improved for this many epochs
struct PatienceOptions
{
	std::string Text;	// as given ("50", or "5%" of the epochs), for the metadata. Empty for none.
	size_t Epochs = 0;	// 0 for none
};

// The training and validation sections of the capture and its delay, as given (for the metadata) and parsed
struct DataSections
{
	std::string TrainText;
	std::string ValidationText;
	CaptureSection Train;
	CaptureSection Validation;
	std::string DelayText;
	CaptureDelay Delay;
};

// What to train on: a capture's input and output files, or (for --benchmark) a generated signal
struct CaptureSource
{
	std::filesystem::path Input;
	std::filesystem::path Target;
	bool Benchmark = false;
};

// --benchmark's signal: as long as NAM's standard input file, so the training and validation sections (and so the time
// an epoch takes) are the same as a standard capture's. Filtered noise whose level changes every second, the same
// every run. The target is the input: the model learns the identity. This only measures speed: what's learned doesn't
// matter, and the time a step takes doesn't depend on the audio.
static std::vector<float> BenchmarkSignal()
{
	std::vector<float> signal(NamStandardInputFrames);

	std::mt19937 rand(123);
	std::normal_distribution<float> noise(0, 1);
	std::uniform_real_distribution<float> level(0.01f, 0.5f);

	float filtered = 0;
	float gain = 0;

	for (size_t i = 0; i < signal.size(); i++)
	{
		if (i % NamSampleRate == 0)
			gain = level(rand);

		filtered = (0.8f * filtered) + (0.2f * noise(rand));

		signal[i] = gain * filtered;
	}

	return signal;
}

static NamCapture LoadCapture(const CaptureSource& source, const DataSections& sections)
{
	if (!source.Benchmark)
		return LoadNamCapture(source.Input, source.Target, sections.Train, sections.Validation, sections.Delay);

	std::vector<float> signal = BenchmarkSignal();

	return MakeNamCapture(signal, signal, "the benchmark signal", sections.Train, sections.Validation);
}

// A section's place in the metadata: as given, and where that was in this capture
static nlohmann::ordered_json SectionInfo(const std::string& text, size_t start, size_t frames, uint32_t sampleRate)
{
	return { { "section", text }, { "start_seconds", (double)start / sampleRate }, { "end_seconds", (double)(start + frames) / sampleRate } };
}

// The delay's place in the metadata: as given, and the samples the capture was aligned by
static nlohmann::ordered_json DelayInfo(const std::string& text, const AppliedDelay& delay)
{
	nlohmann::ordered_json info = { { "setting", text }, { "samples", delay.Samples } };

	if (delay.Measured)
		info["measured"] = *delay.Measured;

	return info;
}

static nlohmann::ordered_json IRInfo(const IROptions& ir)
{
	return { { "taps", ir.Taps }, { "lr_scale", FloatForJson(ir.LearningRateScale) } };
}

// Trains one model and returns its .nam JSON, or nothing if training failed. Training starts from initSource's model if
// given, otherwise from random weights.
template <typename ModelTrainer>
std::optional<TrainedModel> TrainNAM(ModelTrainer& trainer, const CaptureSource& source, size_t maxEpochs, float learningRate, float learningRateDecay, size_t numChannels, std::optional<float> inputNoiseDb, std::mt19937 noiseRand, const LossSpec& lossSpec, unsigned int seed, const InitSource* initSource, const IROptions& ir, const PatienceOptions& patience, const DataSections& sections)
{
	using ModelType = typename std::remove_reference_t<decltype(trainer.GetModel())>::A2;

	ModelType& a2 = trainer.GetModel().GetA2();

	// Split into training and validation regions, with the target normalized: the scale is undone at export via head_scale
	NamCapture capture;

	try
	{
		capture = LoadCapture(source, sections);
	}
	catch (const std::exception& e)
	{
		std::cerr << e.what() << std::endl;

		return std::nullopt;
	}

	auto formatSeconds = [&](size_t frames) { return FormatSeconds((double)frames / capture.SampleRate); };

	auto formatSection = [&](size_t start, size_t frames)
	{
		return std::format("{} s to {} s ({} s)", formatSeconds(start), formatSeconds(start + frames), formatSeconds(frames));
	};

	if (capture.SampleRate != NamSampleRate)
		std::cout << "Sample rate: " << capture.SampleRate << " Hz (from the files). The model is for this sample rate: a player that assumes " << NamSampleRate << " Hz won't sound right" << std::endl;

	if (!source.Benchmark)
		std::cout << "Delay: " << DescribeDelay(sections.Delay, capture.Delay, capture.SampleRate) << std::endl;

	const std::string extra = DescribeExtra(capture.ExtraFrames, capture.SampleRate);

	if (!extra.empty())
		std::cout << "Ignoring " << extra << std::endl;

	std::cout << "Training section: " << formatSection(capture.TrainStart, capture.TrainFrames) << std::endl;
	std::cout << "Validation section: " << formatSection(capture.ValidationStart, capture.ValidationFrames) << std::endl;

	// Training needs at least one segment (with the receptive field before it), and validation more than the receptive field
	const size_t receptiveField = trainer.GetReceptiveField();
	const size_t minTrainFrames = trainer.GetTrainingSize() + receptiveField;

	if (capture.TrainFrames < minTrainFrames)
	{
		std::cerr << "The training section is too short: it needs to be at least " << formatSeconds(minTrainFrames) << " s" << std::endl;

		return std::nullopt;
	}

	if (capture.ValidationFrames <= receptiveField)
	{
		std::cerr << "The validation section is too short: it needs to be longer than " << formatSeconds(receptiveField) << " s" << std::endl;

		return std::nullopt;
	}

	std::cout << "Activation: " << NamActivationJson(a2.GetActivationType()) << std::endl;

	if (inputNoiseDb)
	{
		// Only the training region gets noise - validation input stays clean
		std::cout << "Adding " << *inputNoiseDb << " dBFS RMS noise to training input" << std::endl;

		DataGen dataGen(noiseRand);
		dataGen.AddNoise(capture.TrainInput(), capture.TrainFrames, std::pow(10.0f, *inputNoiseDb / 20.0f));
	}

	std::cout << "Target training RMS: " << std::format("{:.2f}", LinearToDbAmplitude(capture.TargetRMS)) << " dBFS, scaling target by " << std::format("{:.6f}", capture.TargetScale) << " to " << NamTargetNormalizeDb << " dBFS" << std::endl;

	if (initSource)
	{
		InitModel init;

		try
		{
			init = LoadInitModel(initSource->File, numChannels, a2.GetNumWeights(), a2.GetActivationType(), ir.Taps, capture.SampleRate);
		}
		catch (const std::exception& e)
		{
			std::cerr << "Can't start from " << initSource->Name << ": " << e.what() << std::endl;

			return std::nullopt;
		}

		const double headWeightScale = ScaleInitHeadWeights(init, ModelType::NumHeadWeights, capture.TargetScale, a2.GetHeadScale());

		std::cout << "Starting from " << initSource->Name << " (head weights scaled by " << std::format("{:.6f}", headWeightScale) << ")" << std::endl;

		// The impulse response's weights come after the A2 model's. If the file's is shorter (or it has none), the rest start at 0.
		init.Weights.insert(init.Weights.end(), init.IRWeights.begin(), init.IRWeights.end());
		init.Weights.resize(trainer.GetModel().GetNumWeights(), 0.0f);

		trainer.SetInitialWeights(std::move(init.Weights));
	}

	trainer.SetLoss(lossSpec);
	trainer.SetMaxEpochs(maxEpochs);
	trainer.SetLearningRate(learningRate);
	trainer.SetLearningRateDecay(learningRateDecay);
	// The time each epoch ends, for --benchmark's summary
	using Clock = std::chrono::steady_clock;

	std::vector<Clock::time_point> epochEnds;

	// Once --patience stops training, an epoch that had already started (the GPU validates one epoch while training the
	// next) is still reported, and may even be the best: so the message names no epoch, and is printed once
	bool patienceStopped = false;

	trainer.SetEpochCallback([&](size_t epoch, double loss)
	{
		epochEnds.push_back(Clock::now());

		if (!StopEpochCallback(epoch, loss))
			return false;

		if (patienceStopped)
			return false;

		// --patience: only this model stops, so any remaining model sizes still train
		const size_t epochsSinceBest = (epoch + 1) - trainer.GetBestEpoch();

		if ((patience.Epochs > 0) && (epochsSinceBest >= patience.Epochs))
		{
			std::cout << std::endl << "No improvement in " << epochsSinceBest << " epochs (--patience " << patience.Text << "): stopping, keeping the best epoch." << std::endl;

			patienceStopped = true;

			return false;
		}

		return true;
	});

	const Clock::time_point trainingStart = Clock::now();

	try
	{
		trainer.TrainModel(capture.TrainInput(), capture.TrainTarget(), capture.TrainFrames, capture.ValidationInput(), capture.ValidationTarget(), capture.ValidationFrames);
	}
	catch (const MiniBatchTrainerError& e)
	{
		std::cerr << std::endl << "Can't train on the GPU: " << e.what() << std::endl;

		return std::nullopt;
	}

	const Clock::time_point trainingEnd = Clock::now();

	if (source.Benchmark && !epochEnds.empty())
	{
		// Each epoch's time includes its validation. The first also includes setting up (and, on the GPU, the check
		// against the CPU), so the median is the typical epoch.
		std::vector<double> epochSeconds;

		Clock::time_point previous = trainingStart;

		for (const Clock::time_point& end : epochEnds)
		{
			epochSeconds.push_back(std::chrono::duration<double>(end - previous).count());

			previous = end;
		}

		std::sort(epochSeconds.begin(), epochSeconds.end());

		const double totalSeconds = std::chrono::duration<double>(trainingEnd - trainingStart).count();

		std::cout << std::endl << std::format("Benchmark: {} channels, {} epochs in {:.1f} s ({:.3f} s per epoch, median)", numChannels, epochSeconds.size(), totalSeconds,
			epochSeconds[epochSeconds.size() / 2]) << std::endl;
	}

	auto weights = trainer.GetBestWeights();

	// The model still has the last epoch's weights - load the best ones, which are what gets exported, so the loudness
	// measurement below is of the exported model
	auto weightIt = weights.begin();
	trainer.GetModel().SetWeights(weightIt);

	// Undo the target normalization so the exported model plays at the capture's real level
	// (this also makes the loudness measurement below come out at the real level)
	a2.SetHeadScale((float)(a2.GetHeadScale() / capture.TargetScale));

	// Split off the impulse response, and add its fixed first tap
	std::vector<float> irTaps;

	if (ir.Taps > 0)
	{
		const auto irStart = weights.begin() + a2.GetNumWeights();

		irTaps.push_back(1.0f);
		irTaps.insert(irTaps.end(), irStart, weights.end());

		weights.erase(irStart, weights.end());
	}

	weights.push_back(a2.GetHeadScale());

	double bestLoss = trainer.GetBestLoss();

	std::cout << std::endl << "Best ESR: " << std::format("{:.8f}", bestLoss) << std::endl;

	double loudnessRMS = MeasureLoudness(trainer, capture.SampleRate);

	std::cout << "Output RMS on -15dB input (\"loudness\"): " << loudnessRMS << std::endl;

	double modelGain = MeasureGain(trainer, capture.SampleRate);

	std::cout << "Compression, 0 to 1 (\"gain\"): " << modelGain << std::endl;

	// Our own metadata section (not part of NAM's format) - enough to reproduce the model and judge its quality
	nlohmann::ordered_json trainerInfo;

	trainerInfo["version"] = NCT_VERSION_STRING;
	trainerInfo["loss"] = FormatLossSpec(trainer.GetLossSpec());
	trainerInfo["seed"] = seed;

	if (initSource)
		trainerInfo["init"] = initSource->Name;

	trainerInfo["threads"] = trainer.GetNumThreads();
	nlohmann::ordered_json epochsInfo = { { "requested", trainer.GetMaxEpochs() } };

	// As given: a number of epochs, or a percentage string
	if (patience.Epochs > 0)
	{
		if (patience.Text.ends_with('%'))
			epochsInfo["patience"] = patience.Text;
		else
			epochsInfo["patience"] = patience.Epochs;
	}

	epochsInfo["completed"] = trainer.GetEpochsCompleted();
	epochsInfo["best"] = trainer.GetBestEpoch();

	trainerInfo["epochs"] = epochsInfo;
	trainerInfo["validation_esr"] = bestLoss;

	if (ir.Taps > 0)
		trainerInfo["ir"] = IRInfo(ir);

	if (inputNoiseDb)
		trainerInfo["input_noise_dbfs"] = FloatForJson(*inputNoiseDb);

	trainerInfo["target_normalization"] = { { "rms_dbfs", LinearToDbAmplitude(capture.TargetRMS) }, { "scale", capture.TargetScale } };
	trainerInfo["optimizer"] = { { "lr", FloatForJson(trainer.GetLearningRate()) }, { "lr_decay", FloatForJson(trainer.GetLearningRateDecay()) }, { "segment", trainer.GetTrainingSize() }, { "mini_batch", trainer.GetMiniBatchSize() } };
	trainerInfo["data"] = { { "train", SectionInfo(sections.TrainText, capture.TrainStart, capture.TrainFrames, capture.SampleRate) }, { "validation", SectionInfo(sections.ValidationText, capture.ValidationStart, capture.ValidationFrames, capture.SampleRate) }, { "delay", DelayInfo(sections.DelayText, capture.Delay) } };

	return A2ModelJson<ModelType>(numChannels, weights, loudnessRMS, modelGain, TrainerKey, trainerInfo, irTaps, a2.GetActivationType(), capture.SampleRate);
}

// Keeps the compiler happy
std::optional<TrainedModel> TrainNAM(std::nullptr_t& trainer, const CaptureSource& source, size_t maxEpochs, float learningRate, float learningRateDecay, size_t numChannels, std::optional<float> inputNoiseDb, std::mt19937 noiseRand, const LossSpec& lossSpec, unsigned int seed, const InitSource* initSource, const IROptions& ir, const PatienceOptions& patience, const DataSections& sections)
{
	(void)trainer;
	(void)sections;
	(void)source;
	(void)maxEpochs;
	(void)learningRate;
	(void)learningRateDecay;
	(void)numChannels;
	(void)inputNoiseDb;
	(void)noiseRand;
	(void)lossSpec;
	(void)seed;
	(void)initSource;
	(void)ir;
	(void)patience;

	return std::nullopt;
}

// The packed file's own metadata section
static nlohmann::ordered_json PackedTrainerInfo(const std::vector<TrainedModel>& models, const LossSpec& lossSpec, unsigned int seed, const InitSource* initSource, const IROptions& ir)
{
	nlohmann::ordered_json trainerInfo;

	trainerInfo["version"] = NCT_VERSION_STRING;
	trainerInfo["loss"] = FormatLossSpec(lossSpec);
	trainerInfo["seed"] = seed;

	if (initSource)
		trainerInfo["init"] = initSource->Name;

	if (ir.Taps > 0)
		trainerInfo["ir"] = IRInfo(ir);

	for (const TrainedModel& model : models)
		trainerInfo["channels"].push_back(model.Channels);

	return trainerInfo;
}

// Throws std::invalid_argument if the --init file has no usable model for this channel count
template <int Channels>
static void CheckInitModel(const nlohmann::json& file, ActivationType activationType, size_t numIRTaps)
{
	auto model = std::make_unique<A2Model<Channels>>();

	// Its sample rate is checked once the capture's is known
	LoadInitModel(file, Channels, model->GetNumWeights(), activationType, numIRTaps, std::nullopt);
}

// Checks the --init file against a channel count, so a bad file is reported before any training. Throws
// std::invalid_argument if it has no usable model for it.
static void CheckInitModel(const nlohmann::json& file, size_t numChannels, ActivationType activationType, size_t numIRTaps)
{
	switch (numChannels)
	{
		case 1:
			return CheckInitModel<1>(file, activationType, numIRTaps);
		case 2:
			return CheckInitModel<2>(file, activationType, numIRTaps);
		case 3:
			return CheckInitModel<3>(file, activationType, numIRTaps);
		case 4:
			return CheckInitModel<4>(file, activationType, numIRTaps);
		case 8:
			return CheckInitModel<8>(file, activationType, numIRTaps);
		case 16:
			return CheckInitModel<16>(file, activationType, numIRTaps);
	}
}

using A2Types = std::variant<std::nullptr_t, A2IRTrainer<1>, A2IRTrainer<2>, A2IRTrainer<3>, A2IRTrainer<4>, A2IRTrainer<8>, A2IRTrainer<16>>;

// Where the mini-batches train
enum class TrainOn
{
	Cpu,
	Auto,	// a discrete GPU or an Apple GPU if there is one, otherwise the CPU (the default in GPU builds)
	Gpu		// the GPU, whatever kind it is, or an error
};

// Off the CPU, the mini-batches train on the GPU (the CPU threads still do validation). Throws std::runtime_error if
// there's no GPU to use. Training first checks the GPU against the CPU (see ModelTrainerT::SetMiniBatchTrainer()): if
// that fails, auto mode trains on the CPU instead, and GPU mode throws MiniBatchTrainerError from TrainModel(). tuned is
// --tune's result for this size, if there is one: auto mode then uses any kind of GPU, since it was found to be faster.
template <int Channels>
static A2IRTrainer<Channels> MakeTrainer(ActivationType activationType, size_t numThreads, std::mt19937& rand, const IROptions& ir, TrainOn trainOn,
	const TunedSize* tuned = nullptr)
{
	A2IRTrainer<Channels> trainer(numThreads, rand, [&] { return std::make_unique<A2IRBackpropT<A2Model<Channels>>>(activationType, ir.Taps, ir.LearningRateScale); });

	if (trainOn != TrainOn::Cpu)
	{
#ifdef NCT_GPU
		const bool autoMode = (trainOn == TrainOn::Auto);

		auto gpuTrainer = MakeA2GpuTrainer<Channels>(trainer, activationType, autoMode && !tuned);

		// The environment variables, for comparing, come first (SetWeightGradMaxSums() sees to its own)
		if (tuned && !std::getenv("CPUGRAD_GPU_UNIFORM_WEIGHTS"))
			gpuTrainer->SetUniformWeights(tuned->UniformWeights);

		if (tuned)
			gpuTrainer->SetWeightGradMaxSums(tuned->WeightGradMaxSums);

		trainer.SetMiniBatchTrainer(std::move(gpuTrainer), autoMode);
#else
		(void)tuned;

		throw std::runtime_error("this build of nam-cpu-trainer has no GPU support (build it with the Vulkan SDK installed)");
#endif
	}

	return trainer;
}

A2Types GetTrainer(size_t numChannels, ActivationType activationType, size_t numThreads, std::mt19937& rand, const IROptions& ir, TrainOn trainOn, const TunedSize* tuned = nullptr)
{
	switch (numChannels)
	{
		case 1:
			return MakeTrainer<1>(activationType, numThreads, rand, ir, trainOn, tuned);
		case 2:
			return MakeTrainer<2>(activationType, numThreads, rand, ir, trainOn, tuned);
		case 3:
			return MakeTrainer<3>(activationType, numThreads, rand, ir, trainOn, tuned);
		case 4:
			return MakeTrainer<4>(activationType, numThreads, rand, ir, trainOn, tuned);
		case 8:
			return MakeTrainer<8>(activationType, numThreads, rand, ir, trainOn, tuned);
		case 16:
			return MakeTrainer<16>(activationType, numThreads, rand, ir, trainOn, tuned);
	}

	return nullptr;
}

#ifdef NCT_GPU
// --gpu-check: one model size's GPU gradients against the CPU's, on a mini-batch of the data. Returns whether they match.
template <int Channels>
static bool CheckGpu(ActivationType activationType, const LossSpec& lossSpec, const std::vector<float>& input, const std::vector<float>& target)
{
	std::mt19937 rand(123);

	A2IRTrainer<Channels> trainer = MakeTrainer<Channels>(activationType, 0, rand, IROptions(), TrainOn::Gpu);

	trainer.SetLoss(lossSpec);

	// The first run also sets up the GPU's kernels. Of the next ones, the fastest times are shown (the GPU's clocks drop
	// while it waits).
	MiniBatchCheck check = trainer.CheckMiniBatchTrainer(input.data(), target.data(), input.size());

	for (int run = 0; run < 3; run++)
	{
		const MiniBatchCheck next = trainer.CheckMiniBatchTrainer(input.data(), target.data(), input.size());
		const double miniBatchTrainerMs = (run == 0) ? next.MiniBatchTrainerMs : std::min(check.MiniBatchTrainerMs, next.MiniBatchTrainerMs);
		const double workersMs = (run == 0) ? next.WorkersMs : std::min(check.WorkersMs, next.WorkersMs);

		check = next;
		check.MiniBatchTrainerMs = miniBatchTrainerMs;
		check.WorkersMs = workersMs;
	}

	std::cout << std::format("{:2} channels, {:9}: {}. Gradients differ by {:.2g} with MSE (at most {:.0e}), {:.2g} with the loss (at most {:.0e})", Channels,
		(activationType == ActivationType::FastTanh) ? "Fasttanh" : "LeakyReLU", check.Passed() ? "ok" : "FAILED", check.ModelDifference, MiniBatchCheck::MaxModelDifference,
		check.LossDifference, MiniBatchCheck::MaxLossDifference) << std::endl;

	std::cout << std::format("              a mini-batch takes {:.1f} ms on the GPU, {:.1f} ms on {} CPU threads (fastest of 3)", check.MiniBatchTrainerMs, check.WorkersMs,
		trainer.GetNumThreads()) << std::endl;

	return check.Passed();
}

// --gpu-check: the GPU against the CPU, on made-up audio with the default loss, for a few model sizes. Returns the exit
// code: 0 if the GPU can be used and matches the CPU.
static int RunGpuCheck()
{
	// Filtered noise through a soft clipper: 20 training segments' worth, enough for a mini-batch at any model size
	std::vector<float> input(20 * 8192);
	std::vector<float> target(input.size());

	std::mt19937 rand(123);
	std::normal_distribution<float> noise(0, 0.3f);

	float a = 0;
	float b = 0;

	for (size_t i = 0; i < input.size(); i++)
	{
		a = (0.9f * a) + (0.1f * noise(rand));
		b = (0.95f * b) + (0.05f * noise(rand));

		input[i] = 3 * a;
		target[i] = (0.4f * std::tanh(5 * a)) + b;
	}

	const LossSpec lossSpec = ParseLossSpec(DefaultLossSpec);

	try
	{
		std::mt19937 descriptionRand(123);

		A2IRTrainer<3> trainer = MakeTrainer<3>(ActivationType::LeakyReLU, 0, descriptionRand, IROptions(), TrainOn::Gpu);

		std::cout << "Checking " << trainer.GetTrainingDescription() << " against the CPU, on one mini-batch with the default loss (" << FormatLossSpec(lossSpec) << ")" << std::endl << std::endl;
	}
	catch (const std::exception& e)
	{
		std::cout << "No GPU to use: " << e.what() << std::endl;

		return 1;
	}

	bool passed = true;

	try
	{
		passed = CheckGpu<3>(ActivationType::LeakyReLU, lossSpec, input, target) && passed;
		passed = CheckGpu<8>(ActivationType::LeakyReLU, lossSpec, input, target) && passed;
		passed = CheckGpu<8>(ActivationType::FastTanh, lossSpec, input, target) && passed;
	}
	catch (const std::exception& e)
	{
		std::cout << std::endl << "The GPU failed: " << e.what() << std::endl;

		return 1;
	}

	std::cout << std::endl << (passed ? "The GPU matches the CPU." : "The GPU doesn't match the CPU: training would use the CPU.") << std::endl;

	return passed ? 0 : 1;
}
#endif

// Parses --patience: a number of epochs, or a percentage of maxEpochs ("5%", rounded up, and at least 1 epoch). Throws
// std::invalid_argument with a readable message.
static PatienceOptions ParsePatience(const std::string& text, size_t maxEpochs)
{
	PatienceOptions patience;
	patience.Text = TrimSpaces(text);

	const bool percent = !patience.Text.empty() && (patience.Text.back() == '%');
	const std::string number(TrimSpaces(percent ? patience.Text.substr(0, patience.Text.size() - 1) : patience.Text));

	char* parseEnd = nullptr;

	if (percent)
	{
		const double value = number.empty() ? 0 : std::strtod(number.c_str(), &parseEnd);

		if (number.empty() || (*parseEnd != 0) || !(value > 0) || !(value <= 100))
			throw std::invalid_argument("\"" + text + "\" should be a percentage of the epochs, greater than 0% and at most 100%");

		patience.Epochs = std::max<size_t>(1, (size_t)std::ceil((value / 100) * (double)maxEpochs));

		return patience;
	}

	const unsigned long value = number.empty() ? 0 : std::strtoul(number.c_str(), &parseEnd, 10);

	if (number.empty() || (*parseEnd != 0) || (value < 1) || (number[0] == '-'))
		throw std::invalid_argument("\"" + text + "\" should be a number of epochs (at least 1), or a percentage of them like \"5%\"");

	patience.Epochs = (size_t)value;

	return patience;
}

// Parses --channels: one channel count, or a comma-separated list for a packed model. Returned smallest first.
// Throws std::invalid_argument with a readable message.
static std::vector<size_t> ParseChannels(const std::string& text)
{
	static const std::vector<size_t> supported = { 1, 2, 3, 4, 8, 16 };

	std::vector<size_t> channels;
	size_t start = 0;

	while (start <= text.size())
	{
		size_t end = text.find(',', start);

		if (end == std::string::npos)
			end = text.size();

		std::string item = text.substr(start, end - start);

		item.erase(0, item.find_first_not_of(' '));
		item.erase(item.find_last_not_of(' ') + 1);

		char* parseEnd = nullptr;
		unsigned long value = item.empty() ? 0 : std::strtoul(item.c_str(), &parseEnd, 10);

		if (item.empty() || (*parseEnd != 0))
			throw std::invalid_argument("\"" + text + "\" should be a channel count, or a comma-separated list of them");

		if (std::find(supported.begin(), supported.end(), (size_t)value) == supported.end())
			throw std::invalid_argument(std::to_string(value) + " channels isn't supported (supported: 1, 2, 3, 4, 8 and 16)");

		if (std::find(channels.begin(), channels.end(), (size_t)value) != channels.end())
			throw std::invalid_argument(std::to_string(value) + " channels is given more than once");

		channels.push_back((size_t)value);

		start = end + 1;
	}

	std::sort(channels.begin(), channels.end());

	return channels;
}

// Parses --activation. Throws std::invalid_argument with a readable message.
static ActivationType ParseActivation(const std::string& text)
{
	const std::string name = LossSpecDetail::ToLower(text);

	if (name == "leakyrelu")
		return ActivationType::LeakyReLU;

	if (name == "fasttanh")
		return ActivationType::FastTanh;

	throw std::invalid_argument("\"" + text + "\" isn't supported (supported: leakyrelu and fasttanh)");
}

// The threads training uses: --threads, or one for each physical core
static size_t EffectiveThreads(size_t numThreads)
{
	return (numThreads > 0) ? numThreads : ThreadAffinityManager::GetPhysicalCores().size();
}

static TuningSystem GetTuningSystem(size_t numThreads)
{
	TuningSystem system;

	system.Version = NCT_VERSION_STRING;
	system.Build = BuildDescription();

	system.Cpu = CpuName();
	system.Threads = EffectiveThreads(numThreads);

	return system;
}

#ifdef NCT_GPU
// What the saved --tune results were measured with that's different now ("GPU driver, thread count")
static std::string TuningDifferences(const TuningSystem& saved, const TuningSystem& current)
{
	std::string differences;

	auto compare = [&](std::string_view name, const auto& savedValue, const auto& currentValue)
	{
		if (savedValue != currentValue)
			differences += (differences.empty() ? "" : ", ") + std::string(name);
	};

	compare("nam-cpu-trainer version", saved.Version, current.Version);
	compare("build", saved.Build, current.Build);
	compare("CPU", saved.Cpu, current.Cpu);
	compare("thread count", saved.Threads, current.Threads);
	compare("GPU", saved.Gpu, current.Gpu);
	compare("GPU driver", saved.GpuDriver, current.GpuDriver);

	return differences;
}

// The --tune command that covers these model sizes (it tunes 3, 8 and 16 channels unless it's told otherwise)
static std::string TuneCommand(const std::vector<size_t>& channelSizes, size_t numThreads, const TuningFile& tuningFile)
{
	std::string command = "nam-cpu-trainer --tune";
	std::string channelList;
	bool usualSizes = true;

	for (size_t numChannels : channelSizes)
	{
		channelList += (channelList.empty() ? "" : ",") + std::to_string(numChannels);

		if ((numChannels != 3) && (numChannels != 8) && (numChannels != 16))
			usualSizes = false;
	}

	if (!usualSizes)
		command += " -c " + channelList;

	if (numThreads > 0)
		command += " -t " + std::to_string(numThreads);

	if (tuningFile.Given)
		command += " --tuning-file \"" + PathToUtf8(tuningFile.Path) + "\"";

	return command;
}

static void PrintTuningWarning(const std::string& reason, const std::string& command)
{
	const std::string line(80, '*');

	std::cout << line << std::endl;
	std::cout << "WARNING: " << reason << std::endl;
	std::cout << "Training may be slower than it could be. To find the fastest way to train, run:" << std::endl << std::endl;
	std::cout << "    " << command << std::endl << std::endl;
	std::cout << "It takes about 20 seconds on a fast GPU, longer on a slow one." << std::endl;
	std::cout << line << std::endl << std::endl;
}

// --tune's saved results, if there are any and they were measured on this system (with the same GPU, driver, threads
// and version of this program). Warns if there are none for some of the model sizes, unless there's no GPU, when there's
// nothing to choose between.
static std::optional<Tuning> LoadCurrentTuning(const std::vector<size_t>& channelSizes, size_t numThreads, const TuningFile& tuningFile)
{
	TuningSystem system = GetTuningSystem(numThreads);

	try
	{
		const gpugrad::GpuDevice device;

		system.Gpu = device.GetInfo().Name;
		system.GpuDriver = device.GetInfo().Driver;
	}
	catch (const std::exception&)
	{
		return std::nullopt;
	}

	std::optional<Tuning> tuning = LoadTuning(tuningFile.Path);

	// The GUI has its own popup for this, and looks for the "Ignoring" line
	const bool fromGui = (std::getenv("NCT_GUI") != nullptr);

	if (tuning && !(system == tuning->System))
	{
		if (fromGui)
			std::cout << "Ignoring the saved --tune results: they're for a different GPU, driver, CPU, thread count or version (run --tune again to update them)" << std::endl;
		else
			PrintTuningWarning("the saved --tune results are out of date, so they aren't used.\nChanged since then: " + TuningDifferences(tuning->System, system) + ".", TuneCommand(channelSizes, numThreads, tuningFile));

		return std::nullopt;
	}

	std::vector<size_t> untunedSizes;
	std::string untunedList;

	for (size_t numChannels : channelSizes)
	{
		if (tuning && tuning->Sizes.contains(numChannels))
			continue;

		untunedSizes.push_back(numChannels);
		untunedList += (untunedList.empty() ? "" : ", ") + std::to_string(numChannels);
	}

	if (!untunedSizes.empty() && !fromGui)
	{
		PrintTuningWarning(tuning ? ("--tune hasn't been run for " + untunedList + " channels.") : "--tune hasn't been run on this computer.", TuneCommand(untunedSizes, numThreads, tuningFile));
	}

	return tuning;
}
#endif

// --tune's data: the first part of the benchmark signal to train on, and a standard capture's validation section
struct TuneData
{
	// Enough segments for a few different mini-batches, at any model size's receptive field
	static constexpr size_t TrainFrames = 80 * 8192;

	std::vector<float> Signal = BenchmarkSignal();

	const float* Validation() const
	{
		return Signal.data() + Signal.size() - NamValidationFrames;
	}
};

// How long each of --tune's timings runs, in seconds
static constexpr double TuneSeconds = 0.75;

// Uniform weights are only chosen if they're faster by more than the timings vary
static constexpr double TuneMinGain = 0.02;

// A single kernel's time varies more than a whole step's
static constexpr double TuneMinKernelGain = 0.1;

static void PrintTuneTime(const std::string& name, double stepMs, double validationMs, double epochSeconds)
{
	std::cout << std::format("  {:<22} {:8.2f} ms a step, {:7.1f} ms to validate, about {:.3f} s an epoch", name, stepMs, validationMs, epochSeconds) << std::endl;
}

#ifdef NCT_GPU
// What each kernel takes in a step, in microseconds. (Each waits for the one before, so they add up to more than a real
// step.) Empty if the GPU can't time them.
template <int Channels>
static std::map<std::string, double> TimeKernels(A2IRTrainer<Channels>& trainer, A2GpuTrainer<Channels>& gpuTrainer, const float* signal)
{
	std::map<std::string, double> kernels;

	gpuTrainer.SetKernelTiming(true);

	trainer.TimeMiniBatches(signal, signal, TuneData::TrainFrames, false, 0);

	// One "reduce_partials" runs in every step
	const auto& times = gpuTrainer.GetKernelTimes();
	const auto steps = times.find("reduce_partials");

	if (steps != times.end())
	{
		for (const auto& [kernel, time] : times)
			kernels[kernel] = time.microseconds / (double)steps->second.count;
	}

	gpuTrainer.SetKernelTiming(false);

	return kernels;
}

// Finds the fastest limit on the weight-gradient kernel's sums per thread, prints the times, leaves the GPU trainer using it
// and returns it (0 for the default). On some GPUs and drivers the sums end up in memory rather than registers, which can
// be many times slower, and fewer per thread can avoid it. That shows in the kernel's own time, so to keep --tune short,
// whole steps aren't timed. Takes no time at sizes with too few sums for it to matter.
template <int Channels>
static uint32_t TuneWeightGrad(A2IRTrainer<Channels>& trainer, A2GpuTrainer<Channels>& gpuTrainer, const float* signal)
{
	gpuTrainer.SetWeightGradMaxSums(0);

	const uint32_t defaultLimit = gpuTrainer.GetWeightGradSumLimit();

	// The default first, then the other limits that split the work differently
	std::vector<uint32_t> limits = { 0 };
	std::vector<uint32_t> tiles = { gpugrad::WeightGradOutTile(Channels, Channels, defaultLimit) };

	for (uint32_t limit : { 128u, 64u, 32u })
	{
		const uint32_t tile = gpugrad::WeightGradOutTile(Channels, Channels, limit);

		if (std::find(tiles.begin(), tiles.end(), tile) == tiles.end())
		{
			limits.push_back(limit);
			tiles.push_back(tile);
		}
	}

	if (limits.size() == 1)
		return 0;

	std::vector<double> kernelTimes(limits.size(), std::numeric_limits<double>::max());

	// Twice each, in turn, so a passing slowdown doesn't decide it
	for (int round = 0; round < 2; round++)
	{
		for (size_t i = 0; i < limits.size(); i++)
		{
			gpuTrainer.SetWeightGradMaxSums(limits[i]);

			const std::map<std::string, double> kernels = TimeKernels<Channels>(trainer, gpuTrainer, signal);
			const auto time = kernels.find("conv_weight_grad");

			// The GPU can't time kernels
			if (time == kernels.end())
			{
				gpuTrainer.SetWeightGradMaxSums(0);

				return 0;
			}

			kernelTimes[i] = std::min(kernelTimes[i], time->second);
		}
	}

	const size_t fastest = std::min_element(kernelTimes.begin(), kernelTimes.end()) - kernelTimes.begin();
	const size_t chosen = (kernelTimes[fastest] < kernelTimes[0] * (1 - TuneMinKernelGain)) ? fastest : 0;

	auto shownLimit = [&](size_t i)
	{
		return (i == 0) ? defaultLimit : limits[i];
	};

	std::cout << "  GPU conv_weight_grad, microseconds a step by most sums per thread: ";

	for (size_t i = 0; i < limits.size(); i++)
		std::cout << std::format("{}{}: {:.0f}", (i == 0) ? "" : ", ", shownLimit(i), kernelTimes[i]);

	std::cout << " (using " << shownLimit(chosen) << ")" << std::endl;

	gpuTrainer.SetWeightGradMaxSums(limits[chosen]);

	// Only used if it matches the CPU. (The default is checked with the uniform weights.)
	if (chosen > 0)
	{
		const MiniBatchCheck check = trainer.CheckMiniBatchTrainer(signal, signal, TuneData::TrainFrames);

		if (!check.Passed())
		{
			std::cout << "  With " << limits[chosen] << ", the GPU doesn't match the CPU, so the default is used: " << check.Problem() << std::endl;

			gpuTrainer.SetWeightGradMaxSums(0);

			return 0;
		}
	}

	return limits[chosen];
}
#endif

// --tune for one model size: prints its times on the CPU and (with useGpu) the GPU, and returns the fastest way to train it
template <int Channels>
static TunedSize TuneSize(const TuneData& data, size_t numThreads, bool useGpu)
{
	std::cout << std::endl << Channels << " channels" << std::endl;

	std::mt19937 rand(123);

	A2IRTrainer<Channels> trainer = MakeTrainer<Channels>(ActivationType::LeakyReLU, numThreads, rand, IROptions(), TrainOn::Cpu);

	trainer.SetLoss(ParseLossSpec(DefaultLossSpec));

	// An epoch of a standard capture
	const size_t epochFrames = NamStandardInputFrames - NamTrainStartFrames - NamValidationFrames;
	const size_t epochBatches = TrainingData(epochFrames, trainer.GetTrainingSize(), trainer.GetReceptiveField()).Batches().size();
	const double epochSteps = std::ceil((double)epochBatches / (double)trainer.GetMiniBatchSize());

	const float* signal = data.Signal.data();

	const double cpuStepMs = trainer.TimeMiniBatches(signal, signal, TuneData::TrainFrames, true, TuneSeconds);
	const double cpuValidationMs = trainer.TimeValidation(data.Validation(), data.Validation(), NamValidationFrames, trainer.GetNumThreads());
	const double cpuEpoch = ((cpuStepMs * epochSteps) + cpuValidationMs) / 1000;

	PrintTuneTime("CPU", cpuStepMs, cpuValidationMs, cpuEpoch);

	TunedSize result;

#ifdef NCT_GPU
	if (!useGpu)
		return result;

	try
	{
		auto ownedGpuTrainer = MakeA2GpuTrainer<Channels>(trainer, ActivationType::LeakyReLU, false);
		A2GpuTrainer<Channels>& gpuTrainer = *ownedGpuTrainer;

		trainer.SetMiniBatchTrainer(std::move(ownedGpuTrainer));

		// First, so the uniform weights are only compared with what it chooses
		result.WeightGradMaxSums = TuneWeightGrad<Channels>(trainer, gpuTrainer, signal);

		// Without uniform weights, then with them
		double stepMs[2] = { std::numeric_limits<double>::max(), std::numeric_limits<double>::max() };
		double gpuStepMs[2] = { std::numeric_limits<double>::max(), std::numeric_limits<double>::max() };
		std::string checks;

		for (int uniform = 0; uniform < 2; uniform++)
		{
			gpuTrainer.SetUniformWeights(uniform != 0);

			const MiniBatchCheck check = trainer.CheckMiniBatchTrainer(signal, signal, TuneData::TrainFrames);

			checks += std::format("{}{:.2g} / {:.2g}", (uniform ? ", with uniform weights " : ""), check.ModelDifference, check.LossDifference);

			if (!check.Passed())
			{
				std::cout << "  The GPU doesn't match the CPU: " << check.Problem() << std::endl;

				return result;
			}
		}

		// Twice each, in turn, so a passing slowdown doesn't decide it
		for (int round = 0; round < 2; round++)
		{
			for (int uniform = 0; uniform < 2; uniform++)
			{
				gpuTrainer.SetUniformWeights(uniform != 0);

				gpuTrainer.SetStepTiming(true);

				stepMs[uniform] = std::min(stepMs[uniform], trainer.TimeMiniBatches(signal, signal, TuneData::TrainFrames, false, TuneSeconds / 2));
				gpuStepMs[uniform] = std::min(gpuStepMs[uniform], gpuTrainer.GetGpuStepMs());

				gpuTrainer.SetStepTiming(false);
			}
		}

		// The threads but one validate each epoch while the next one trains (with only one thread, it does so in between)
		const bool overlapped = (trainer.GetNumThreads() > 1);
		const double gpuValidationMs = overlapped ? trainer.TimeValidation(data.Validation(), data.Validation(), NamValidationFrames, trainer.GetNumThreads() - 1) : cpuValidationMs;

		double epochs[2];

		for (int uniform = 0; uniform < 2; uniform++)
		{
			const double trainMs = stepMs[uniform] * epochSteps;

			epochs[uniform] = (overlapped ? std::max(trainMs, gpuValidationMs) : (trainMs + gpuValidationMs)) / 1000;

			PrintTuneTime(uniform ? "GPU, uniform weights" : "GPU", stepMs[uniform], gpuValidationMs, epochs[uniform]);
		}

		// The rest of a step is the CPU's part, and waiting
		if (gpuStepMs[0] > 0)
			std::cout << std::format("  Of each step, {:.2f} ms is on the GPU, {:.2f} with uniform weights", gpuStepMs[0], gpuStepMs[1]) << std::endl;

		std::cout << "  GPU and CPU gradients differ by " << checks << " (MSE / default loss)" << std::endl;

		std::map<std::string, double> kernels[2];

		for (int uniform = 0; uniform < 2; uniform++)
		{
			gpuTrainer.SetUniformWeights(uniform != 0);

			kernels[uniform] = TimeKernels<Channels>(trainer, gpuTrainer, signal);
		}

		if (!kernels[0].empty())
		{
			std::cout << "  GPU kernels, microseconds a step (without / with uniform weights):" << std::endl;

			for (const auto& [kernel, microseconds] : kernels[0])
				std::cout << std::format("    {:<20} {:8.0f} / {:.0f}", kernel, microseconds, kernels[1][kernel]) << std::endl;
		}

		result.UniformWeights = (stepMs[1] < stepMs[0] * (1 - TuneMinGain));
		result.UseGpu = (epochs[result.UniformWeights ? 1 : 0] < cpuEpoch);

		std::cout << "  Fastest: " << (result.UseGpu ? (result.UniformWeights ? "GPU, uniform weights" : "GPU") : "CPU");

		if (result.UseGpu && (result.WeightGradMaxSums > 0))
			std::cout << ", up to " << result.WeightGradMaxSums << " sums";

		std::cout << std::endl;
	}
	catch (const std::exception& e)
	{
		std::cout << "  The GPU failed: " << e.what() << std::endl;

		return TunedSize();
	}
#else
	(void)useGpu;
#endif

	return result;
}

static TunedSize TuneSize(size_t numChannels, const TuneData& data, size_t numThreads, bool useGpu)
{
	switch (numChannels)
	{
		case 1:
			return TuneSize<1>(data, numThreads, useGpu);
		case 2:
			return TuneSize<2>(data, numThreads, useGpu);
		case 3:
			return TuneSize<3>(data, numThreads, useGpu);
		case 4:
			return TuneSize<4>(data, numThreads, useGpu);
		case 8:
			return TuneSize<8>(data, numThreads, useGpu);
		case 16:
			return TuneSize<16>(data, numThreads, useGpu);
	}

	throw std::invalid_argument(std::to_string(numChannels) + " channels isn't supported");
}

// --tune: times each model size on the CPU and the GPU, prints a report (with nothing in it that identifies the user, so
// it can be shared), and saves the fastest choices for auto mode. Returns the exit code.
static int RunTune(const std::vector<size_t>& channelSizes, size_t numThreads, const TuningFile& tuningFile)
{
	std::error_code error;

	if (tuningFile.Given && std::filesystem::exists(tuningFile.Path, error) && !LoadTuning(tuningFile.Path))
	{
		std::cerr << std::endl << "Invalid --tuning-file: " << PathToUtf8(tuningFile.Path) << " exists and isn't a tuning file, so it won't be overwritten" << std::endl;

		return 1;
	}

	Tuning tuning;
	tuning.System = GetTuningSystem(numThreads);

	std::cout << std::endl << "=== nam-cpu-trainer tuning report ===" << std::endl << std::endl;
	std::cout << "Version: " << tuning.System.Version << " (" << tuning.System.Build << ")" << std::endl;
	std::cout << "System: " << SystemDescription() << std::endl;
	std::cout << "CPU: " << tuning.System.Cpu << ", training on " << tuning.System.Threads << " threads (" << ThreadAffinityManager::GetPhysicalCores().size() << " cores, " <<
		std::thread::hardware_concurrency() << " hardware threads)" << std::endl;

	bool useGpu = false;

#ifdef NCT_GPU
	try
	{
		const gpugrad::GpuDevice device;
		const gpugrad::GpuDeviceInfo& info = device.GetInfo();

		tuning.System.Gpu = info.Name;
		tuning.System.GpuDriver = info.Driver;

		std::cout << "GPU: " << info.Name << " (" << info.Type << std::format(", {:.1f} GB)", (double)info.MemoryBytes / (1 << 30)) << std::endl;
		std::cout << "GPU driver: " << info.Driver << ", Vulkan " << info.VulkanVersion << std::endl;
		std::cout << "GPU limits: subgroups of " << info.SubgroupSize << ", uniform buffers of " << info.MaxUniformBytes << " bytes, aligned to " << info.UniformOffsetAlignment << std::endl;

		useGpu = true;
	}
	catch (const std::exception& e)
	{
		std::cout << "GPU: none to use (" << e.what() << ")" << std::endl;
	}
#else
	std::cout << "GPU: not supported by this build" << std::endl;
#endif

	// How long it takes is in the report, to keep an eye on it as tests are added
	using Clock = std::chrono::steady_clock;

	const Clock::time_point start = Clock::now();
	std::string sizeTimes;

	const TuneData data;

	for (size_t numChannels : channelSizes)
	{
		const Clock::time_point sizeStart = Clock::now();

		tuning.Sizes[numChannels] = TuneSize(numChannels, data, numThreads, useGpu);

		sizeTimes += std::format("{}{} channels {:.1f} s", (sizeTimes.empty() ? "" : ", "), numChannels, std::chrono::duration<double>(Clock::now() - sizeStart).count());
	}

	std::cout << std::endl << std::format("Tuning took {:.1f} s ({})", std::chrono::duration<double>(Clock::now() - start).count(), sizeTimes) << std::endl;

	std::cout << std::endl << "=== end of report ===" << std::endl << std::endl;

	// Sizes tuned earlier on the same system stay
	if (std::optional<Tuning> earlier = LoadTuning(tuningFile.Path); earlier && (earlier->System == tuning.System))
		tuning.Sizes.insert(earlier->Sizes.begin(), earlier->Sizes.end());

	if (!SaveTuning(tuning, tuningFile.Path))
	{
		std::cerr << "Couldn't save the results to " << PathToUtf8(tuningFile.Path) << std::endl;

		return 1;
	}

	std::cout << "Saved to " << PathToUtf8(tuningFile.Path) << ". Training " << (tuningFile.Given ? "with this --tuning-file, and " : "") << "without --gpu or --cpu" << (tuningFile.Given ? "," : "") << " now uses " << (useGpu ? "the fastest for each model size." : "the CPU.") << std::endl;

	return 0;
}

// An option's value: from the command line if it's given there, otherwise from the --config file if that sets it,
// otherwise the option's default. Only for options that have a default.
template <typename T>
static T OptionValue(const argparse::ArgumentParser& program, std::string_view option, const std::optional<T>& configValue)
{
	if (!program.is_used(option) && configValue)
		return *configValue;

	return program.get<T>(option);
}

// An option's value: from the command line if it's given there, otherwise from the --config file (nothing if it doesn't
// set it). For options with no default.
template <typename T>
static std::optional<T> OptionalValue(const argparse::ArgumentParser& program, std::string_view option, const std::optional<T>& configValue)
{
	if (program.is_used(option))
		return program.get<T>(option);

	return configValue;
}

int main(int argc, char* argv[])
{
	argparse::ArgumentParser program("nam-cpu-trainer", NCT_VERSION_STRING);

	program.set_usage_max_line_width(TerminalWidth() - 2);

	program.add_argument("-i", "--input")
		.nargs(1)
		.metavar("<input.wav>")
		.help(WrapHelp("Input .wav file used for the capture (required, except with --benchmark)"));

	program.add_argument("-o", "--output")
		.nargs(1)
		.metavar("<output.wav>")
		.help(WrapHelp("Output (captured) .wav file (required, except with --benchmark)"));

	program.add_argument("--config")
		.nargs(1)
		.metavar("<config.json>")
		.help(WrapHelp("Read option values from this JSON file. Options given on the command line override it. It's laid out like the \"nam_cpu_trainer\" section of a trained model's metadata (see the README)"));

	program.add_argument("-c", "--channels")
		.default_value(std::string("3,8"))
		.nargs(1)
		.metavar("<channels>")
		.help(WrapHelp("Number of channels. A comma-separated list (like the default) trains a model of each size and packs them into one .nam file, like NAM's standard A2 (3 and 8 channels). A single value writes a plain model. Supported sizes: 1, 2, 3, 4, 8 and 16", "[default: \"3,8\"]"));

	program.add_argument("-t", "--threads")
		.nargs(1)
		.metavar("<numThreads>")
		.help(WrapHelp("Number of threads (defaults to the number of physical cores)"))
		.scan<'i', int>();

	program.add_argument("-e", "--epochs")
		.default_value(1000)
		.nargs(1, 1)
		.metavar("<maxEpochs>")
		.help(WrapHelp("Maximum number of epochs to train for", "[default: 1000]"))
		.scan<'i', int>();

	program.add_argument("--patience")
		.nargs(1)
		.metavar("<epochs|percent%>")
		.help(WrapHelp("Stop training a model once its validation ESR hasn't improved for this many epochs, keeping the best epoch. A number of epochs (\"50\"), or a percentage of --epochs (\"5%\", rounded up). Validation ESR is noisy from one epoch to the next, so a short patience can stop a model that is still improving. A packed model's sizes each stop on their own (off by default)"));

	program.add_argument("--train-section")
		.default_value(std::string(NamTrainSection))
		.nargs(1)
		.metavar("<start:end>")
		.help(WrapHelp("The part of the capture to train on, in seconds from the start (a negative number counts back from the end). Either side can be left out: no start is the start of the capture, or the end of the validation section if that comes first; no end is the end of the capture, or the start of the validation section if that comes after. \"13:\" (the default) trains from 13 s to the validation section, \":30\" on the first 30 s", "[default: \"13:\"]"));

	program.add_argument("--validation-section")
		.default_value(std::string(NamValidationSection))
		.nargs(1)
		.metavar("<start:end>")
		.help(WrapHelp("The part of the capture to validate on, like --train-section. It can come before or after the training section. \"-9:\" (the default) is the last 9 s, \":9\" the first 9 s", "[default: \"-9:\"]"));

	program.add_argument("--delay")
		.default_value(std::string("auto"))
		.nargs(1)
		.metavar("<samples|auto>")
		.help(WrapHelp("How many samples the output lags behind the input (negative if it's ahead). The output is moved by this much to line up before training. \"auto\" measures it from the two blips before the training section in NAM's standard (v3) input file. By default, files without the blips are trained on as they are; giving --delay auto makes that an error", "[default: \"auto\"]"));

	program.add_argument("-r", "--rand")
		.nargs(1, 1)
		.metavar("<randomSeed>")
		.help(WrapHelp("Random seed, for repeatability (by default a random seed is used, and recorded in the model)"))
		.scan<'i', int>();

	program.add_argument("--input-noise")
		.nargs(1, 1)
		.metavar("<dBFS>")
		.help(WrapHelp("Add Gaussian noise at this RMS level (e.g. -75) to the training input (off by default)"))
		.scan<'g', float>();

	program.add_argument("-l", "--loss")
		.default_value(std::string(DefaultLossSpec))
		.nargs(1)
		.metavar("<lossSpec>")
		.help(WrapHelp(LossHelp(), std::format("[default: \"{}\"]", DefaultLossSpec)));

	program.add_argument("--lr")
		.default_value(0.004f)
		.nargs(1, 1)
		.metavar("<learningRate>")
		.help(WrapHelp("Starting learning rate (see --lr-decay). A lower rate (e.g. 0.001) can suit --init, which otherwise starts training with large steps that can move it away from a good starting model", "[default: 0.004]"))
		.scan<'g', float>();

	program.add_argument("--lr-decay")
		.default_value(0.993f)
		.nargs(1, 1)
		.metavar("<decay>")
		.help(WrapHelp("Factor the learning rate is multiplied by after each epoch, greater than 0 and at most 1 (1 keeps it constant)", "[default: 0.993]"))
		.scan<'g', float>();

	program.add_argument("--init")
		.nargs(1)
		.metavar("<model.nam>")
		.help(WrapHelp("Start training from this model's weights instead of random ones. It must be an A2 model with the same channel count and activation (from a packed model, the submodel with that channel count is used)"));

	program.add_argument("--activation")
		.default_value(std::string("leakyrelu"))
		.nargs(1)
		.metavar("<name>")
		.help(WrapHelp("Activation function: leakyrelu (the standard A2's) or fasttanh. fasttanh is smooth, which avoids the texture leakyrelu can add to slowly fading notes, but isn't a standard A2, so some players may not support it or may run it more slowly", "[default: leakyrelu]"));

	program.add_argument("--ir")
		.nargs(1)
		.metavar("<taps>")
		.help(WrapHelp("Train an impulse response of this many samples (2 to 8192) after the A2 model, along with it. The .nam file is then a \"Sequential\" model, which needs a player that supports those (off by default)"))
		.scan<'i', int>();

	program.add_argument("--ir-lr-scale")
		.nargs(1)
		.metavar("<scale>")
		.help(WrapHelp("Learning rate for the --ir impulse response, as a fraction of --lr (by default sqrt(16 / taps), so 0.25 for 256 taps)"))
		.scan<'g', float>();

	program.add_argument("--gpu")
		.flag()
		.help(WrapHelp("Train on the GPU (Vulkan), in GPU builds, or stop with an error if that isn't possible. Validation still runs on the CPU threads. Not with --ir yet. Without --gpu or --cpu, GPU builds train on a discrete GPU or an Apple GPU if there is one, and otherwise on the CPU"));

	program.add_argument("--cpu")
		.flag()
		.help(WrapHelp("Train on the CPU, even in GPU builds"));

	program.add_argument("--gpu-check")
		.flag()
		.help(WrapHelp("Check the GPU against the CPU on made-up audio (no other options needed), print the results and timings, and exit. The exit code is 0 if the GPU matches the CPU"));

	program.add_argument("--tune")
		.flag()
		.help(WrapHelp("Time training on the CPU and the GPU (no other options needed), print a report, and save which is faster for each model size. Later training without --gpu or --cpu uses that. Tunes 3 and 8 channels unless --channels is given; --threads is used too, and other options are ignored. The report is also useful to send with a question about speed. Run it again after changing the GPU, its driver or this program's version"));

	program.add_argument("--tuning-file")
		.nargs(1)
		.metavar("<tuning.json>")
		.help(WrapHelp("With --tune, save the results to this file; otherwise, train with the results in it. The usual saved results are then neither used nor changed. As with those, results from a different system (or version) are ignored, with a warning"));

	program.add_argument("--benchmark")
		.flag()
		.help(WrapHelp("Train on a generated signal instead of a capture (without -i and -o), and write no model: for comparing training speed between computers, the GPU and the CPU, or versions. The signal is as long as NAM's standard input file, so epochs take as long as with a standard capture, and the model learns to copy it. It trains for 100 epochs unless --epochs is given, and the other options work as for training. Prints each model size's time"));

	program.add_argument("--stop-file")
		.nargs(1)
		.metavar("<path>")
		.help(WrapHelp("Stop training after the epoch in which this file appears, as with ctrl-c (keeping the best epoch so far, and writing the model). The file is removed when it's used, and must not exist at the start. For stopping runs that have no console to press ctrl-c in"));

	program.add_argument("-m", "--metadata")
		.append()
		.metavar("<key=value>")
		.help(WrapHelp("Add a key=value pair to the model's metadata. Can be given more than once, e.g.:\n"
			"    -m name=\"Boss SD-1\" -m modeled_by=Mike\n"
			"NAM's standard keys include name, modeled_by, gear_make, gear_model, gear_type, tone_type, input_level_dbu and output_level_dbu", "[may be repeated]"));

	// --gpu-check runs on its own, without the options training requires
	if (std::any_of(argv + 1, argv + argc, [](const char* arg) { return std::string_view(arg) == "--gpu-check"; }))
	{
		std::cout << std::endl << "nam-cpu-trainer v" << NCT_VERSION_STRING << std::endl << std::endl;

#ifdef NCT_GPU
		return RunGpuCheck();
#else
		std::cout << "This build of nam-cpu-trainer has no GPU support" << std::endl;

		return 1;
#endif
	}

	try
	{
		program.parse_args(ArgumentsWithDashValues(argc, argv, { "--train-section", "--validation-section", "--delay" }));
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

	TuningFile tuningFile;

	if (program.is_used("--tuning-file"))
	{
		tuningFile.Path = program.get("--tuning-file");
		tuningFile.Given = true;
	}

	// --tune needs none of the options training requires
	if (program.get<bool>("--tune"))
	{
		const int tuneThreads = program.is_used("--threads") ? program.get<int>("--threads") : 0;

		if ((tuneThreads < 0) || ((size_t)tuneThreads > ThreadAffinityManager::GetPhysicalCores().size()))
		{
			std::cerr << std::endl << "Invalid --threads: " << tuneThreads << " should be from 1 to the number of physical cores" << std::endl;

			return 1;
		}

		try
		{
			return RunTune(program.is_used("--channels") ? ParseChannels(program.get("--channels")) : std::vector<size_t>{ 3, 8 }, (size_t)tuneThreads, tuningFile);
		}
		catch (const std::invalid_argument& e)
		{
			std::cerr << std::endl << "Invalid --channels: " << e.what() << std::endl;

			return 1;
		}
	}

	// The capture's files, or (--benchmark) none
	CaptureSource source;
	source.Benchmark = program.get<bool>("--benchmark");

	const bool hasInput = program.is_used("--input");
	const bool hasOutput = program.is_used("--output");

	if (source.Benchmark ? (hasInput || hasOutput) : !(hasInput && hasOutput))
	{
		std::cerr << std::endl << "Commandline parse error: " << (source.Benchmark ? "--benchmark trains on a generated signal: leave out -i and -o" :
			"-i (--input) and -o (--output) are required") << std::endl << std::endl;
		std::cerr << program;

		return 1;
	}

	std::filesystem::path outputNAMPath;

	if (!source.Benchmark)
	{
		source.Input = program.get("--input");
		source.Target = program.get("--output");

		outputNAMPath = source.Target;
		outputNAMPath.replace_extension(".nam");
	}

	std::cout << std::endl << "nam-cpu-trainer v" << NCT_VERSION_STRING << std::endl;
	std::cout << "Copyright 2026 Mike Oliphant (https://github.com/mikeoliphant/nam-cpu-trainer)" << std::endl << std::endl;

	//TestNAM(R"(C:\Code\NeuralCpuTrainer\BossWN-a2lite.nam)");


	//std::cout << sizeof(A2BackpropT<float, 1, 8, A2KernelSizes, A2Dilations>) << std::endl;

	std::filesystem::path configPath;
	TrainerConfig config;

	if (program.is_used("--config"))
	{
		configPath = program.get("--config");

		try
		{
			config = LoadTrainerConfig(configPath);
		}
		catch (const std::exception& e)
		{
			std::cerr << std::endl << "Invalid --config: " << PathToUtf8(configPath) << ": " << e.what() << std::endl;

			return 1;
		}
	}

	// An option's name for messages, with the config file's setting if that's where its value came from (an option's
	// default is always valid, so a value that isn't from the command line is from the config file)
	auto optionName = [&](std::string_view option, std::string_view configKey)
	{
		if (program.is_used(option))
			return std::string(option);

		return std::format("{} (\"{}\" in {})", option, configKey, PathToUtf8(configPath));
	};

	std::vector<size_t> channelSizes;

	try
	{
		channelSizes = ParseChannels(OptionValue<std::string>(program, "--channels", config.Channels));
	}
	catch (const std::invalid_argument& e)
	{
		std::cerr << std::endl << "Invalid " << optionName("--channels", "channels") << ": " << e.what() << std::endl;

		return 1;
	}

	ActivationType activationType;

	try
	{
		activationType = ParseActivation(OptionValue<std::string>(program, "--activation", config.Activation));
	}
	catch (const std::invalid_argument& e)
	{
		std::cerr << std::endl << "Invalid " << optionName("--activation", "activation") << ": " << e.what() << std::endl;

		return 1;
	}

	DataSections sections;

	// Trimmed: a value starting with "-" has a space before it (ArgumentsWithDashValues)
	sections.TrainText = TrimSpaces(OptionValue<std::string>(program, "--train-section", config.TrainSection));
	sections.ValidationText = TrimSpaces(OptionValue<std::string>(program, "--validation-section", config.ValidationSection));

	try
	{
		sections.Train = ParseCaptureSection(sections.TrainText);
	}
	catch (const std::exception& e)
	{
		std::cerr << std::endl << "Invalid " << optionName("--train-section", "data.train.section") << ": " << e.what() << std::endl;

		return 1;
	}

	try
	{
		sections.Validation = ParseCaptureSection(sections.ValidationText);
	}
	catch (const std::exception& e)
	{
		std::cerr << std::endl << "Invalid " << optionName("--validation-section", "data.validation.section") << ": " << e.what() << std::endl;

		return 1;
	}

	sections.DelayText = TrimSpaces(OptionValue<std::string>(program, "--delay", config.Delay));

	try
	{
		sections.Delay = ParseCaptureDelay(sections.DelayText);
	}
	catch (const std::exception& e)
	{
		std::cerr << std::endl << "Invalid " << optionName("--delay", "data.delay.setting") << ": " << e.what() << std::endl;

		return 1;
	}

	// Not for a config file's "auto": one copied from a model's metadata has it when it was only the default
	sections.Delay.NeedBlips = program.is_used("--delay");

	const int threadsOption = OptionalValue<int>(program, "--threads", config.Threads).value_or(0);

	if (threadsOption < 0)
	{
		std::cerr << std::endl << "Invalid " << optionName("--threads", "threads") << ": " << threadsOption << " should be 1 or more" << std::endl;

		return 1;
	}

	size_t numThreads = (size_t)threadsOption;

	if (program.get<bool>("--gpu") && program.get<bool>("--cpu"))
	{
		std::cerr << std::endl << "Invalid options: --gpu and --cpu can't be used together" << std::endl;

		return 1;
	}

#ifdef NCT_GPU
	TrainOn trainOn = TrainOn::Auto;
#else
	TrainOn trainOn = TrainOn::Cpu;
#endif

	if (program.get<bool>("--gpu"))
		trainOn = TrainOn::Gpu;
	else if (program.get<bool>("--cpu"))
		trainOn = TrainOn::Cpu;

	size_t maxEpochs = (size_t)OptionValue<int>(program, "--epochs", config.Epochs);

	// A benchmark is 100 epochs, unless --epochs (or the config file) says otherwise: training's default of 1000 is far
	// more than comparing speeds needs
	if (source.Benchmark && !program.is_used("--epochs") && !config.Epochs)
		maxEpochs = 100;

	PatienceOptions patience;

	if (const std::optional<std::string> patienceText = OptionalValue<std::string>(program, "--patience", config.Patience))
	{
		try
		{
			patience = ParsePatience(*patienceText, maxEpochs);
		}
		catch (const std::invalid_argument& e)
		{
			std::cerr << std::endl << "Invalid " << optionName("--patience", "epochs.patience") << ": " << e.what() << std::endl;

			return 1;
		}
	}

	const float learningRate = OptionValue<float>(program, "--lr", config.LearningRate);

	if (!(learningRate > 0) || !std::isfinite(learningRate))
	{
		std::cerr << std::endl << "Invalid " << optionName("--lr", "optimizer.lr") << ": " << learningRate << " should be a positive number" << std::endl;

		return 1;
	}

	const float learningRateDecay = OptionValue<float>(program, "--lr-decay", config.LearningRateDecay);

	if (!(learningRateDecay > 0) || !(learningRateDecay <= 1))
	{
		std::cerr << std::endl << "Invalid " << optionName("--lr-decay", "optimizer.lr_decay") << ": " << learningRateDecay << " should be greater than 0 and at most 1" << std::endl;

		return 1;
	}

	IROptions ir;

	if (const std::optional<int> irTaps = OptionalValue<int>(program, "--ir", config.IRTaps))
	{
		const int taps = *irTaps;

		if ((taps < 2) || (taps > 8192))
		{
			std::cerr << std::endl << "Invalid " << optionName("--ir", "ir.taps") << ": " << taps << " should be from 2 to 8192" << std::endl;

			return 1;
		}

		ir.Taps = (size_t)taps;

		// Adam's steps are about the same size for every weight, so the more taps, the more each step changes the sound
		ir.LearningRateScale = std::min(1.0f, std::sqrt(16.0f / (float)taps));
	}

	// --ir on the command line replaces the config file's whole impulse response: its lr_scale would be for its own taps
	const std::optional<float> irLearningRateScale = OptionalValue<float>(program, "--ir-lr-scale", program.is_used("--ir") ? std::nullopt : config.IRLearningRateScale);

	if (irLearningRateScale)
	{
		ir.LearningRateScale = *irLearningRateScale;

		if (ir.Taps == 0)
		{
			std::cerr << std::endl << "Invalid " << optionName("--ir-lr-scale", "ir.lr_scale") << ": there is no impulse response (--ir)" << std::endl;

			return 1;
		}

		if (!(ir.LearningRateScale >= 0) || !std::isfinite(ir.LearningRateScale))
		{
			std::cerr << std::endl << "Invalid " << optionName("--ir-lr-scale", "ir.lr_scale") << ": " << ir.LearningRateScale << " should be 0 or more" << std::endl;

			return 1;
		}
	}

	if (ir.Taps > 0)
	{
		if (trainOn == TrainOn::Gpu)
		{
			std::cerr << std::endl << "Invalid --ir: the GPU (--gpu) can't train an impulse response yet" << std::endl;

			return 1;
		}

		trainOn = TrainOn::Cpu;
	}

	// Always use an explicit seed, so it can be recorded in the model and the run reproduced
	unsigned int seed;

	if (program.is_used("--rand"))
		seed = (unsigned int)program.get<int>("--rand");
	else if (config.Seed)
		seed = *config.Seed;
	else
		seed = std::random_device{}();

	LossSpec lossSpec;

	try
	{
		lossSpec = ParseLossSpec(OptionValue<std::string>(program, "--loss", config.Loss));
	}
	catch (const std::invalid_argument& e)
	{
		std::cerr << std::endl << "Invalid " << optionName("--loss", "loss") << ": " << e.what() << std::endl;

		return 1;
	}

	MetadataPairs userMetadata;

	try
	{
		if (program.is_used("--metadata"))
			userMetadata = ParseMetadata(program.get<std::vector<std::string>>("--metadata"), TrainerKey);
	}
	catch (const std::invalid_argument& e)
	{
		std::cerr << std::endl << "Invalid --metadata: " << e.what() << std::endl;

		return 1;
	}

	std::optional<InitSource> initSource;

	std::optional<std::filesystem::path> initPath = program.is_used("--init") ? std::filesystem::path(program.get("--init")) : config.Init;

	if (initPath)
	{
		initSource.emplace();
		initSource->Name = PathToUtf8(initPath->filename());

		try
		{
			std::ifstream initStream(*initPath, std::ifstream::binary);

			if (!initStream)
				throw std::runtime_error("couldn't open the file");

			initStream >> initSource->File;

			for (size_t numChannels : channelSizes)
			{
				CheckInitModel(initSource->File, numChannels, activationType, ir.Taps);
			}
		}
		catch (const std::exception& e)
		{
			std::cerr << std::endl << "Invalid " << optionName("--init", "init") << ": " << PathToUtf8(*initPath) << ": " << e.what() << std::endl;

			return 1;
		}
	}

	if (tuningFile.Given && !LoadTuning(tuningFile.Path))
	{
		std::cerr << std::endl << "Invalid --tuning-file: " << PathToUtf8(tuningFile.Path) << " doesn't exist or isn't a tuning file (--tune with the same --tuning-file writes one)" << std::endl;

		return 1;
	}

	if (program.is_used("--stop-file"))
	{
		stopFile = std::filesystem::path(program.get("--stop-file"));

		std::error_code error;

		if (std::filesystem::exists(stopFile, error))
		{
			std::cerr << std::endl << "Invalid --stop-file: " << PathToUtf8(stopFile) << " already exists (delete it first)" << std::endl;

			return 1;
		}
	}

	const bool packed = (channelSizes.size() > 1);

	std::string channelList;

	for (size_t c : channelSizes)
		channelList += (channelList.empty() ? "" : ", ") + std::to_string(c);

	// Before anything else is printed, so its warning isn't missed
	std::optional<Tuning> tuning;

#ifdef NCT_GPU
	if (trainOn != TrainOn::Cpu)
		tuning = LoadCurrentTuning(channelSizes, numThreads, tuningFile);
#endif

	if (!configPath.empty())
		std::cout << "Config: " << PathToUtf8(configPath) << std::endl;

	std::cout << "Training NAM A2 with " << channelList << " channels" << (packed ? " (packed into one model)" : "") << std::endl;

	if (ir.Taps > 0)
		std::cout << "Impulse response: " << ir.Taps << " taps, learning rate scale " << std::format("{:g}", ir.LearningRateScale) << std::endl;

	std::cout << "Loss: " << FormatLossSpec(lossSpec) << std::endl;
	std::cout << "Random seed: " << seed << std::endl;

	if (patience.Epochs > 0)
		std::cout << "Patience: " << patience.Epochs << " epochs" << (patience.Text.ends_with('%') ? " (" + patience.Text + " of " + std::to_string(maxEpochs) + ")" : "") << " without a new best validation ESR" << std::endl;

	if (initSource)
		std::cout << "Initial weights: " << initSource->Name << std::endl;

	if (!stopFile.empty())
		std::cout << "Stop file: " << PathToUtf8(stopFile) << " (create it to stop training after the current epoch)" << std::endl;

	for (const auto& [key, value] : userMetadata)
		std::cout << "Metadata: " << key << " = " << value << std::endl;

	std::optional<float> inputNoiseDb = OptionalValue<float>(program, "--input-noise", config.InputNoiseDb);

	// Ctrl-C (or the stop file) stops training after the current epoch, skipping any remaining model sizes. What has been
	// trained is written.
	stopDetail = "keeping the best epoch so far, and skipping any remaining model sizes";

	StartStopHandling();

	// Smallest first: it trains fastest, so a capture that isn't converging shows up soonest
	std::vector<TrainedModel> models;

	for (size_t i = 0; i < channelSizes.size(); i++)
	{
		const size_t numChannels = channelSizes[i];

		if (packed)
			std::cout << std::endl << "=== " << numChannels << " channels (model " << (i + 1) << " of " << channelSizes.size() << ") ===" << std::endl;

		// Each size starts from the same seed, so its model is the same as training that size on its own
		std::mt19937 rand(seed);

		// --tune's result for this size, if any: in auto mode, it chooses between the CPU and the GPU
		const TunedSize* tuned = (tuning && tuning->Sizes.contains(numChannels)) ? &tuning->Sizes.at(numChannels) : nullptr;

		TrainOn sizeTrainOn = trainOn;

		if (tuned && (trainOn == TrainOn::Auto))
		{
			std::cout << "Training on the " << (tuned->UseGpu ? "GPU" : "CPU") << ": --tune found it faster for " << numChannels << " channels" << std::endl;

			if (!tuned->UseGpu)
				sizeTrainOn = TrainOn::Cpu;
		}

		A2Types modelTrainerObj;

		try
		{
			modelTrainerObj = GetTrainer(numChannels, activationType, numThreads, rand, ir, sizeTrainOn, tuned);
		}
		catch (const std::runtime_error& e)
		{
			if (trainOn != TrainOn::Auto)
			{
				std::cerr << std::endl << "Can't train on the GPU: " << e.what() << std::endl;

				return 1;
			}

			std::cout << std::endl << "Not training on the GPU (" << e.what() << "), so training on the CPU" << std::endl;

			// The CPU from now on, for any remaining sizes too, from the same start as the failed attempt
			trainOn = TrainOn::Cpu;
			sizeTrainOn = TrainOn::Cpu;

			rand.seed(seed);

			modelTrainerObj = GetTrainer(numChannels, activationType, numThreads, rand, ir, TrainOn::Cpu);
		}

		// Seeded from the (already copied) trainer seed, so --rand makes the noise repeatable too
		std::mt19937 noiseRand(rand());

		std::optional<TrainedModel> model;

		std::visit([&](auto& modelTrainer)
		{
			model = TrainNAM(modelTrainer, source, maxEpochs, learningRate, learningRateDecay, numChannels, inputNoiseDb, noiseRand, lossSpec, seed, initSource ? &*initSource : nullptr, ir, patience, sections);

			// A GPU that failed its check against the CPU isn't tried again for the remaining sizes
			if constexpr (!std::is_same_v<std::decay_t<decltype(modelTrainer)>, std::nullptr_t>)
			{
				if ((sizeTrainOn == TrainOn::Auto) && !modelTrainer.HasMiniBatchTrainer())
					trainOn = TrainOn::Cpu;
			}

		}, modelTrainerObj);

		if (!model)
			return 1;

		models.push_back(std::move(*model));

		if (StopRequested())
			break;	// stopped with ctrl-c: skip any remaining sizes
	}

	if (source.Benchmark)
	{
		std::cout << std::endl << "Benchmark finished (no model written)" << std::endl;

		return 0;
	}

	// Two or more trained models are packed. A single one (including when a packed run was stopped during its first
	// model) is written as a plain model.
	std::string modelJson;

	if (models.size() > 1)
	{
		modelJson = PackedModelJson(models, userMetadata, TrainerKey, PackedTrainerInfo(models, lossSpec, seed, initSource ? &*initSource : nullptr, ir));
	}
	else
	{
		modelJson = PlainModelJson(models.front(), userMetadata);
	}

	std::ofstream namStream(outputNAMPath);

	namStream << modelJson;

	std::string writtenSizes;

	for (const TrainedModel& trained : models)
		writtenSizes += (writtenSizes.empty() ? "" : ", ") + std::to_string(trained.Channels);

	std::cout << std::endl;

	if (models.size() < channelSizes.size())
		std::cout << "Stopped early: only the " << writtenSizes << " channel model" << ((models.size() > 1) ? "s were" : " was") << " trained" << std::endl;

	std::cout << "Wrote " << ((models.size() > 1) ? "packed model" : "model") << " (" << writtenSizes << " channels) to " << outputNAMPath.string() << std::endl;

	return 0;
}
