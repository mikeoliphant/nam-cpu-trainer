// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

// Reading and writing A2 .nam files: starting weights from an existing model, and the JSON for a trained model, plain or
// packed ("SlimmableContainer"), with its metadata and loudness

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "Audio.h"
#include "json.hpp"
#include "NAM.h"
#include "a2json.h"
#include "Util.h"

namespace namtrain
{
	// Starting weights from an existing model, for one channel count
	struct InitModel
	{
		std::vector<float> Weights;	// in the trainer's weight order, without the trailing head_scale
		double HeadScale = 0;
		std::optional<double> TargetScale;	// the target normalization scale it was trained with, if nam-cpu-trainer wrote it
		std::vector<float> IRWeights;	// the taps after the first (which is 1) of the impulse response after it. Empty if none
	};

	// The A2 model in a model from a .nam file: the first one of a sequential model, otherwise the model itself
	inline const nlohmann::json& GetA2Json(const nlohmann::json& model)
	{
		if (model.value("architecture", "") != "Sequential")
			return model;

		const nlohmann::json& models = model.at("config").at("models");

		if (models.empty())
			throw std::invalid_argument("the sequential model is empty");

		return models[0];
	}

	// Reads the impulse response of a sequential model (an A2 model, then a "Linear" one) into init. The trainer's first tap
	// is always 1, so the file's goes into the head scale.
	inline void LoadInitIR(const nlohmann::json& sequential, size_t numIRTaps, InitModel& init)
	{
		const nlohmann::json& models = sequential.at("config").at("models");

		if ((models.size() != 2) || (models[1].value("architecture", "") != "Linear"))
			throw std::invalid_argument("the sequential model isn't an A2 model followed by an impulse response");

		const nlohmann::json& config = models[1].at("config");

		if (config.at("bias").get<bool>() || (config.value("in_channels", 1) != 1) || (config.value("out_channels", 1) != 1))
			throw std::invalid_argument("the impulse response has a bias, or more than one channel");

		std::vector<float> taps = models[1].at("weights").get<std::vector<float>>();

		if (taps.size() > numIRTaps)
			throw std::invalid_argument(std::format("has a {} tap impulse response, training {}", taps.size(), (numIRTaps == 0) ? "none" : std::to_string(numIRTaps)));

		const double firstTap = taps.empty() ? 0.0 : taps[0];

		if ((firstTap == 0) || !std::isfinite(firstTap))
			throw std::invalid_argument("the first tap of the impulse response isn't usable");

		init.HeadScale *= firstTap;

		for (size_t i = 1; i < taps.size(); i++)
			init.IRWeights.push_back((float)(taps[i] / firstTap));
	}

	template <int... values>
	inline std::vector<int> SequenceToVector(std::integer_sequence<int, values...>)
	{
		return { values... };
	}

	// The starting weights for a model with numChannels channels and numWeights weights, from a parsed .nam file: a plain
	// A2 model, or a packed one with a submodel of that size. activationType is the trainer's activation. Throws
	// std::invalid_argument with a readable message if the file doesn't hold a matching model.
	//
	// The model can also have an impulse response after it, if one of at least the same length is being trained: numIRTaps
	// taps (0 for none). numWeights doesn't include it.
	//
	// The model has to be for sampleRate, the capture's. Without one (if it isn't known yet), that isn't checked.
	inline InitModel LoadInitModel(const nlohmann::json& file, size_t numChannels, size_t numWeights, ActivationType activationType, size_t numIRTaps = 0,
		std::optional<uint32_t> sampleRate = NamSampleRate)
	{
		const nlohmann::json* model = &file;

		if (file.value("architecture", "") == "SlimmableContainer")
		{
			model = nullptr;

			for (const nlohmann::json& submodel : file.at("config").at("submodels"))
			{
				const nlohmann::json& candidate = submodel.at("model");
				const nlohmann::json& layers = GetA2Json(candidate).at("config").at("layers");

				if (!layers.empty() && (layers[0].value("channels", (size_t)0) == numChannels))
				{
					model = &candidate;

					break;
				}
			}

			if (model == nullptr)
				throw std::invalid_argument(std::format("the packed model has no {} channel submodel", numChannels));
		}

		// The metadata is the whole model's, but everything else is the A2 model's
		const nlohmann::json* wholeModel = model;

		model = &GetA2Json(*wholeModel);

		if (model->value("architecture", "") != "WaveNet")
			throw std::invalid_argument("not a WaveNet (A2) model");

		const double modelSampleRate = model->contains("sample_rate") ? model->at("sample_rate").get<double>() : (double)NamSampleRate;

		if (sampleRate && (modelSampleRate != (double)*sampleRate))
			throw std::invalid_argument(std::format("sample rate is {}, not {}", modelSampleRate, *sampleRate));

		const nlohmann::json& layers = model->at("config").at("layers");

		if (layers.size() != 1)
			throw std::invalid_argument(std::format("has {} layer arrays, A2 has 1", layers.size()));

		const nlohmann::json& layer = layers[0];
		const size_t channels = layer.at("channels").get<size_t>();

		if (channels != numChannels)
			throw std::invalid_argument(std::format("has {} channels, training {}", channels, numChannels));

		if (layer.at("kernel_sizes").get<std::vector<int>>() != SequenceToVector(A2KernelSizes{}))
			throw std::invalid_argument("kernel sizes don't match A2");

		if (layer.at("dilations").get<std::vector<int>>() != SequenceToVector(A2Dilations{}))
			throw std::invalid_argument("dilations don't match A2");

		const nlohmann::json expectedActivation = nlohmann::json::parse(NamActivationJson(activationType));

		for (const nlohmann::json& activation : layer.at("activation"))
		{
			if (activation != expectedActivation)
				throw std::invalid_argument(std::format("activation is {}, training {}", activation.dump(), expectedActivation.dump()));
		}

		if (layer.contains("gating_mode"))
		{
			for (const nlohmann::json& gating : layer.at("gating_mode"))
			{
				if (gating != "none")
					throw std::invalid_argument("uses gating, which A2 doesn't");
			}
		}

		std::vector<float> weights = model->at("weights").get<std::vector<float>>();

		// The .nam weights end with the head scale
		if (weights.size() != (numWeights + 1))
			throw std::invalid_argument(std::format("has {} weights, a {} channel A2 model has {}", weights.size(), numChannels, numWeights + 1));

		InitModel init;

		init.HeadScale = weights.back();

		weights.pop_back();
		init.Weights = std::move(weights);

		if ((init.HeadScale == 0) || !std::isfinite(init.HeadScale))
			throw std::invalid_argument(std::format("head scale {} isn't usable", init.HeadScale));

		if (model != wholeModel)
			LoadInitIR(*wholeModel, numIRTaps, init);

		if (wholeModel->contains("metadata"))
		{
			const nlohmann::json& metadata = wholeModel->at("metadata");

			if (metadata.contains("nam_cpu_trainer") && metadata.at("nam_cpu_trainer").contains("target_normalization"))
			{
				double targetScale = metadata.at("nam_cpu_trainer").at("target_normalization").at("scale").get<double>();

				if ((targetScale > 0) && std::isfinite(targetScale))
					init.TargetScale = targetScale;
			}
		}

		return init;
	}

	// Training uses a fixed head scale against the normalized target, so the head weights are scaled to make the starting
	// model's output match the init model's: at the normalized level it was trained at, if nam-cpu-trainer wrote it
	// (making the scale 1), otherwise at its real level, normalized the same way as this capture's target. Returns the
	// factor the head weights were scaled by.
	inline double ScaleInitHeadWeights(InitModel& init, size_t numHeadWeights, double targetScale, double trainHeadScale)
	{
		const double headWeightScale = init.HeadScale * init.TargetScale.value_or(targetScale) / trainHeadScale;

		for (size_t i = init.Weights.size() - numHeadWeights; i < init.Weights.size(); i++)
		{
			init.Weights[i] = (float)(init.Weights[i] * headWeightScale);
		}

		return headWeightScale;
	}

	// Pink noise from a fixed seed, so it is the same signal every run and on every platform (std::mt19937's output is
	// fully specified, unlike std::uniform_real_distribution's)
	inline std::vector<float> GeneratePinkNoise(size_t numSamples, float targetDbRms = -15.0f, unsigned int seed = 12345)
	{
		if (numSamples == 0) return std::vector<float>();

		std::vector<float> noise(numSamples);

		// Convert target dB RMS to a linear RMS amplitude value
		const float targetLinearRms = std::pow(10.0f, targetDbRms / 20.0f);

		// Voss-McCartney algorithm setup (12 octaves)
		const int numRows = 12;
		std::vector<float> rows(numRows, 0.0f);
		float runningSum = 0.0f;

		std::mt19937 generator(seed);

		// Uniform in [-1, 1)
		auto dist = [](std::mt19937& gen) { return (float)(((double)gen() / 4294967296.0) * 2.0 - 1.0); };

		for (int i = 0; i < numRows; ++i) {
			rows[i] = dist(generator);
			runningSum += rows[i];
		}

		// Generate raw pink noise and compute the sum for DC offset
		double sampleSum = 0.0;

		for (size_t i = 0; i < numSamples; ++i)
		{
			int rowToUpdate = 0;
			size_t index = i + 1;

			while ((index & 1) == 0 && rowToUpdate < numRows - 1)
			{
				rowToUpdate++;
				index >>= 1;
			}

			runningSum -= rows[rowToUpdate];
			rows[rowToUpdate] = dist(generator);
			runningSum += rows[rowToUpdate];

			float sample = runningSum + dist(generator);
			noise[i] = sample;
			sampleSum += sample;
		}

		// Remove DC offset (ensures RMS calculation reflects true AC energy)
		float mean = static_cast<float>(sampleSum / numSamples);
		double sumSquares = 0.0;

		for (size_t i = 0; i < numSamples; ++i)
		{
			noise[i] -= mean;
			sumSquares += static_cast<double>(noise[i]) * noise[i];
		}

		// Calculate current RMS and apply the target scaling factor
		float currentRms = std::sqrt(static_cast<float>(sumSquares / numSamples));

		if (currentRms > 0.0f)
		{
			float scaleFactor = targetLinearRms / currentRms;

			for (float& sample : noise)
			{
				sample *= scaleFactor;
			}
		}

		return noise;
	}

	// The .nam "loudness": the model's output RMS level (dB) on 1 s of -15 dBFS pink noise. Uses the trainer's current
	// model, as it would be exported (head scale included). sampleRate is the model's.
	template <typename ModelTrainer>
	inline double MeasureLoudness(ModelTrainer& trainer, uint32_t sampleRate = NamSampleRate)
	{
		size_t receptiveField = trainer.GetModel().GetReceptiveField();

		std::vector<float> noise = GeneratePinkNoise(sampleRate);
		noise.insert(noise.begin(), receptiveField, 0.0f);

		std::vector<float> noiseOutput(noise.size());

		trainer.VerifyModel(noise.data(), noiseOutput.data(), noise.size());

		return GetRMSLevel(noiseOutput.data() + receptiveField, noiseOutput.size() - receptiveField);
	}

	// The .nam "gain": how much the model compresses, from 0 (its output level follows the input's) to 1 (the same output
	// level whatever the input's). As the standard trainer calculates it, from the output level at 11 evenly spaced input
	// gains from 0 to 1, but on the noise MeasureLoudness uses. Some players won't load a model without it.
	template <typename ModelTrainer>
	inline double MeasureGain(ModelTrainer& trainer, uint32_t sampleRate = NamSampleRate)
	{
		constexpr size_t numLevels = 11;

		size_t receptiveField = trainer.GetModel().GetReceptiveField();

		std::vector<float> noise = GeneratePinkNoise(sampleRate);
		noise.insert(noise.begin(), receptiveField, 0.0f);

		std::vector<float> scaledNoise(noise.size());
		std::vector<float> noiseOutput(noise.size());

		double levelSum = 0.0;
		double level = 0.0;

		for (size_t i = 0; i < numLevels; ++i)
		{
			const float inputGain = (float)i / (float)(numLevels - 1);

			for (size_t j = 0; j < noise.size(); ++j)
				scaledNoise[j] = noise[j] * inputGain;

			trainer.VerifyModel(scaledNoise.data(), noiseOutput.data(), scaledNoise.size());

			level = std::pow(10.0, GetRMSLevel(noiseOutput.data() + receptiveField, noiseOutput.size() - receptiveField) / 20.0);
			levelSum += level;
		}

		// The sum if every level were the full input's, and if the levels rose in a straight line from 0
		const double maxSum = level * numLevels;
		const double minSum = 0.5 * maxSum;

		// A silent (or broken) model
		if (!std::isfinite(levelSum) || (maxSum <= 0.0))
			return 0.0;

		return std::clamp((levelSum - minSum) / (maxSum - minSum), 0.0, 1.0);
	}

	// The current date and time as a .nam "date" object
	inline std::string CurrentDateJson()
	{
		auto now = std::chrono::system_clock::now();
		auto system_days = std::chrono::floor<std::chrono::days>(now);
		std::chrono::year_month_day ymd{ system_days };
		std::chrono::hh_mm_ss hms{ std::chrono::floor<std::chrono::seconds>(now - system_days) };

		return std::format(
			"{{ "
			" \"year\": {},"
			" \"month\": {},"
			" \"day\": {},"
			" \"hour\": {},"
			" \"minute\": {},"
			" \"second\": {}"
			" }}",
			int(ymd.year()),
			unsigned(ymd.month()),
			unsigned(ymd.day()),
			hms.hours().count(),
			hms.minutes().count(),
			hms.seconds().count()
		);
	}

	// Indents every line after the first, so multi-line JSON can be placed inside another JSON template
	inline std::string IndentJson(std::string json, const std::string& indent)
	{
		// Templates start with a newline
		while (!json.empty() && ((json.front() == '\n') || (json.front() == '\r')))
			json.erase(0, 1);

		while (!json.empty() && ((json.back() == '\n') || (json.back() == '\r')))
			json.pop_back();

		ReplaceVariable(json, "\n", "\n" + indent);

		return json;
	}

	// User-supplied "key=value" strings for the model's metadata, in the order given
	using MetadataPairs = std::vector<std::pair<std::string, std::string>>;

	// NAM's standard metadata fields that are numbers. Players may not load a model that has them as strings.
	inline bool IsNumericMetadata(std::string_view key)
	{
		return (key == "input_level_dbu") || (key == "output_level_dbu");
	}

	// Parses "key=value" metadata arguments (as given on the command line). trainerKey is the trainer's own metadata
	// section, which can't be overridden (nor can date, loudness and gain). Throws std::invalid_argument with a readable
	// message.
	inline MetadataPairs ParseMetadata(const std::vector<std::string>& args, std::string_view trainerKey)
	{
		// Keys the trainer writes itself
		const std::vector<std::string> reservedKeys = { "date", "loudness", "gain", std::string(trainerKey) };

		MetadataPairs pairs;

		for (const std::string& arg : args)
		{
			size_t equals = arg.find('=');

			if (equals == std::string::npos)
				throw std::invalid_argument("\"" + arg + "\" should be key=value");

			std::string key = CommandLineToUtf8(arg.substr(0, equals));
			std::string value = CommandLineToUtf8(arg.substr(equals + 1));

			if (key.empty())
				throw std::invalid_argument("\"" + arg + "\" has an empty key");

			if (std::find(reservedKeys.begin(), reservedKeys.end(), key) != reservedKeys.end())
				throw std::invalid_argument("\"" + key + "\" is set by the trainer and can't be overridden");

			// As JSON has numbers, since that's how it's written
			if (IsNumericMetadata(key) && !nlohmann::json::parse(value, nullptr, false).is_number())
				throw std::invalid_argument("\"" + key + "\" should be a number, not \"" + value + "\"");

			for (const auto& [existingKey, existingValue] : pairs)
			{
				if (existingKey == key)
					throw std::invalid_argument("\"" + key + "\" is given more than once");
			}

			pairs.emplace_back(std::move(key), std::move(value));
		}

		return pairs;
	}

	// JSON members for the metadata pairs, one per line, each followed by a comma, to sit in the template's metadata object
	inline std::string MetadataToJson(const MetadataPairs& pairs)
	{
		std::string json;

		for (const auto& [key, value] : pairs)
		{
			// Escaped by nlohmann; any invalid UTF-8 becomes U+FFFD instead of throwing
			auto quote = [](const std::string& text) { return nlohmann::json(text).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace); };

			json += "\n    " + quote(key) + ": " + (IsNumericMetadata(key) ? value : quote(value)) + ",";
		}

		return json;
	}

	// The trainer's own section of the metadata, indented to sit inside a template's "metadata" object
	inline std::string TrainerInfoJson(const nlohmann::ordered_json& trainerInfo)
	{
		std::string trainerInfoStr = trainerInfo.dump(2);

		ReplaceVariable(trainerInfoStr, "\n", "\n    ");

		return trainerInfoStr;
	}

	// A trained model: its complete .nam JSON (with a {{USER_METADATA}} placeholder still in it, filled in when the file is
	// written), and what a packed container needs to know about it
	struct TrainedModel
	{
		size_t Channels = 0;
		std::string Json;
		double Loudness = 0;
		double Gain = 0;
		uint32_t SampleRate = NamSampleRate;
	};

	// A sample rate as .nam files have it ("48000.0")
	inline std::string SampleRateToJson(uint32_t sampleRate)
	{
		return std::format("{:.1f}", (double)sampleRate);
	}

	// A float at full precision (9 significant digits), always written as one: "1.0", not "1". Some players' own JSON parsers
	// may tell integers from floats, and the official trainer writes them this way.
	inline std::string FloatToJson(double value)
	{
		std::string json = std::format("{:.9g}", value);

		// Has neither a decimal point nor an exponent (and isn't "inf" or "nan")
		if (json.find_first_of(".en") == std::string::npos)
			json += ".0";

		return json;
	}

	inline std::string WeightsToJson(const std::vector<float>& weights)
	{
		std::string weightStr;

		for (size_t i = 0; i < weights.size(); ++i) {
			weightStr += FloatToJson(weights[i]);

			if (i < weights.size() - 1) {
				weightStr += ", ";
			}
		}

		return weightStr;
	}

	// A trained A2 model's .nam JSON. weights are in the trainer's order and end with the head scale. The metadata gets
	// the trainer's own section as trainerKey: trainerInfo. Model is the trainer's A2 model type, and activationType
	// the activation it was trained with.
	//
	// With an impulse response (irTaps, starting with the current sample's tap), it is a sequential model. sampleRate is
	// that of the capture it was trained on.
	template <typename Model>
	inline TrainedModel A2ModelJson(size_t numChannels, const std::vector<float>& weights, double loudness, double gain, std::string_view trainerKey, const nlohmann::ordered_json& trainerInfo, const std::vector<float>& irTaps = {}, ActivationType activationType = ActivationType::LeakyReLU,
		uint32_t sampleRate = NamSampleRate)
	{
		// One "activation" entry per layer
		std::string activationStr;

		for (size_t i = 0; i < Model::NumLayers; i++)
		{
			if (i > 0)
				activationStr += ",\n          ";

			activationStr += NamActivationJson(activationType);
		}

		// {{USER_METADATA}} is left in, to be filled in when the file is written: a plain model gets the user metadata, but
		// the models in a packed file don't (it goes in the container). Filling it in last also means placeholder-like text
		// in the user's values is left alone.
		std::vector<std::pair<std::string, std::string>> variables =
		{
			{"{{TRAINER_KEY}}", std::string(trainerKey) },
			{"{{SAMPLE_RATE}}", SampleRateToJson(sampleRate) },
			{"{{CHANNELS}}", std::to_string(numChannels) },
			{"{{HEAD_KERNEL_SIZE}}", std::to_string(Model::HeadKernelSize) },
			{"{{HEADSCALE}}", FloatToJson(weights[weights.size() - 1]) },	// full precision, so it matches the last weight
			{"{{DATE}}", CurrentDateJson() },
			{"{{LOUDNESS}}", std::to_string(loudness) },
			{"{{GAIN}}", std::to_string(gain) },
			{"{{WEIGHTS}}", WeightsToJson(weights) },
			{"{{ACTIVATIONS}}", activationStr },
			{"{{TRAINER_INFO}}", TrainerInfoJson(trainerInfo) }
		};

		std::string jsonOutStr = std::string(A2JsonData);

		if (!irTaps.empty())
		{
			ReplaceVariable(jsonOutStr, "{{METADATA}}", "");	// the sequential model has it

			std::string sequentialStr = std::string(A2IRJsonData);

			ReplaceVariable(sequentialStr, "{{A2_MODEL}}", IndentJson(jsonOutStr, "      "));
			ReplaceVariable(sequentialStr, "{{IR_TAPS}}", std::to_string(irTaps.size()));
			ReplaceVariable(sequentialStr, "{{IR_WEIGHTS}}", WeightsToJson(irTaps));

			jsonOutStr = sequentialStr;
		}

		ReplaceVariable(jsonOutStr, "{{METADATA}}", std::string(MetadataJsonData));

		for (const auto& [variable, value] : variables)
		{
			ReplaceVariable(jsonOutStr, variable, value);
		}

		TrainedModel model;

		model.Channels = numChannels;
		model.Json = jsonOutStr;
		model.Loudness = loudness;
		model.Gain = gain;
		model.SampleRate = sampleRate;

		return model;
	}

	// A single model's .nam file, with the user's metadata
	inline std::string PlainModelJson(const TrainedModel& model, const MetadataPairs& userMetadata)
	{
		std::string json = model.Json;

		ReplaceVariable(json, "{{USER_METADATA}}", MetadataToJson(userMetadata));

		return json;
	}

	// A packed ("SlimmableContainer") .nam file holding the models, smallest first. A player picks the first model whose
	// max_value is above its size setting (0 to 1), so the thresholds are spread evenly, with the largest model at 1.0.
	// The top-level loudness, gain and sample rate are the largest model's (all have the same sample rate). The container's metadata gets the user's metadata, and the trainer's
	// own section as trainerKey: trainerInfo.
	inline std::string PackedModelJson(const std::vector<TrainedModel>& models, const MetadataPairs& userMetadata, std::string_view trainerKey, const nlohmann::ordered_json& trainerInfo)
	{
		std::string submodels;

		for (size_t i = 0; i < models.size(); i++)
		{
			const double maxValue = (i == models.size() - 1) ? 1.0 : (double)(i + 1) / (double)models.size();

			if (i > 0)
				submodels += ",\n";

			submodels += "      {\n";
			submodels += "        \"max_value\": " + FloatToJson(maxValue) + ",\n";
			std::string modelJson = models[i].Json;

			ReplaceVariable(modelJson, "{{USER_METADATA}}", "");	// the user metadata goes in the container

			submodels += "        \"model\": " + IndentJson(modelJson, "        ") + "\n";
			submodels += "      }";
		}

		// Substituted in this order. The submodels and user-supplied text go last, so placeholder-like text in them is left
		// alone.
		std::vector<std::pair<std::string, std::string>> variables =
		{
			{"{{TRAINER_KEY}}", std::string(trainerKey) },
			{"{{SAMPLE_RATE}}", SampleRateToJson(models.back().SampleRate) },
			{"{{DATE}}", CurrentDateJson() },
			{"{{LOUDNESS}}", std::to_string(models.back().Loudness) },
			{"{{GAIN}}", std::to_string(models.back().Gain) },
			{"{{TRAINER_INFO}}", TrainerInfoJson(trainerInfo) },
			{"{{SUBMODELS}}", submodels },
			{"{{USER_METADATA}}", MetadataToJson(userMetadata) }
		};

		std::string json = std::string(PackedJsonData);

		for (const auto& [variable, value] : variables)
		{
			ReplaceVariable(json, variable, value);
		}

		return json;
	}
}
