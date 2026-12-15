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
	};

	template <int... values>
	inline std::vector<int> SequenceToVector(std::integer_sequence<int, values...>)
	{
		return { values... };
	}

	// The starting weights for a model with numChannels channels and numWeights weights, from a parsed .nam file: a plain
	// A2 model, or a packed one with a submodel of that size. ActivationJson is the trainer's activation entry. Throws
	// std::invalid_argument with a readable message if the file doesn't hold a matching model.
	inline InitModel LoadInitModel(const nlohmann::json& file, size_t numChannels, size_t numWeights, std::string_view activationJson)
	{
		const nlohmann::json* model = &file;

		if (file.value("architecture", "") == "SlimmableContainer")
		{
			model = nullptr;

			for (const nlohmann::json& submodel : file.at("config").at("submodels"))
			{
				const nlohmann::json& candidate = submodel.at("model");
				const nlohmann::json& layers = candidate.at("config").at("layers");

				if (!layers.empty() && (layers[0].value("channels", (size_t)0) == numChannels))
				{
					model = &candidate;

					break;
				}
			}

			if (model == nullptr)
				throw std::invalid_argument(std::format("the packed model has no {} channel submodel", numChannels));
		}

		if (model->value("architecture", "") != "WaveNet")
			throw std::invalid_argument("not a WaveNet (A2) model");

		if (model->contains("sample_rate") && (model->at("sample_rate").get<double>() != 48000.0))
			throw std::invalid_argument(std::format("sample rate is {}, not 48000", model->at("sample_rate").get<double>()));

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

		const nlohmann::json expectedActivation = nlohmann::json::parse(activationJson);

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

		if (model->contains("metadata"))
		{
			const nlohmann::json& metadata = model->at("metadata");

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
	// model, as it would be exported (head scale included).
	template <typename ModelTrainer>
	inline double MeasureLoudness(ModelTrainer& trainer)
	{
		size_t receptiveField = trainer.GetModel().GetReceptiveField();

		std::vector<float> noise = GeneratePinkNoise(NamSampleRate);
		noise.insert(noise.begin(), receptiveField, 0.0f);

		std::vector<float> noiseOutput(noise.size());

		trainer.VerifyModel(noise.data(), noiseOutput.data(), noise.size());

		return GetRMSLevel(noiseOutput.data() + receptiveField, noiseOutput.size() - receptiveField);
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

	// Parses "key=value" metadata arguments (as given on the command line). trainerKey is the trainer's own metadata
	// section, which can't be overridden (nor can date and loudness). Throws std::invalid_argument with a readable
	// message.
	inline MetadataPairs ParseMetadata(const std::vector<std::string>& args, std::string_view trainerKey)
	{
		// Keys the trainer writes itself
		const std::vector<std::string> reservedKeys = { "date", "loudness", std::string(trainerKey) };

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

			json += "\n    " + quote(key) + ": " + quote(value) + ",";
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
	};

	// A trained A2 model's .nam JSON. weights are in the trainer's order and end with the head scale. The metadata gets
	// the trainer's own section as trainerKey: trainerInfo. Model is the trainer's model type (for its activation).
	template <typename Model>
	inline TrainedModel A2ModelJson(size_t numChannels, const std::vector<float>& weights, double loudness, std::string_view trainerKey, const nlohmann::ordered_json& trainerInfo)
	{
		std::string weightStr;

		for (size_t i = 0; i < weights.size(); ++i) {
			std::format_to(std::back_inserter(weightStr), "{:.9g}", weights[i]);

			if (i < weights.size() - 1) {
				weightStr += ", ";
			}
		}

		// One "activation" entry per layer, from the model's activation type
		std::string activationStr;

		for (size_t i = 0; i < Model::NumLayers; i++)
		{
			if (i > 0)
				activationStr += ",\n          ";

			activationStr += Model::ActivationJson;
		}

		// {{USER_METADATA}} is left in, to be filled in when the file is written: a plain model gets the user metadata, but
		// the models in a packed file don't (it goes in the container). Filling it in last also means placeholder-like text
		// in the user's values is left alone.
		std::vector<std::pair<std::string, std::string>> variables =
		{
			{"{{TRAINER_KEY}}", std::string(trainerKey) },
			{"{{CHANNELS}}", std::to_string(numChannels) },
			{"{{HEAD_KERNEL_SIZE}}", std::to_string(Model::HeadKernelSize) },
			{"{{HEADSCALE}}", std::format("{:.9g}", weights[weights.size() - 1]) },	// full precision, so it matches the last weight
			{"{{DATE}}", CurrentDateJson() },
			{"{{LOUDNESS}}", std::to_string(loudness) },
			{"{{WEIGHTS}}", weightStr },
			{"{{ACTIVATIONS}}", activationStr },
			{"{{TRAINER_INFO}}", TrainerInfoJson(trainerInfo) }
		};

		std::string jsonOutStr = std::string(A2JsonData);

		for (const auto& [variable, value] : variables)
		{
			ReplaceVariable(jsonOutStr, variable, value);
		}

		TrainedModel model;

		model.Channels = numChannels;
		model.Json = jsonOutStr;
		model.Loudness = loudness;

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
	// The top-level loudness is the largest model's. The container's metadata gets the user's metadata, and the trainer's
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
			submodels += std::format("        \"max_value\": {:.9g},\n", maxValue);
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
			{"{{DATE}}", CurrentDateJson() },
			{"{{LOUDNESS}}", std::to_string(models.back().Loudness) },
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
