// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

// The --config file: option values to use when they aren't given on the command line. It's laid out like the
// "nam_cpu_trainer" section nam-cpu-trainer writes to a .nam file's metadata, so a section copied from a .nam file is a
// valid config. The section's results (validation ESR, completed epochs, where the data sections were, ...) are ignored.

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "json.hpp"
#include "Util.h"

// The option values a --config file sets. Each is empty if the file doesn't set it.
struct TrainerConfig
{
	std::optional<std::string> Channels;	// as a --channels list
	std::optional<std::string> Activation;
	std::optional<std::string> Loss;
	std::optional<unsigned int> Seed;
	std::optional<std::filesystem::path> Init;	// a relative path in the file is relative to the file's folder
	std::optional<int> Threads;
	std::optional<int> Epochs;
	std::optional<std::string> Patience;	// as a --patience value: a number of epochs, or a percentage like "5%"
	std::optional<int> IRTaps;
	std::optional<float> IRLearningRateScale;
	std::optional<float> InputNoiseDb;
	std::optional<float> LearningRate;
	std::optional<float> LearningRateDecay;
	std::optional<std::string> TrainSection;	// as a --train-section "start:end"
	std::optional<std::string> ValidationSection;
	std::optional<std::string> Delay;	// as a --delay value: a number of samples, or "auto"
};

namespace TrainerConfigDetail
{
	// Throws std::invalid_argument if the object has a key that isn't in known. prefix is the object's place in the
	// file ("" for the top level, otherwise like "optimizer."), for messages.
	inline void CheckKeys(const nlohmann::json& object, const std::string& prefix, std::initializer_list<std::string_view> known)
	{
		for (const auto& [key, value] : object.items())
		{
			if (std::find(known.begin(), known.end(), key) == known.end())
				throw std::invalid_argument("\"" + prefix + key + "\" isn't a setting");
		}
	}

	inline const nlohmann::json& Object(const nlohmann::json& value, const std::string& key)
	{
		if (!value.is_object())
			throw std::invalid_argument("\"" + key + "\" should be an object");

		return value;
	}

	inline std::string String(const nlohmann::json& value, const std::string& key)
	{
		if (!value.is_string())
			throw std::invalid_argument("\"" + key + "\" should be a string");

		return value.get<std::string>();
	}

	inline float Number(const nlohmann::json& value, const std::string& key)
	{
		if (!value.is_number())
			throw std::invalid_argument("\"" + key + "\" should be a number");

		return (float)value.get<double>();
	}

	// A whole number from minimum to maximum
	inline int64_t Integer(const nlohmann::json& value, const std::string& key, int64_t minimum, int64_t maximum)
	{
		const std::string rangeMessage = "\"" + key + "\" should be a whole number from " + std::to_string(minimum) + " to " + std::to_string(maximum);

		if (!value.is_number_integer())
			throw std::invalid_argument(rangeMessage);

		// Too big for an int64_t
		if (value.is_number_unsigned() && (value.get<uint64_t>() > (uint64_t)std::numeric_limits<int64_t>::max()))
			throw std::invalid_argument(rangeMessage);

		const int64_t integer = value.get<int64_t>();

		if ((integer < minimum) || (integer > maximum))
			throw std::invalid_argument(rangeMessage);

		return integer;
	}

	inline int Int(const nlohmann::json& value, const std::string& key)
	{
		return (int)Integer(value, key, std::numeric_limits<int>::min(), std::numeric_limits<int>::max());
	}

	// "channels": a channel count, a list of them (as a packed model's section has), or a --channels string
	inline std::string ChannelList(const nlohmann::json& value)
	{
		if (value.is_string())
			return value.get<std::string>();

		if (!value.is_array())
			return std::to_string(Integer(value, "channels", 1, std::numeric_limits<int>::max()));

		std::string list;

		for (const nlohmann::json& item : value)
			list += (list.empty() ? "" : ",") + std::to_string(Integer(item, "channels", 1, std::numeric_limits<int>::max()));

		if (list.empty())
			throw std::invalid_argument("\"channels\" is an empty list");

		return list;
	}
}

// Reads a --config file. Throws std::exception with a readable message if it can't be read, or has a bad setting.
inline TrainerConfig LoadTrainerConfig(const std::filesystem::path& path)
{
	using namespace TrainerConfigDetail;

	std::ifstream stream(path, std::ifstream::binary);

	if (!stream)
		throw std::runtime_error("couldn't open the file");

	nlohmann::json json;

	stream >> json;

	if (!json.is_object())
		throw std::invalid_argument("it should be a JSON object");

	// "version", "validation_esr" and "target_normalization" are results, which a section copied from a .nam file has, so
	// they're allowed (and ignored)
	CheckKeys(json, "", { "version", "channels", "activation", "loss", "seed", "init", "threads", "epochs", "validation_esr", "ir", "input_noise_dbfs", "target_normalization", "optimizer", "data" });

	TrainerConfig config;

	if (json.contains("channels"))
		config.Channels = ChannelList(json.at("channels"));

	if (json.contains("activation"))
		config.Activation = String(json.at("activation"), "activation");

	if (json.contains("loss"))
		config.Loss = String(json.at("loss"), "loss");

	if (json.contains("seed"))
		config.Seed = (unsigned int)Integer(json.at("seed"), "seed", 0, std::numeric_limits<unsigned int>::max());

	if (json.contains("init"))
	{
		const std::string init = String(json.at("init"), "init");

		std::filesystem::path initPath(std::u8string(init.begin(), init.end()));

		if (initPath.is_relative())
			initPath = path.parent_path() / initPath;

		config.Init = initPath;
	}

	if (json.contains("threads"))
		config.Threads = (int)Integer(json.at("threads"), "threads", 1, std::numeric_limits<int>::max());

	// The number of epochs, or as written to a .nam file: { "requested": ..., "patience": ..., "completed": ..., "best": ... }
	if (json.contains("epochs"))
	{
		const nlohmann::json& epochs = json.at("epochs");

		if (epochs.is_object())
		{
			CheckKeys(epochs, "epochs.", { "requested", "patience", "completed", "best" });

			if (epochs.contains("requested"))
				config.Epochs = (int)Integer(epochs.at("requested"), "epochs.requested", 1, std::numeric_limits<int>::max());

			// A number of epochs, or a percentage string like "5%" (checked along with --patience)
			if (epochs.contains("patience"))
			{
				const nlohmann::json& patience = epochs.at("patience");

				if (patience.is_string())
					config.Patience = patience.get<std::string>();
				else
					config.Patience = std::to_string(Integer(patience, "epochs.patience", 1, std::numeric_limits<int>::max()));
			}
		}
		else
		{
			config.Epochs = (int)Integer(epochs, "epochs", 1, std::numeric_limits<int>::max());
		}
	}

	if (json.contains("ir"))
	{
		const nlohmann::json& ir = Object(json.at("ir"), "ir");

		CheckKeys(ir, "ir.", { "taps", "lr_scale" });

		if (ir.contains("taps"))
			config.IRTaps = Int(ir.at("taps"), "ir.taps");

		if (ir.contains("lr_scale"))
			config.IRLearningRateScale = Number(ir.at("lr_scale"), "ir.lr_scale");
	}

	if (json.contains("input_noise_dbfs"))
		config.InputNoiseDb = Number(json.at("input_noise_dbfs"), "input_noise_dbfs");

	// "segment" and "mini_batch" are fixed (not options), so they're ignored
	if (json.contains("optimizer"))
	{
		const nlohmann::json& optimizer = Object(json.at("optimizer"), "optimizer");

		CheckKeys(optimizer, "optimizer.", { "lr", "lr_decay", "segment", "mini_batch" });

		if (optimizer.contains("lr"))
			config.LearningRate = Number(optimizer.at("lr"), "optimizer.lr");

		if (optimizer.contains("lr_decay"))
			config.LearningRateDecay = Number(optimizer.at("lr_decay"), "optimizer.lr_decay");
	}

	// The data sections: { "train": { "section": "13:" }, "validation": { "section": "-9:" },
	// "delay": { "setting": "auto" } }, as written to a .nam file (where the sections also have their start_seconds and
	// end_seconds in that capture, and the delay its samples and measured, results). Older versions wrote
	// train_start_seconds and validation_seconds, results too.
	if (json.contains("data"))
	{
		const nlohmann::json& data = Object(json.at("data"), "data");

		CheckKeys(data, "data.", { "train", "validation", "delay", "train_start_seconds", "validation_seconds" });

		for (const auto& [key, setting] : { std::pair { "train", &config.TrainSection }, std::pair { "validation", &config.ValidationSection } })
		{
			if (!data.contains(key))
				continue;

			const std::string prefix = std::string("data.") + key;

			const nlohmann::json& section = Object(data.at(key), prefix);

			CheckKeys(section, prefix + ".", { "section", "start_seconds", "end_seconds" });

			if (section.contains("section"))
				*setting = String(section.at("section"), prefix + ".section");
		}

		if (data.contains("delay"))
		{
			const nlohmann::json& delay = Object(data.at("delay"), "data.delay");

			CheckKeys(delay, "data.delay.", { "setting", "samples", "measured" });

			if (delay.contains("setting"))
			{
				const nlohmann::json& setting = delay.at("setting");

				config.Delay = setting.is_number() ? std::to_string(Int(setting, "data.delay.setting")) : String(setting, "data.delay.setting");
			}
		}
	}

	return config;
}
