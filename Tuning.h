// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

// --tune's results: which is faster at each model size, the CPU or the GPU, and with which GPU settings. Kept as
// tuning.json in the settings folder, or in a --tuning-file, for later runs in auto mode. They only apply to the system they were measured on.

#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <string>

#include "json.hpp"

#include "SystemInfo.h"

// What the results depend on
struct TuningSystem
{
	std::string Version;	// nam-cpu-trainer's
	std::string Build;
	std::string Cpu;
	size_t Threads = 0;
	std::string Gpu;
	std::string GpuDriver;

	bool operator==(const TuningSystem&) const = default;
};

struct TunedSize
{
	bool UseGpu = false;
	bool UniformWeights = false;	// on the GPU: see GpuTrainingContext::SetUniformWeights()

	uint32_t WeightGradMaxSums = 0;	// on the GPU: see GpuTrainingContext::SetWeightGradMaxSums()
};

struct Tuning
{
	TuningSystem System;
	std::map<size_t, TunedSize> Sizes;	// by channel count
};

inline std::filesystem::path TuningPath()
{
	const std::filesystem::path folder = SettingsFolder();

	return folder.empty() ? folder : (folder / "tuning.json");
}

// Where the results are kept
struct TuningFile
{
	std::filesystem::path Path = TuningPath();
	bool Given = false;	// with --tuning-file
};

// Nothing if there's no file, or it can't be read
inline std::optional<Tuning> LoadTuning(const std::filesystem::path& path)
{
	try
	{
		std::ifstream stream(path, std::ifstream::binary);

		if (!stream)
			return std::nullopt;

		const nlohmann::json file = nlohmann::json::parse(stream);

		Tuning tuning;

		tuning.System.Version = file.at("version");
		tuning.System.Build = file.at("build");
		tuning.System.Cpu = file.at("cpu");
		tuning.System.Threads = file.at("threads");
		tuning.System.Gpu = file.at("gpu");
		tuning.System.GpuDriver = file.at("gpu_driver");

		for (const nlohmann::json& size : file.at("sizes"))
			tuning.Sizes[size.at("channels")] = { size.at("use_gpu"), size.at("uniform_weights"), size.value("weight_grad_max_sums", 0u) };

		return tuning;
	}
	catch (const std::exception&)
	{
		return std::nullopt;
	}
}

// Returns whether it was written
inline bool SaveTuning(const Tuning& tuning, const std::filesystem::path& path)
{
	if (path.empty())
		return false;

	nlohmann::ordered_json file;

	file["version"] = tuning.System.Version;
	file["build"] = tuning.System.Build;
	file["cpu"] = tuning.System.Cpu;
	file["threads"] = tuning.System.Threads;
	file["gpu"] = tuning.System.Gpu;
	file["gpu_driver"] = tuning.System.GpuDriver;
	file["sizes"] = nlohmann::ordered_json::array();

	for (const auto& [channels, size] : tuning.Sizes)
		file["sizes"].push_back({ { "channels", channels }, { "use_gpu", size.UseGpu }, { "uniform_weights", size.UniformWeights }, { "weight_grad_max_sums", size.WeightGradMaxSums } });

	std::error_code error;

	std::filesystem::create_directories(path.parent_path(), error);

	std::ofstream stream(path);

	stream << file.dump(4) << std::endl;

	return stream.good();
}
