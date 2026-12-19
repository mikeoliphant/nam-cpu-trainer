// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

// Small helpers: text, paths and levels

#include <cmath>
#include <filesystem>
#include <format>
#include <string>

#include "Platform.h"	// cpugrad's: windows.h, for the code page conversion

namespace namtrain
{
	// Replaces every occurrence of from with to
	inline void ReplaceVariable(std::string& str, const std::string& from, const std::string& to)
	{
		if (from.empty()) return;

		size_t start_pos = 0;

		while ((start_pos = str.find(from, start_pos)) != std::string::npos)
		{
			str.replace(start_pos, from.length(), to);
			start_pos += to.length();
		}
	}

	inline double LinearToDbAmplitude(double linear)
	{
		if (linear <= 0.0)
		{
			return -INFINITY;
		}

		return 20.0 * std::log10(linear);
	}

	// The RMS level of the samples, in dB
	inline double GetRMSLevel(const float* data, size_t numSamples)
	{
		double sumOfSquares = 0.0;

		for (size_t i = 0; i < numSamples; ++i)
		{
			sumOfSquares += static_cast<double>(data[i] * data[i]);
		}

		double meanSquare = sumOfSquares / static_cast<double>(numSamples);

		return LinearToDbAmplitude(std::sqrt(meanSquare));
	}

	// A float as the double it reads as (so 0.004f is written as 0.004, not 0.004000000189989805)
	inline double FloatForJson(float value)
	{
		return std::stod(std::format("{}", value));
	}

	// A path as UTF-8 (path::string() is in the system code page on Windows)
	inline std::string PathToUtf8(const std::filesystem::path& path)
	{
		std::u8string utf8 = path.u8string();

		return std::string(utf8.begin(), utf8.end());
	}

	// Command-line text as UTF-8. On Windows, arguments arrive in the system code page rather than UTF-8.
	inline std::string CommandLineToUtf8(const std::string& text)
	{
#if defined(_WIN32)
		if (text.empty())
			return text;

		int wideLength = MultiByteToWideChar(CP_ACP, 0, text.data(), (int)text.size(), nullptr, 0);
		std::wstring wide(wideLength, L'\0');
		MultiByteToWideChar(CP_ACP, 0, text.data(), (int)text.size(), wide.data(), wideLength);

		int utf8Length = WideCharToMultiByte(CP_UTF8, 0, wide.data(), wideLength, nullptr, 0, nullptr, nullptr);
		std::string utf8(utf8Length, '\0');
		WideCharToMultiByte(CP_UTF8, 0, wide.data(), wideLength, utf8.data(), utf8Length, nullptr, nullptr);

		return utf8;
#else
		return text;
#endif
	}
}
