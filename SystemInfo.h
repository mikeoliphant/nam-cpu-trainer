// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

// What this program was built with and runs on, for reports, and where its settings are kept

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <string>

#if defined(__x86_64__) || defined(_M_X64)
#define NCT_X64
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif

// The compiler and its version, the instruction set it built for, and whether it optimized
inline std::string BuildDescription()
{
	std::string text;

#if defined(__clang__)
	text = std::format("Clang {}.{}.{}", __clang_major__, __clang_minor__, __clang_patchlevel__);

#if defined(__apple_build_version__)
	text = "Apple " + text;
#elif defined(_MSC_VER)
	text += " (clang-cl)";
#endif

#elif defined(_MSC_VER)
	text = std::format("MSVC {}.{}.{}", _MSC_VER / 100, _MSC_VER % 100, _MSC_FULL_VER % 100000);
#elif defined(__GNUC__)
	text = std::format("GCC {}.{}.{}", __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__);
#else
	text = "unknown compiler";
#endif

#if defined(__AVX512F__)
	text += ", AVX-512";
#elif defined(__AVX2__)
	text += ", AVX2";
#elif defined(__AVX__)
	text += ", AVX";
#elif defined(__ARM_NEON)
	text += ", NEON";
#endif

#if !defined(NDEBUG)
	text += ", debug build";
#endif

	return text;
}

inline std::string SystemDescription()
{
#if defined(_WIN32)
	std::string text = "Windows";
#elif defined(__APPLE__)
	std::string text = "macOS";
#else
	std::string text = "Linux";
#endif

#if defined(NCT_X64)
	return text + " x64";
#elif defined(__aarch64__) || defined(_M_ARM64)
	return text + " arm64";
#else
	return text;
#endif
}

// The CPU's name, or "unknown CPU"
inline std::string CpuName()
{
	char name[256] = {};

#if defined(NCT_X64)
	unsigned int registers[4] = {};

	auto cpuid = [&](unsigned int leaf)
	{
#if defined(_MSC_VER)
		__cpuid(reinterpret_cast<int*>(registers), (int)leaf);
#else
		__cpuid(leaf, registers[0], registers[1], registers[2], registers[3]);
#endif
	};

	cpuid(0x80000000);

	if (registers[0] >= 0x80000004)
	{
		for (unsigned int part = 0; part < 3; part++)
		{
			cpuid(0x80000002 + part);

			std::memcpy(name + (part * sizeof(registers)), registers, sizeof(registers));
		}
	}
#elif defined(__APPLE__)
	size_t size = sizeof(name) - 1;

	sysctlbyname("machdep.cpu.brand_string", name, &size, nullptr, 0);
#endif

	std::string text = name;

	// Some are padded with spaces
	text.erase(0, text.find_first_not_of(' '));
	text.erase(text.find_last_not_of(' ') + 1);

	return text.empty() ? "unknown CPU" : text;
}

// Where the GUI keeps its settings too: %APPDATA% on Windows, otherwise $XDG_CONFIG_HOME or ~/.config. Empty if there's
// no such place.
inline std::filesystem::path SettingsFolder()
{
#if defined(_WIN32)
	const wchar_t* appData = _wgetenv(L"APPDATA");

	if (!appData || !*appData)
		return {};

	return std::filesystem::path(appData) / "nam-cpu-trainer";
#else
	const char* config = std::getenv("XDG_CONFIG_HOME");

	if (config && *config)
		return std::filesystem::path(config) / "nam-cpu-trainer";

	const char* home = std::getenv("HOME");

	if (!home || !*home)
		return {};

	return std::filesystem::path(home) / ".config" / "nam-cpu-trainer";
#endif
}
