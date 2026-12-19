// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

// Stopping training early, after the current epoch and keeping the best epoch so far: on ctrl-c, or when a stop file
// appears (for runs with no console to press ctrl-c in). Call StartStopHandling() before training, and pass
// StopEpochCallback to the trainer's SetEpochCallback().

#include <csignal>
#include <filesystem>
#include <iostream>
#include <string>
#include <system_error>

namespace namtrain
{
	inline volatile sig_atomic_t keepRunning = 1;

	// What stopping does, for the messages: "Stopping after the current epoch (<detail>)."
	inline std::string stopDetail = "keeping the best epoch so far";

	// When this file appears, training stops after the current epoch
	inline std::filesystem::path stopFile;

	inline bool StopRequested()
	{
		return (keepRunning == 0);
	}

	inline void StopSignalHandler(int sigNum)
	{
		if (sigNum == SIGINT)
		{
			std::signal(sigNum, SIG_DFL);

			std::cout << std::endl << "Stopping after the current epoch (" << stopDetail << ")." << std::endl;
			std::cout << "Press ctrl-c again to abort immediately (no model will be saved)." << std::endl;

			keepRunning = 0; // Set flag to break the loop
		}
	}

	// Ctrl-C stops training after the current epoch, a second one aborts
	inline void StartStopHandling()
	{
		std::signal(SIGINT, StopSignalHandler);
	}

	inline bool StopEpochCallback(size_t epoch, double loss)
	{
		(void)epoch;
		(void)loss;

		if (!stopFile.empty() && (keepRunning == 1))
		{
			std::error_code error;

			if (std::filesystem::exists(stopFile, error))
			{
				std::cout << std::endl << "Found the stop file: stopping (" << stopDetail << ")." << std::endl;

				// Removed so it doesn't stop the next run
				std::filesystem::remove(stopFile, error);

				keepRunning = 0;
			}
		}

		return (keepRunning == 1);
	}
}
