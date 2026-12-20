// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

// Command-line help for argparse, wrapped to the terminal's width, and arguments it can't take as they are

#include <algorithm>
#include <cstdlib>
#include <format>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

#if !defined(_WIN32)
#include <sys/ioctl.h>
#include <unistd.h>
#endif

#include "Platform.h"	// cpugrad's: windows.h, for the console width
#include "LossSpec.h"

namespace namtrain
{
	// Width to lay out --help for: the terminal's width, clamped to 80-120 columns (narrower is unreadable anyway, and
	// much wider lines are hard to scan). When stdout isn't a terminal, the COLUMNS environment variable is used if set,
	// otherwise 80.
	inline size_t TerminalWidth()
	{
		size_t width = 0;

#if defined(_WIN32)
		CONSOLE_SCREEN_BUFFER_INFO info;

		if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &info))
			width = (size_t)(info.srWindow.Right - info.srWindow.Left + 1);
#else
		struct winsize size;

		if (isatty(STDOUT_FILENO) && (ioctl(STDOUT_FILENO, TIOCGWINSZ, &size) == 0))
			width = size.ws_col;
#endif

		if (width == 0)
		{
			if (const char* columns = std::getenv("COLUMNS"))
				width = (size_t)std::strtoul(columns, nullptr, 10);
		}

		if (width == 0)
			width = 80;

		return std::clamp(width, (size_t)80, (size_t)120);
	}

	// argparse starts the help text 2 columns after the longest option, at column 36. That's --validation-section
	// <start:end> in both nam-cpu-trainer and nam-eval: a longer option in either needs this changed. Keep 2 columns spare
	// at the right edge.
	constexpr size_t HelpColumn = 36;
	inline const size_t HelpWidth = TerminalWidth() - HelpColumn - 2;

	// Word-wraps an argument's help text for --help. argparse lines up each line of the help under the help column, so
	// lines are kept to HelpWidth characters to fit the terminal. Explicit newlines are kept, and a wrapped line keeps its
	// leading indentation, plus two spaces. "annotation" is the note argparse appends to the last line
	// ("[default: ...]", "[required]", "[may be repeated]"), so room is left for it there.
	inline std::string WrapHelp(std::string_view text, std::string_view annotation = "")
	{
		// A placeholder word as long as the annotation (plus its space) is wrapped along with the text, then removed
		constexpr char placeholderChar = '\x1f';
		const std::string placeholder = annotation.empty() ? "" : std::string(annotation.size(), placeholderChar);

		std::string wrapped;
		size_t start = 0;

		while (start <= text.size())
		{
			size_t end = text.find('\n', start);

			if (end == std::string_view::npos)
				end = text.size();

			std::string_view paragraph = text.substr(start, end - start);
			const bool lastParagraph = (end == text.size());

			const size_t indentSize = paragraph.find_first_not_of(' ') == std::string_view::npos ? 0 : paragraph.find_first_not_of(' ');
			const std::string indent(indentSize, ' ');
			const std::string continuationIndent = indent + (indentSize > 0 ? "  " : "");

			std::vector<std::string> words;
			size_t pos = indentSize;

			while (pos < paragraph.size())
			{
				size_t wordEnd = paragraph.find(' ', pos);

				if (wordEnd == std::string_view::npos)
					wordEnd = paragraph.size();

				if (wordEnd > pos)
					words.emplace_back(paragraph.substr(pos, wordEnd - pos));

				pos = wordEnd + 1;
			}

			if (lastParagraph && !placeholder.empty())
				words.push_back(placeholder);

			std::string line = indent;
			bool lineHasWords = false;

			for (const std::string& word : words)
			{
				if (lineHasWords && (line.size() + 1 + word.size() > HelpWidth))
				{
					wrapped += line + "\n";
					line = continuationIndent;
					lineHasWords = false;
				}

				line += (lineHasWords ? " " : "") + word;
				lineHasWords = true;
			}

			wrapped += line;

			if (!lastParagraph)
				wrapped += "\n";

			start = end + 1;
		}

		if (!placeholder.empty())
		{
			const size_t placeholderPos = wrapped.find(placeholderChar);
			const size_t lineStart = (wrapped.rfind('\n', placeholderPos) == std::string::npos) ? 0 : (wrapped.rfind('\n', placeholderPos) + 1);

			if ((lineStart > 0) && (wrapped.find_first_not_of(' ', lineStart) == placeholderPos))
			{
				// The annotation didn't fit, so it gets its own line, at the help column whatever the indentation above it.
				// (argparse only lines up a final line that isn't empty, so it holds a single space.)
				wrapped.erase(lineStart);
				wrapped += ' ';
			}
			else
			{
				// Remove the placeholder and the space before it: argparse adds its own space before the annotation
				size_t removeFrom = placeholderPos;

				if ((removeFrom > 0) && (wrapped[removeFrom - 1] == ' '))
					removeFrom--;

				wrapped.erase(removeFrom);
			}
		}

		return wrapped;
	}

	// Help for a --loss option: the loss spec syntax, and each loss with its parameters' defaults
	inline std::string LossHelp()
	{
		std::string help = "Training loss, as comma-separated name[:weight][:key=value...] terms. Losses:";

		for (auto& type : cpugrad::GetLossTypes())
		{
			help += "\n    " + type.Name + " - " + type.Description;

			if (!type.Params.empty())
			{
				help += "\n      defaults:";

				for (auto& [name, value] : type.Params)
					help += std::format(" {}={}", name, value);
			}
		}

		return help;
	}

	// The command line, with a space put before the value of any of these options that starts with "-" (like a
	// --validation-section of "-9:"). argparse would take it for an option otherwise (it only allows a "-" value that is
	// a plain number), so the options' values must be read with the spaces around them ignored. --option=value is split
	// here, as argparse would split it.
	inline std::vector<std::string> ArgumentsWithDashValues(int argc, char* argv[], std::initializer_list<std::string_view> options)
	{
		std::vector<std::string> arguments(argv, argv + argc);

		for (size_t i = 1; i < arguments.size(); i++)
		{
			for (std::string_view option : options)
			{
				const std::string assigned = std::string(option) + "=";

				if (arguments[i].starts_with(assigned))
				{
					std::string value = arguments[i].substr(assigned.size());

					arguments[i] = option;
					arguments.insert(arguments.begin() + i + 1, value);
				}

				if ((arguments[i] == option) && ((i + 1) < arguments.size()) && arguments[i + 1].starts_with('-'))
					arguments[i + 1] = " " + arguments[i + 1];
			}
		}

		return arguments;
	}
}
