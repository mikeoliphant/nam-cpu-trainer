// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

// Measures "zippering": a texture that piecewise linear models (LeakyReLU) can add to a slowly fading note, as its level moves
// through the kinks in their gain curve. It is easy to hear, but too small to show up in the ESR.
//
// The test plays slowly fading notes through the model. Each harmonic's level should change smoothly, so whatever is left after
// removing the slow trend is counted as zippering. The real gear can have some of its own, so the best result is to match a
// reference, not to be as low as possible. There isn't usually one, as it has to play the test's notes.

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <vector>

#include "NeuralModel.h"
#include "Capture.h"

namespace nameval
{
	class FadeTest
	{
	public:
		static constexpr std::array<double, 3> NoteFrequencies = { 110, 220, 440 };

		struct Result
		{
			std::array<double, NoteFrequencies.size()> NoteDb;	// for each note, in dB relative to the note's level at the time
			double MeanDb;
		};

		// The test for models at a sample rate
		explicit FadeTest(uint32_t sampleRate) :
			SampleRate(sampleRate)
		{
		}

		// The model should be newly loaded. It is left at the end of the test signal.
		Result Run(NeuralAudio::NeuralModel& model) const
		{
			const std::vector<float> input = MakeInput();
			std::vector<float> output(input.size());

			model.Process(input.data(), output.data(), input.size());

			Result result = {};

			for (size_t note = 0; note < NoteFrequencies.size(); note++)
			{
				result.NoteDb[note] = MeasureNote(output.data() + GetNoteStart(note), NoteFrequencies[note]);
				result.MeanDb += result.NoteDb[note] / (double)NoteFrequencies.size();
			}

			return result;
		}

	private:
		const size_t SampleRate;
		const size_t LeadInFrames = SampleRate;
		const size_t NoteFrames = 10 * SampleRate;
		const size_t GapFrames = SampleRate / 2;

		// The peak level at the start of each note, and how far it fades
		static constexpr double StartDb = -12;
		static constexpr double FadeDb = 70;

		// The start and end of each note aren't measured
		const size_t SkipFrames = SampleRate / 2;

		const size_t HopFrames = SampleRate / 200;
		static constexpr size_t MaxHarmonics = 40;
		static constexpr double MaxFrequency = 15000;

		// The trend is a moving cubic fit (Savitzky-Golay) over this many hops on either side, 0.5 s in all
		static constexpr int TrendHops = 50;

		static constexpr double MinDb = -180;

		size_t GetNoteStart(size_t note) const
		{
			return LeadInFrames + (note * (NoteFrames + GapFrames));
		}

		// Notes with a few harmonics, the higher ones fading faster, like a plucked string
		std::vector<float> MakeInput() const
		{
			constexpr int numHarmonics = 8;

			std::vector<float> input(GetNoteStart(NoteFrequencies.size()), 0.0f);
			std::vector<double> note(NoteFrames);

			for (size_t n = 0; n < NoteFrequencies.size(); n++)
			{
				double peak = 0;

				for (size_t i = 0; i < NoteFrames; i++)
				{
					const double time = (double)i / SampleRate;

					note[i] = 0;

					for (int k = 1; k <= numHarmonics; k++)
						note[i] += std::sin(2 * std::numbers::pi * NoteFrequencies[n] * k * time) * std::pow(k, -1.5) * std::exp(-0.3 * (k - 1) * time);

					peak = std::max(peak, std::abs(note[i]));
				}

				for (size_t i = 0; i < NoteFrames; i++)
				{
					const double gainDb = StartDb - (FadeDb * (double)i / NoteFrames);
					const double attack = std::min(1.0, (double)i / (0.005 * SampleRate));

					input[GetNoteStart(n) + i] = (float)(note[i] / peak * std::pow(10.0, gainDb / 20) * attack);
				}
			}

			return input;
		}

		double MeasureNote(const float* samples, double frequency) const
		{
			// Each hop's harmonics are measured over 8 periods
			const size_t windowFrames = (size_t)std::lround(8 * SampleRate / frequency);
			const size_t numHops = ((NoteFrames - (2 * SkipFrames) - windowFrames) / HopFrames) + 1;
			const size_t numHarmonics = std::min(MaxHarmonics, (size_t)(std::min(MaxFrequency, 0.45 * SampleRate) / frequency));

			// The harmonics' complex amplitudes, by harmonic and then hop. They are relative to a sine that runs through the whole
			// note, so they change slowly, and smoothly even where a harmonic's level passes through zero.
			std::vector<std::vector<double>> real(numHarmonics, std::vector<double>(numHops));
			std::vector<std::vector<double>> imag(numHarmonics, std::vector<double>(numHops));

			std::vector<float> windowedCos(windowFrames);
			std::vector<float> windowedSin(windowFrames);

			for (size_t k = 0; k < numHarmonics; k++)
			{
				const double radiansPerSample = 2 * std::numbers::pi * frequency * (double)(k + 1) / SampleRate;

				for (size_t i = 0; i < windowFrames; i++)
				{
					const double window = 0.5 - (0.5 * std::cos(2 * std::numbers::pi * (double)i / (double)(windowFrames - 1)));

					windowedCos[i] = (float)(window * std::cos(radiansPerSample * (double)i));
					windowedSin[i] = (float)(window * std::sin(radiansPerSample * (double)i));
				}

				for (size_t hop = 0; hop < numHops; hop++)
				{
					const float* hopSamples = samples + SkipFrames + (hop * HopFrames);

					double sumCos = 0;
					double sumSin = 0;

					for (size_t i = 0; i < windowFrames; i++)
					{
						sumCos += (double)(hopSamples[i] * windowedCos[i]);
						sumSin += (double)(hopSamples[i] * windowedSin[i]);
					}

					const double startPhase = radiansPerSample * (double)(hop * HopFrames);

					real[k][hop] = (sumCos * std::cos(startPhase)) - (sumSin * std::sin(startPhase));
					imag[k][hop] = -(sumCos * std::sin(startPhase)) - (sumSin * std::cos(startPhase));
				}
			}

			std::array<double, (2 * TrendHops) + 1> trendWeights;

			for (int i = -TrendHops; i <= TrendHops; i++)
			{
				constexpr double m = TrendHops;

				trendWeights[i + TrendHops] = ((3 * ((3 * m * m) + (3 * m) - 1)) - (15.0 * i * i)) / (((2 * m) - 1) * ((2 * m) + 1) * ((2 * m) + 3));
			}

			auto getTrend = [&](const std::vector<double>& values, size_t hop)
			{
				double trend = 0;

				for (size_t i = 0; i < trendWeights.size(); i++)
					trend += trendWeights[i] * values[hop - TrendHops + i];

				return trend;
			};

			double sumRatios = 0;
			size_t numRatios = 0;

			for (size_t hop = TrendHops; hop < (numHops - TrendHops); hop++)
			{
				double trendPower = 0;
				double residualPower = 0;

				for (size_t k = 0; k < numHarmonics; k++)
				{
					const double trendReal = getTrend(real[k], hop);
					const double trendImag = getTrend(imag[k], hop);

					const double residualReal = real[k][hop] - trendReal;
					const double residualImag = imag[k][hop] - trendImag;

					trendPower += (trendReal * trendReal) + (trendImag * trendImag);
					residualPower += (residualReal * residualReal) + (residualImag * residualImag);
				}

				// A gated or silent output has nothing to measure
				if (trendPower > 0)
				{
					sumRatios += residualPower / trendPower;
					numRatios++;
				}
			}

			if ((numRatios == 0) || !(sumRatios > 0))
				return MinDb;

			return std::max(MinDb, 10 * std::log10(sumRatios / (double)numRatios));
		}
	};
}
