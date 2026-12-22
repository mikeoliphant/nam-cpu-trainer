// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

// The A2 model on the GPU: NAM.h's model code, on gpugrad's backend. Needs cpugrad built with CPUGRAD_GPU (link the
// gpugrad target).

#include "NAM.h"
#include "GpuGraph.h"
#include "GpuMiniBatchTrainer.h"

template <int Channels>
using A2GpuModel = A2BackpropT<float, 1, Channels, A2KernelSizes, A2Dilations, gpugrad::GpuBackend>;

template <int Channels>
using A2GpuTrainer = gpugrad::GpuMiniBatchTrainerT<A2GpuModel<Channels>>;

// Trains a trainer's mini-batches on the GPU, for a trainer whose model is the same A2 model (with no impulse
// response). discreteOrAppleOnly: use only a discrete GPU or an Apple GPU. Throws std::runtime_error if there's no usable GPU.
template <int Channels, typename ModelTrainer>
std::unique_ptr<A2GpuTrainer<Channels>> MakeA2GpuTrainer(ModelTrainer& trainer, ActivationType activationType, bool discreteOrAppleOnly)
{
	using Model = A2GpuModel<Channels>;

	auto model = std::make_unique<Model>(activationType);

	const size_t windowSamples = trainer.GetTrainingSize() + trainer.GetReceptiveField();

	// Device memory, in buffers the size of a window: the rechannel output, the layer outputs, each layer's activation
	// (and pre-activation, for activations that need it), the head and the few buffers the backward pass shares, with
	// room to spare
	const size_t floatsPerWindow = ((3 * Model::NumLayers) + 8) * Channels * (windowSamples + 16);

	return std::make_unique<A2GpuTrainer<Channels>>(std::move(model), trainer.GetMiniBatchSize(), windowSamples, floatsPerWindow, discreteOrAppleOnly);
}
