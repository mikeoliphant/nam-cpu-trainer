// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "ModelTrainer.h"
#include "GraphCpu.h"
#include "GraphModel.h"
#include "ImpulseResponse.h"

#include <functional>
#include <optional>
#include <string_view>
#include <tuple>

using namespace cpugrad;

// .nam config "activation" entry for each supported activation
inline std::string_view NamActivationJson(ActivationType activationType)
{
	switch (activationType)
	{
		case ActivationType::FastTanh:
			return R"({ "type": "Fasttanh" })";
		case ActivationType::LeakyReLU:
			break;
	}

	return R"({ "type": "LeakyReLU", "negative_slope": 0.01 })";
}

// Backend is the modules it's built from: cpugrad's (CpuBackendT), or the GPU's (gpugrad's GpuBackend)
template <typename T, int ConditionSize, int Channels, int KernelSize, int Dilation, typename Backend>
struct WaveNetLayerT
{
	explicit WaveNetLayerT(ActivationType activationType) :
		activation(activationType)
	{
	}

	// The conv (with bias), the condition mix-in and the 1x1 (with bias)
	static constexpr size_t NumWeights = ((size_t)Channels * Channels * KernelSize + Channels) + ((size_t)ConditionSize * Channels) + ((size_t)Channels * Channels + Channels);

	GraphModuleT<typename Backend::template Conv1D<Channels, Channels, KernelSize, true, Dilation>> conv;
	GraphModuleT<typename Backend::template Dense<ConditionSize, Channels, false>> conditionMixIn;
	GraphModuleT<typename Backend::template Activation<Channels>> activation;
	GraphModuleT<typename Backend::template Dense<Channels, Channels, true>> oneByOne;
};

template <typename T, int InOutChannels, int Channels, typename KernelSizeSequence, typename DilationsSequence, typename Backend = CpuBackendT<T>>
class A2BackpropT;

// The model is its forward pass, Build(). cpugrad works out the backward pass from it (see GraphModel.h).
template <typename T, int InOutChannels, int Channels, int... KernelSizes, int... Dilations, typename Backend>
class A2BackpropT<T, InOutChannels, Channels, std::integer_sequence<int, KernelSizes...>, std::integer_sequence<int, Dilations...>, Backend> :
	public GraphModelT<Backend, InOutChannels, InOutChannels>
{
	using Layers = std::tuple<WaveNetLayerT<T, InOutChannels, Channels, KernelSizes, Dilations, Backend>...>;

public:
	static constexpr size_t NumLayers = sizeof...(KernelSizes);

	static constexpr int HeadKernelSize = 16;

	// The head's weights and biases, the last ones in GetWeights() order. The head is linear, so scaling them scales
	// the model's output.
	static constexpr size_t NumHeadWeights = (InOutChannels * Channels * HeadKernelSize) + InOutChannels;

	// GetNumWeights(), known at compile time (for code that sizes things by the model, such as a layer that generates
	// its weights): the layers, the head and the input rechannel
	static constexpr size_t NumWeights = (WaveNetLayerT<T, InOutChannels, Channels, KernelSizes, Dilations, Backend>::NumWeights + ...) + NumHeadWeights +
		((size_t)InOutChannels * Channels);

	// The activation is the same for every layer. LeakyReLU is the standard A2's. FastTanh is smooth, so it avoids zippering.
	explicit A2BackpropT(ActivationType activationType = ActivationType::LeakyReLU) :
		activationType(activationType),
		layers(((void)KernelSizes, activationType)...)
	{
		// In the order of a .nam file's weights
		this->AddModules(rechannel);

		ForEachLayer([&](auto& layer) { this->AddModules(layer.conv, layer.conditionMixIn, layer.oneByOne); });

		this->AddModules(headConv);
	}

	ActivationType GetActivationType() const
	{
		return activationType;
	}

	// Can change at any time
	void SetHeadScale(T scale)
	{
		headScale = scale;
	}

	T GetHeadScale() const
	{
		return headScale;
	}

	// Not in the order of the weights, so that a random seed gives the same model as in earlier versions
	void RandomizeWeights(std::mt19937& rand) override
	{
		rechannel.RandomizeWeights(rand);

		ForEachLayer([&](auto& layer)
			{
				layer.conv.RandomizeWeights(rand);
				layer.oneByOne.RandomizeWeights(rand);
				layer.conditionMixIn.RandomizeWeights(rand);
			});

		headConv.RandomizeWeights(rand);
	}

protected:
	ValueT<Backend, InOutChannels> Build(const ValueT<Backend, InOutChannels>& input) override
	{
		ValueT<Backend, Channels> x = rechannel(input);
		SumT<Backend, Channels> head;

		ForEachLayer([&](auto& layer)
			{
				auto activationOut = layer.activation(layer.conv(x) + layer.conditionMixIn(input));

				head += activationOut;
				x = x + layer.oneByOne(activationOut);	// nothing uses the last layer's, so it isn't calculated
			});

		return headConv(head) * std::cref(headScale);
	}

private:
	template <typename F>
	void ForEachLayer(F&& f)
	{
		std::apply([&](auto&... layer) { (f(layer), ...); }, layers);
	}

	ActivationType activationType;

	GraphModuleT<typename Backend::template Dense<InOutChannels, Channels, false>> rechannel;
	Layers layers;
	GraphModuleT<typename Backend::template AutoConv1D<Channels, InOutChannels, HeadKernelSize, true>> headConv;	// uses FFTs if HeadKernelSize is long
	T headScale = 0.01f;	// matches NAM's head_scale
};

using A2KernelSizes = std::integer_sequence<int, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 15, 15, 6, 6, 6, 6, 6, 6, 6>;
using A2Dilations = std::integer_sequence<int, 1, 3, 7, 17, 41, 101, 239, 1, 3, 7, 17, 41, 101, 239, 1, 13, 1, 3, 7, 17, 41, 101, 239>;

// The A2 model as trained, by channel count
template <int Channels>
using A2Model = A2BackpropT<float, 1, Channels, A2KernelSizes, A2Dilations>;

template <int Channels>
using A2Trainer = ModelTrainerT<float, A2Model<Channels>>;

// An A2 model, optionally followed by an impulse response that is trained along with it. Without one, it is the same as the
// A2 model by itself. The weights are the A2 model's, then the impulse response's.
template <typename A2Type>
class A2IRBackpropT : public BackpropModelT<float, 1, 1>
{
public:
	using A2 = A2Type;

	// irTaps is the length of the impulse response, or 0 for none. The learning rate is multiplied by irLearningRateScale for
	// its weights.
	explicit A2IRBackpropT(ActivationType activationType = ActivationType::LeakyReLU, size_t irTaps = 0, float irLearningRateScale = 1.0f) :
		a2(activationType)
	{
		if (irTaps > 0)
			impulseResponse.emplace(irTaps, irLearningRateScale);
	}

	A2& GetA2()
	{
		return a2;
	}

	// The length of the impulse response, or 0 if there isn't one
	size_t GetNumIRTaps() const
	{
		return impulseResponse ? impulseResponse->GetNumTaps() : 0;
	}

	void Forward(const ChannelRowSpan<float, 1>& input, const ChannelRowSpan<float, 1>& output) override
	{
		if (!impulseResponse)
		{
			a2.Forward(input, output);

			return;
		}

		trainingContext->GetBufferArena().GetBuffer(a2Output, input.GetNumCols() - a2.GetReceptiveField());

		a2Output.SetZero();
		a2.Forward(input, a2Output);

		impulseResponse->Forward(a2Output, output);
	}

	void Backward(const ChannelRowSpan<float, 1>& input, const ChannelRowSpan<float, 1>& dOutput, const ChannelRowSpan<float, 1>& dInput) override
	{
		if (!impulseResponse)
		{
			a2.Backward(input, dOutput, dInput);

			return;
		}

		auto dA2Output = trainingContext->GetBufferArena().GetScratchBuffer<1>(a2Output.GetNumCols());

		dA2Output.SetZero();
		impulseResponse->Backward(a2Output, dOutput, dA2Output);

		a2.Backward(input, dA2Output, dInput);

		trainingContext->GetBufferArena().FreeScratchBuffer(dA2Output);
	}

	size_t GetReceptiveField() override
	{
		return a2.GetReceptiveField() + (impulseResponse ? impulseResponse->GetReceptiveField() : 0);
	}

	size_t GetNumWeights() override
	{
		return a2.GetNumWeights() + (impulseResponse ? impulseResponse->GetNumWeights() : 0);
	}

	void RandomizeWeights(std::mt19937& rand) override
	{
		a2.RandomizeWeights(rand);

		if (impulseResponse)
			impulseResponse->RandomizeWeights(rand);
	}

	void SetWeights(std::vector<float>::iterator& inWeights) override
	{
		a2.SetWeights(inWeights);

		if (impulseResponse)
			impulseResponse->SetWeights(inWeights);
	}

	void GetWeights(std::vector<float>::iterator& outWeights) override
	{
		a2.GetWeights(outWeights);

		if (impulseResponse)
			impulseResponse->GetWeights(outWeights);
	}

	void SetTrainingContext(TrainingContextT<float>* context) override
	{
		BackpropModelT<float, 1, 1>::SetTrainingContext(context);

		a2.SetTrainingContext(context);

		if (impulseResponse)
			impulseResponse->SetTrainingContext(context);
	}

private:
	A2 a2;
	std::optional<ImpulseResponseBackpropT<float>> impulseResponse;
	ChannelBufferDynamic<float, 1> a2Output;
};

template <int Channels>
using A2IRTrainer = ModelTrainerT<float, A2IRBackpropT<A2Model<Channels>>>;

