// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once
#include <string_view>

// The metadata of a model that was trained as a whole. An A2 model that is part of a sequential model has none.
constexpr std::string_view MetadataJsonData = R"(
  "metadata": {
    "date": {{DATE}},
    "loudness": {{LOUDNESS}},
    "gain": {{GAIN}},{{USER_METADATA}}
    "{{TRAINER_KEY}}": {{TRAINER_INFO}}
  },)";

// NAM A2 json template. The files start with the "{", as the official trainer's do.
constexpr std::string_view A2JsonData = R"({
  "version": "0.7.0",{{METADATA}}
  "sample_rate": {{SAMPLE_RATE}},
  "architecture": "WaveNet",
  "config": {
    "layers": [
      {
        "input_size": 1,
        "condition_size": 1,
        "head": {
          "out_channels": 1,
          "kernel_size": {{HEAD_KERNEL_SIZE}},
          "bias": true
        },
        "channels": {{CHANNELS}},
        "kernel_sizes": [ 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 15, 15, 6, 6, 6, 6, 6, 6, 6 ],
        "dilations": [ 1, 3, 7, 17, 41, 101, 239, 1, 3, 7, 17, 41, 101, 239, 1, 13, 1, 3, 7, 17, 41, 101, 239 ],
        "activation": [
          {{ACTIVATIONS}}
        ],
        "bottleneck": {{CHANNELS}},
        "head1x1": {
          "active": false,
          "out_channels": 1,
          "groups": 1
        },
        "layer1x1": {
          "active": true,
          "groups": 1
        },
        "groups_input": 1,
        "groups_input_mixin": 1,
        "conv_pre_film": {
          "active": false,
          "shift": true,
          "groups": 1
        },
        "conv_post_film": {
          "active": false,
          "shift": true,
          "groups": 1
        },
        "input_mixin_pre_film": {
          "active": false,
          "shift": true,
          "groups": 1
        },
        "input_mixin_post_film": {
          "active": false,
          "shift": true,
          "groups": 1
        },
        "activation_pre_film": {
          "active": false,
          "shift": true,
          "groups": 1
        },
        "activation_post_film": {
          "active": false,
          "shift": true,
          "groups": 1
        },
        "layer1x1_post_film": {
          "active": false,
          "shift": true,
          "groups": 1
        },
        "head1x1_post_film": {
          "active": false,
          "shift": true,
          "groups": 1
        },
        "gating_mode": [ "none", "none", "none", "none", "none", "none", "none", "none", "none", "none", "none", "none", "none", "none", "none", "none", "none", "none", "none", "none", "none", "none", "none" ],
        "secondary_activation": [ null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null, null ],
        "slimmable": null
      }
    ],
    "head": null,
    "head_scale": {{HEADSCALE}}
  },
  "weights": [ {{WEIGHTS}} ]
}
)";

// A2 model followed by an impulse response ("Sequential") template. The impulse response is a "Linear" model, with the tap
// for the current sample first. The sequential model has no weights of its own.
constexpr std::string_view A2IRJsonData = R"({
  "version": "0.7.0",{{METADATA}}
  "sample_rate": {{SAMPLE_RATE}},
  "architecture": "Sequential",
  "config": {
    "models": [
      {{A2_MODEL}},
      {
        "version": "0.7.0",
        "sample_rate": {{SAMPLE_RATE}},
        "architecture": "Linear",
        "config": {
          "receptive_field": {{IR_TAPS}},
          "bias": false,
          "in_channels": 1,
          "out_channels": 1
        },
        "weights": [ {{IR_WEIGHTS}} ]
      }
    ]
  },
  "weights": []
}
)";

// Packed ("SlimmableContainer") template: several complete models (smallest first), each with a max_value threshold.
// A player picks the first model whose max_value is above its size setting (0 to 1). The container has no weights of
// its own.
constexpr std::string_view PackedJsonData = R"({
  "version": "0.7.0",
  "metadata": {
    "date": {{DATE}},
    "loudness": {{LOUDNESS}},
    "gain": {{GAIN}},{{USER_METADATA}}
    "{{TRAINER_KEY}}": {{TRAINER_INFO}}
  },
  "sample_rate": {{SAMPLE_RATE}},
  "architecture": "SlimmableContainer",
  "config": {
    "submodels": [
{{SUBMODELS}}
    ]
  },
  "weights": []
}
)";
      