nam-cpu-trainer
===============

A single-executable trainer for Neural Amp Modeler (NAM) A2 models. It trains on the CPU, and the GPU builds (Windows,
and the Linux "-gpu" download) also train on the GPU.

Source, documentation and releases: https://github.com/mikeoliphant/nam-cpu-trainer


Usage
-----

    nam-cpu-trainer --input <input.wav> --output <output.wav> [options]

--input is the training signal played through the device (such as NAM's standard input file), and --output is the
recording of the device. The trained model is written next to the output file, with the same name and a .nam
extension.

Some common options (run "nam-cpu-trainer --help" for all of them):

    -c, --channels <list>   Model size: "3,8" (the default) trains a 3 and an 8 channel model and packs them into one
                            .nam file, like NAM's standard A2. A single number writes a plain model.
    -e, --epochs <count>    Maximum number of epochs to train for (default 1000)
    -t, --threads <count>   Number of CPU threads (defaults to the number of physical cores)
    --gpu                   Train on the GPU (in GPU builds), or stop with an error if there's no usable one
    --cpu                   Train on the CPU, even in GPU builds


Evaluating a model
------------------

nam-eval scores a model against a capture, using the same input and output files:

    nam-eval --nam <model.nam> --input <input.wav> --output <output.wav>

It plays the input through the model and compares the result with the output over the validation section (by default
the last 9 seconds, as in training), printing the MSE, ESR and MR-STFT (lower is better). It also prints the model's
zippering: how unevenly slowly fading notes die away, in dB (lower is smoother). For example:

    Validation section: 181 s to 190 s (9 s)
    Packed model, quality setting: 1
    Delay samples: 1
    MSE: 0.00000309
    ESR: 0.00015633
    MR-STFT: 0.08203074
    Zippering: -69.1 dB (110 Hz: -66.3, 220 Hz: -69.1, 440 Hz: -72.1)

--render <file.wav> writes the model's output over the whole input, to listen to. If you trained with
--train-section or --validation-section, give nam-eval the same ones. Run "nam-eval --help" for all the options.


GUI
---

The Windows and Linux releases also have a GUI for the trainer: run NamTrainerGui (on Windows, NamTrainerGui.exe).
It runs nam-cpu-trainer for you and shows the training's progress. It uses the nam-cpu-trainer next to it and the
libraries in the gui folder, so keep the three together. It needs nothing else installed (it includes the .NET
runtime).


GPU builds
----------

The GPU builds (Windows, and the Linux "-gpu" build) train on the GPU by default, when there's a discrete GPU (a
graphics card) whose driver supports Vulkan 1.2 (current AMD, NVIDIA and Intel drivers do). Otherwise they say why and
train on the CPU. Integrated GPUs are only used with --gpu, since they train no faster than the CPU. --cpu always trains
on the CPU.

  - Windows: the build also runs without Vulkan, and then trains on the CPU.
  - Linux: the GPU build needs the Vulkan loader (libvulkan.so.1, from your distribution's libvulkan1 or vulkan-loader
    package) to start at all. Use the non-GPU build if you don't have it.


Requirements
------------

  - Windows and Linux x64: a CPU with AVX2 (x86-64-v3).
  - Mac: Apple Silicon (arm64) only. macOS may need you to allow the program to run, since it isn't notarized.


License
-------

nam-cpu-trainer is licensed under the GNU General Public License v3 (see LICENSE). The third-party code built into it
and its licenses are listed in THIRD-PARTY-NOTICES.txt.
