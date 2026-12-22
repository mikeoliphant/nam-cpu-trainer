nam-cpu-trainer
===============

A single-executable trainer for Neural Amp Modeler (NAM) A2 models. It trains on the GPU when there is one (on a Mac,
through the included MoltenVK), and otherwise on the CPU.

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
    --gpu-check             Check the GPU against the CPU on made-up audio (no other options needed), and exit
    --tune                  Time training on the CPU and the GPU, print a report, and use the faster from then on
    --benchmark             Time training on a generated signal (100 epochs, without --input or --output), writing no
                            model: for comparing speed between computers, GPU and CPU, or versions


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

There is also a GUI for the trainer: run NamTrainerGui (on Windows, NamTrainerGui.exe). It runs nam-cpu-trainer for you
and shows the training's progress. It uses the nam-cpu-trainer next to it and its own libraries (in the gui folder, or
on a Mac the .dylib files next to it), so keep them together. It needs nothing else installed (it includes the .NET
runtime).

The Mac GUI is new, so please report how it works, at the address above.

Its Benchmark button times training on a generated signal (nam-cpu-trainer's --benchmark) with the chosen model size,
epochs and "Train on" setting, without needing capture files, and writes no model. Its Tune button (nam-cpu-trainer's
--tune) finds out whether the CPU or the GPU is faster for each model size, which "Train on: Auto" then uses.
Train suggests running it first if it hasn't been.


GPU training
------------

The builds train on the GPU by default, when there's a discrete GPU (a graphics card) whose driver supports Vulkan 1.2
(current AMD, NVIDIA and Intel drivers do), or an Apple Silicon GPU. Otherwise they say why and train on the CPU. Other
integrated GPUs are only used with --gpu, since they train no faster than the CPU. --cpu always trains on the CPU.

They also run without Vulkan installed (no GPU driver, or on Linux no Vulkan loader, libvulkan.so.1), and then train on
the CPU. On a Mac, GPU training runs on MoltenVK (Vulkan on Metal), which is included (libMoltenVK.dylib): keep it next
to nam-cpu-trainer.

Before training, the GPU's gradients for one mini-batch are checked against the CPU's, and a line says how far they
differ. If they don't match, or the GPU fails, training says why and uses the CPU instead (with --gpu, it stops with an
error). "nam-cpu-trainer --gpu-check" runs the check on its own: if GPU training doesn't work, please include its output
in a bug report. GPU training on Macs is new, so its output is welcome there either way.

"nam-cpu-trainer --tune" times training on the CPU and the GPU, and saves which is faster for each model size. Training
without --gpu or --cpu then uses that. Run it again after changing the GPU, its driver or the trainer's version. It
prints a report, which is the best thing to include in a question about speed.


Requirements
------------

  - Windows and Linux x64: a CPU with AVX2 (x86-64-v3).
  - Mac: Apple Silicon (arm64) only. macOS may need you to allow the program to run, since it isn't notarized: in a
    terminal, "xattr -dr com.apple.quarantine nam-cpu-trainer" on the extracted folder covers the trainer, the GUI
    and their libraries (.dylib files). The GUI uses .NET 10, which supports macOS 15 and
    later. There is also a disk image (.dmg) with the GUI as an app to drag to Applications.


License
-------

nam-cpu-trainer is licensed under the GNU General Public License v3 (see LICENSE). The third-party code built into it
and its licenses are listed in THIRD-PARTY-NOTICES.txt.
