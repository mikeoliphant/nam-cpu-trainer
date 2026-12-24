<h1 align="center">
  <img src="gui/NamTrainerGui/Logo.png" alt="" width="140" align="center">&nbsp;
  nam-cpu-trainer
</h1>

nam-cpu-trainer is a single-executable [neural-amp-modeler](https://github.com/sdatkinson/neural-amp-modeler) trainer with minimal external dependencies.

It trains on the CPU or GPU using a high-performance, highly portable training implementation based on [cpugrad](https://github.com/mikeoliphant/cpugrad).

## Getting it

Pre-built binaries for Windows x64, Linux x64 and Mac Arm64 can be downloaded from the [Releases](https://github.com/mikeoliphant/nam-cpu-trainer/releases) section. Note that the x64 binaries require a *reasonably* modern
CPU that supports the AVX2 instruction set. The Mac binary is only for Arm64 (not intel) Macs and will likely require some fiddling to let Apple's security let you run it: removing the download's quarantine flag from the whole folder (`xattr -dr com.apple.quarantine nam-cpu-trainer`) also covers the GUI and the libraries next to it, such as the MoltenVK that GPU training uses.

For Windows there is an installer (`nam-cpu-trainer-<version>-setup.exe`), which adds the GUI to the Start menu, and a zip with the same files that runs from wherever you extract it.

For Macs there is a disk image (`.dmg`), with the GUI as an app to drag to Applications, and a `.tgz` with the same programs for use from a terminal. The app isn't notarized by Apple, so macOS blocks it the first time you open it: go to System Settings > Privacy & Security and choose "Open Anyway", or run `xattr -dr com.apple.quarantine "/Applications/NAM CPU Trainer.app"`.

All the downloads train on the GPU when there is one (see [GPU training](#gpu-training)), and run fine on machines without Vulkan, training on the CPU. The Mac download includes MoltenVK (Vulkan on Apple's Metal), so it needs nothing installed.

Every download also includes a GUI for the trainer, `NamTrainerGui`. The Mac one is new. It has trained models on a real Mac, but few people have tried it so far, so please [report](https://github.com/mikeoliphant/nam-cpu-trainer/issues) how it works for you (a blurry or wrongly sized window, for example). It uses .NET 10, which supports macOS 15 and later.

Every download also includes `nam-eval`, which scores a trained model against its capture (see [Evaluating models](#evaluating-models)).

## Performance

Performance optimization is a constant work in progress, but it is already *much* better than trying to run the standard python trainer on CPU.

For example, my Ryzen 7 5700X CPU with 3200MHz RAM trains **A2 "lite"** models at **~1.05 seconds** per epoch, and **A2 "full"** models at **~2.5 seconds** per epoch.

On GPU, my Radeon RX 6700 trains **A2 "lite"** models at **~0.16 seconds** per epoch, and **A2 "full"** models at **~0.4 seconds** per epoch.

Performance depends highly on the following factors:

- Raw CPU speed
- Number of CPU cores
- Size of memory caches
- Compiler used (see below)

### Compilers

If you build nam-cpu-trainer yourself, the compiler makes a big difference to CPU speed. On Windows, **use clang, or Visual Studio 2026 or later**. On my Ryzen 7 5700X:

| Compiler | CPU training time | Validation time |
|---|---|---|
| clang 22 (clang-cl) | 1x | 1x |
| Visual Studio 2026 (MSVC 14.52) | about the same | about the same |
| Visual Studio 2022 (MSVC 14.44) | **about 2x** | **about 1.5x** |

The compiler doesn't change how fast the GPU itself runs, but validation is done on the CPU even when training on the GPU. With a fast GPU and a slow CPU build, training can end up waiting for validation.

The Windows and Linux release downloads are already built with clang. To see which compiler a build used, run `nam-cpu-trainer --tune`: it's on the `Version` line of the report. See [Building from source](#building-from-source) for how to build with clang.

## Usage

```
Usage: nam-cpu-trainer [--help] [--version] [--input <input.wav>] [--output <output.wav>]
                       [--config <config.json>] [--channels <channels>] [--threads <numThreads>]
                       [--epochs <maxEpochs>] [--patience <epochs|percent%>]
                       [--train-section <start:end>] [--validation-section <start:end>]
                       [--delay <samples|auto>] [--rand <randomSeed>] [--input-noise <dBFS>]
                       [--loss <lossSpec>] [--lr <learningRate>] [--lr-decay <decay>]
                       [--init <model.nam>] [--activation <name>] [--ir <taps>]
                       [--ir-lr-scale <scale>] [--gpu] [--cpu] [--gpu-check] [--tune]
                       [--tuning-file <tuning.json>] [--benchmark] [--stop-file <path>]
                       [--metadata <key=value>]...

Optional arguments:
  -h, --help                        shows help message and exits
  -v, --version                     prints version information and exits
  -i, --input <input.wav>           Input .wav file used for the capture (required, except with
                                    --benchmark)
  -o, --output <output.wav>         Output (captured) .wav file (required, except with
                                    --benchmark)
  --config <config.json>            Read option values from this JSON file. Options given on the
                                    command line override it. It's laid out like the
                                    "nam_cpu_trainer" section of a trained model's metadata (see
                                    the README)
  -c, --channels <channels>         Number of channels. A comma-separated list (like the default)
                                    trains a model of each size and packs them into one .nam file,
                                    like NAM's standard A2 (3 and 8 channels). A single value
                                    writes a plain model. Supported sizes: 1, 2, 3, 4, 8 and 16
                                      [default: "3,8"]
  -t, --threads <numThreads>        Number of threads (defaults to the number of physical cores)
  -e, --epochs <maxEpochs>          Maximum number of epochs to train for [default: 1000]
  --patience <epochs|percent%>      Stop training a model once its validation ESR hasn't improved
                                    for this many epochs, keeping the best epoch. A number of
                                    epochs ("50"), or a percentage of --epochs ("5%", rounded up).
                                    Validation ESR is noisy from one epoch to the next, so a short
                                    patience can stop a model that is still improving. A packed
                                    model's sizes each stop on their own (off by default)
  --train-section <start:end>       The part of the capture to train on, in seconds from the start
                                    (a negative number counts back from the end). Either side can
                                    be left out: no start is the start of the capture, or the end
                                    of the validation section if that comes first; no end is the
                                    end of the capture, or the start of the validation section if
                                    that comes after. "13:" (the default) trains from 13 s to the
                                    validation section, ":30" on the first 30 s [default: "13:"]
  --validation-section <start:end>  The part of the capture to validate on, like --train-section.
                                    It can come before or after the training section. "-9:" (the
                                    default) is the last 9 s, ":9" the first 9 s [default: "-9:"]
  --delay <samples|auto>            How many samples the output lags behind the input (negative if
                                    it's ahead). The output is moved by this much to line up
                                    before training. "auto" measures it from the two blips before
                                    the training section in NAM's standard (v3) input file. By
                                    default, files without the blips are trained on as they are;
                                    giving --delay auto makes that an error [default: "auto"]
  -r, --rand <randomSeed>           Random seed, for repeatability (by default a random seed is
                                    used, and recorded in the model)
  --input-noise <dBFS>              Add Gaussian noise at this RMS level (e.g. -75) to the
                                    training input (off by default)
  -l, --loss <lossSpec>             Training loss, as comma-separated name[:weight][:key=value...]
                                    terms. Losses:
                                        mse - mean squared error
                                        esr - error-to-signal ratio
                                        mrstft - multi-resolution STFT (sc = spectral convergence
                                          weight, logmag = log-magnitude weight, floor = level in
                                          dBFS below which log-magnitude errors fade out, -300 for
                                          none)
                                          defaults: sc=0 logmag=1 floor=-300
                                      [default: "mse:1,mrstft:0.0005"]
  --lr <learningRate>               Starting learning rate (see --lr-decay). A lower rate (e.g.
                                    0.001) can suit --init, which otherwise starts training with
                                    large steps that can move it away from a good starting model
                                      [default: 0.004]
  --lr-decay <decay>                Factor the learning rate is multiplied by after each epoch,
                                    greater than 0 and at most 1 (1 keeps it constant)
                                      [default: 0.993]
  --init <model.nam>                Start training from this model's weights instead of random
                                    ones. It must be an A2 model with the same channel count and
                                    activation (from a packed model, the submodel with that
                                    channel count is used)
  --activation <name>               Activation function: leakyrelu (the standard A2's) or
                                    fasttanh. fasttanh is smooth, which avoids the texture
                                    leakyrelu can add to slowly fading notes, but isn't a standard
                                    A2, so some players may not support it or may run it more
                                    slowly [default: "leakyrelu"]
  --ir <taps>                       Train an impulse response of this many samples (2 to 8192)
                                    after the A2 model, along with it. The .nam file is then a
                                    "Sequential" model, which needs a player that supports those
                                    (off by default)
  --ir-lr-scale <scale>             Learning rate for the --ir impulse response, as a fraction of
                                    --lr (by default sqrt(16 / taps), so 0.25 for 256 taps)
  --gpu                             Train on the GPU (Vulkan), in GPU builds, or stop with an
                                    error if that isn't possible. Validation still runs on the CPU
                                    threads. Not with --ir yet. Without --gpu or --cpu, GPU builds
                                    train on a discrete GPU or an Apple GPU if there is one, and
                                    otherwise on the CPU
  --cpu                             Train on the CPU, even in GPU builds
  --gpu-check                       Check the GPU against the CPU on made-up audio (no other
                                    options needed), print the results and timings, and exit. The
                                    exit code is 0 if the GPU matches the CPU
  --tune                            Time training on the CPU and the GPU (no other options
                                    needed), print a report, and save which is faster for each
                                    model size. Later training without --gpu or --cpu uses that.
                                    Tunes 3 and 8 channels unless --channels is given; --threads
                                    is used too, and other options are ignored. The report is also
                                    useful to send with a question about speed. Run it again after
                                    changing the GPU, its driver or this program's version
  --tuning-file <tuning.json>       With --tune, save the results to this file; otherwise, train
                                    with the results in it. The usual saved results are then
                                    neither used nor changed. As with those, results from a
                                    different system (or version) are ignored, with a warning
  --benchmark                       Train on a generated signal instead of a capture (without -i
                                    and -o), and write no model: for comparing training speed
                                    between computers, the GPU and the CPU, or versions. The
                                    signal is as long as NAM's standard input file, so epochs take
                                    as long as with a standard capture, and the model learns to
                                    copy it. It trains for 100 epochs unless --epochs is given,
                                    and the other options work as for training. Prints each model
                                    size's time
  --stop-file <path>                Stop training after the epoch in which this file appears, as
                                    with ctrl-c (keeping the best epoch so far, and writing the
                                    model). The file is removed when it's used, and must not exist
                                    at the start. For stopping runs that have no console to press
                                    ctrl-c in
  -m, --metadata <key=value>        Add a key=value pair to the model's metadata. Can be given
                                    more than once, e.g.:
                                        -m name="Boss SD-1" -m modeled_by=Mike
                                    NAM's standard keys include name, modeled_by, gear_make,
                                    gear_model, gear_type, tone_type, input_level_dbu and
                                    output_level_dbu [may be repeated]
```

For example, to train for 100 epochs:

```
nam-cpu-trainer -i input.wav -o output.wav -e 100
```

By default, this trains a packed A2 model: a 3 channel ("lite") and an 8 channel ("full") model in one .nam file, the same format the standard NAM trainer produces (see [Packed models](#packed-models)). To train a single model instead, give a single channel count, for example just the full model:

```
nam-cpu-trainer -i input.wav -o output.wav -c 8 -e 100
```

When training concludes, the resulting .nam file will be the same path/name as "output.wav", but with a .nam extension.

If an epoch has a new low ESR, you will see a "*" at the end of the line. This means that weights have been stored for this epoch, and it will be used to produce the model unless a better epoch comes later.

To end training early while still producing a model, hit "Ctrl-C". This will stop training after the current epoch ends, keeping the best epoch so far. When training a packed model, any remaining model sizes are skipped, and the models trained so far are written: a packed model if there are two or more, otherwise a single model. Hitting "Ctrl-C" again before training has stopped will immediately abort training - but will **not** create a model.

When there's no console to press Ctrl-C in (for example, a run started in the background or by a script), give a stop file with `--stop-file <path>`. Creating that file stops training after the current epoch, the same way as Ctrl-C. The file is removed when it's used, and must not exist when training starts.

To stop automatically once training stops improving, give `--patience`: a number of epochs (`--patience 50`), or a percentage of `--epochs` (`--patience 5%`, rounded up). Training a model stops when its validation ESR hasn't had a new best for that many epochs, and the best epoch is kept, as with Ctrl-C. Unlike Ctrl-C, a packed model's remaining sizes still train, each with its own patience. Validation ESR can jump a lot from one epoch to the next, so a short patience can stop a model that is still improving. It suits long runs best. The patience is saved in the model's metadata, with the epochs.

### GPU training

The builds train on the GPU by default, when there's a discrete GPU (a graphics card) whose driver supports Vulkan 1.2, which current AMD, NVIDIA and Intel drivers do, or an Apple Silicon GPU. Otherwise they say why, and train on the CPU. Other integrated GPUs aren't used by default: they share the CPU's memory bandwidth, so they train no faster than the CPU. Runs with `--ir` train on the CPU, since the GPU doesn't support it yet. Where the training runs (the GPU's name, or the number of CPU threads) is printed at the start of training.

To choose, give `--gpu` or `--cpu`:

```
nam-cpu-trainer -i input.wav -o output.wav -e 100 --cpu
```

`--cpu` always trains on the CPU. `--gpu` uses any usable GPU, integrated ones included, and stops with an error if there isn't one, rather than falling back to the CPU.

Before training, the GPU is checked against the CPU: both compute one mini-batch's gradients, first with an MSE loss (which checks the model's GPU code), then with the training loss. A line says how far they differ: typically 1e-7 to 1e-5 with MSE, and up to about 5e-4 with the default loss (MR-STFT is sensitive to float rounding in quiet frequency bands). If they don't match (more than 1e-3 with MSE or 1e-2 with the loss), or the GPU fails, training says why and uses the CPU instead. With `--gpu`, it stops with an error.

`nam-cpu-trainer --gpu-check` runs that check on its own, on made-up audio, for the 3 and 8 channel models, and shows how long a mini-batch takes on the GPU and on the CPU. It needs no other options, so it's a quick way to see whether a machine's GPU works, and what to send in a bug report if it doesn't.

`nam-cpu-trainer --tune` times training on the CPU and on the GPU for the 3 and 8 channel models (or those given with `-c`), and saves which is faster for each. Without `--gpu` or `--cpu`, later training then uses that instead of the rule above, so an integrated GPU is used where it's faster, and the CPU where the GPU is slower. It takes about 15 seconds on a fast GPU, longer on a slow one, and is best run with nothing else busy. It also tries different ways of running the GPU code, and saves the fastest.

The results are kept in `tuning.json`, in the same settings folder as the GUI's (`%APPDATA%\nam-cpu-trainer` on Windows, `~/.config/nam-cpu-trainer` elsewhere). They're ignored if the GPU, its driver, the CPU, the number of threads or the trainer's version changes, so run it again then. Training prints a warning at the start when there are no results it can use for the model sizes being trained (unless it's told to use the CPU with `--cpu`, or there's no usable GPU). Delete the file to go back to the rule above.

`--tuning-file <path>` keeps the results in a file of your choice instead: with `--tune` they're saved there, and without it training uses them. The usual `tuning.json` is then neither used nor changed. This is for servers and containers, where the settings folder may not last or be writable, for a file for each machine or thread count, and for testing:

```
nam-cpu-trainer --tune --tuning-file server1.json
nam-cpu-trainer -i input.wav -o output.wav --tuning-file server1.json
```

Training stops with an error if the file is missing or isn't a tuning file. Results from a different system are ignored with a warning, as above, since the timings only apply where they were measured.

It prints a report with the trainer's version and compiler, the CPU, the GPU and its driver, and the times, which is the best thing to include in a question about speed. Nothing in it identifies you; the line after it, with the file's path, may have your user name in it.

`nam-cpu-trainer --benchmark` trains on a generated signal instead of a capture, and writes no model, to compare training speed: between computers, GPU and CPU (with `--gpu` or `--cpu`), or versions. The signal is as long as NAM's standard input file, so an epoch takes as long as it would with a standard capture. It runs 100 epochs unless `--epochs` is given, and prints each model size's time; the other options (such as `-c`) work as for training.

On a Mac, GPU training runs on [MoltenVK](https://github.com/KhronosGroup/MoltenVK), which translates Vulkan to Metal. The Mac download uses the `libMoltenVK.dylib` next to the trainer first, then an installed Vulkan loader or MoltenVK (from LunarG's Vulkan SDK or Homebrew). Setting `GPUGRAD_VULKAN_LIBRARY` to a library's path uses that one instead (on any system), for example another Vulkan driver. GPU training on Macs is new. It has been tested on an M3 Max, an M4 Pro and an M5. On some Macs the CPU is faster for the larger models, so it's worth running `--tune`.

The mini-batches train on the GPU, while the CPU threads still run validation after each epoch. The default loss (MSE and MR-STFT) and MSE alone run entirely on the GPU. Other losses (such as `esr`, or MR-STFT with `sc`) are computed on the CPU between the GPU's steps, which works, but is slower.

For the MR-STFT loss, the target's spectra are computed once at the start, on the CPU, and kept in GPU memory: about 0.9 GB for the standard input file. If the GPU doesn't have room for them, a message says so and the loss is computed on the CPU instead.

The GPU computes in a different order than the CPU, so a GPU run doesn't give the same model as a CPU run with the same seed, though the quality is comparable. `--ir` isn't supported on the GPU yet.

### Packed models

When `-c` is given a comma-separated list of channel counts (the default is `3,8`), a model of each size is trained, smallest first, and they are written as one "SlimmableContainer" .nam file. Players that support packed models pick one of the models with a size or quality setting: with two models, a setting below 0.5 uses the smaller model and anything above that uses the larger one. Older players that don't support packed models can't load these files, so use a single channel count (such as `-c 8`) for those.

The smallest model trains fastest, so training it first gives the quickest indication of whether a capture is training well. Each model size starts from the same random seed, so each model in a packed file is the same as training that size on its own with `-c` and the same seed.

Each model in the file has its own loudness and `nam_cpu_trainer` metadata. The file's top-level metadata has the largest model's loudness and any `-m` metadata.

### Training loss

The loss used for training is set with `--loss`, as a comma-separated list of weighted terms. Each term is a loss name, optionally followed by `:weight` (default 1) and any number of `:key=value` parameters:

| Spec | Meaning |
|---|---|
| `mse:1,mrstft:0.0005` | MSE plus 0.0005 x MR-STFT (the default, similar to the standard NAM trainer) |
| `mse` | MSE only |
| `mse:1,mrstft:0.0005:sc=1` | Also include the spectral convergence part of MR-STFT |
| `mse:1,mrstft:0.0005:floor=-90` | Fade out MR-STFT errors in frequency bins below -90 dBFS (experimental) |

By default, the MR-STFT loss uses only its log-magnitude part (`sc=0:logmag=1`).

The log-magnitude part can be given a soft floor with `floor`: errors in frequency bins well below this level fade out. It is in dB relative to a full-scale sine, with the target normalized to -18 dBFS RMS. It is off by default (`floor=-300`, which is too low to have any effect). Near-silent bins otherwise contribute a large part of the MR-STFT gradient, so a floor also makes the gradient smaller, and the same weight counts for less. `nam-eval` prints the standard MR-STFT (including spectral convergence, with no floor) and, for models with a saved training loss, MR-STFT with the settings the model was trained with.

Names and keys are case-insensitive. The full loss, with all defaults filled in, is printed at the start of training.

Whatever the training loss, the best epoch is always chosen by validation ESR.

### Evaluating models

`nam-eval` scores a model against a capture, using the same input and output files as training:

```
nam-eval --nam model.nam --input input.wav --output output.wav
```

It prints a summary of the model's structure, then plays the input through the model and compares the result with the output over the validation section, printing the MSE, ESR and MR-STFT, and the model's [zippering](#zippering). A packed model is evaluated at quality 0 and 1 (its smallest and largest sizes):

```
Model: packed, 2 sizes
  Quality < 0.5: WaveNet: 3 channels x 23 layers, LeakyReLU, head 16 taps (receptive field 6346 samples, 132.2 ms), 1871 weights
  Quality >= 0.5: WaveNet: 8 channels x 23 layers, LeakyReLU, head 16 taps (receptive field 6346 samples, 132.2 ms), 12146 weights
Validation section: 181 s to 190 s (9 s)

Packed model, quality setting: 0
Delay samples: 1
MSE: 0.00001634
ESR: 0.00082672
MR-STFT: 0.18950820
Zippering: -62.7 dB (110 Hz: -60.4, 220 Hz: -61.9, 440 Hz: -65.7)

Packed model, quality setting: 1
Delay samples: 1
MSE: 0.00000309
ESR: 0.00015633
MR-STFT: 0.08203074
Zippering: -69.1 dB (110 Hz: -66.3, 220 Hz: -69.1, 440 Hz: -72.1)
```

Validation ESR moves around from epoch to epoch during training, so this gives a steadier number for comparing models. `--quality` evaluates one size of a packed model, as a player's quality setting would pick it, and `--render <file.wav>` writes the model's output over the whole input (at quality 1 unless `--quality` is given). With only `--nam`, it prints the summary and the zippering. A model trained by nam-cpu-trainer is evaluated over the sections saved in its metadata, and prints "Sections from the model: ..." (see [Training and validation sections](#training-and-validation-sections)).

### Zippering

Models with a piecewise linear activation (LeakyReLU, as in the standard A2) can add an audible texture to slowly fading notes, called zippering here. It is too small to show up in the ESR, so `nam-eval` measures it separately: it plays three slowly fading notes through the model, and prints how unevenly their harmonics fade, in dB relative to the note. Lower is smoother.

```
Zippering: -57.5 dB (110 Hz: -64.8, 220 Hz: -60.8, 440 Hz: -47.0)
```

Only compare models of the same capture, because some of the unevenness can come from the gear itself.

Training with `--activation fasttanh` avoids it, because that activation is smooth. The model is then not a standard A2 (its activation is NAM's "Fasttanh"), so check that your player supports it.

### Starting from an existing model

By default, training starts from random weights. `--init` starts it from an existing model's weights instead, which can converge in far fewer epochs when the model is close to the capture (for example, a general-purpose base model, or a previous capture of similar gear):

```
nam-cpu-trainer -i input.wav -o output.wav -c 3 -e 50 --init base.nam
```

The model must be an A2 model with the same channel count and activation as the one being trained. For a packed model (`-c 3,8`), the `--init` file must be a packed model with a submodel of each size, and each size starts from its matching submodel. The file is checked against every size before training starts.

The optimizer state starts fresh, and the default learning rate (0.004) is meant for random weights, so its large first steps can make the first epoch or two worse than the starting model. A lower learning rate avoids this, for example:

```
nam-cpu-trainer -i input.wav -o output.wav -c 3 -e 50 --init base.nam --lr 0.001
```

The target is normalized for training (see [Reproducibility](#reproducibility)). If the `--init` model was trained by nam-cpu-trainer, it starts at the normalized level it was trained at, so it starts at the right level for any capture. For other models, which don't record their normalization, the output level is kept as it is, relative to the capture.

### Impulse response

`--ir <taps>` trains an impulse response (a FIR filter) after the A2 model, along with it. The A2 model itself stays standard. For example, with 256 samples (5.3 ms):

```
nam-cpu-trainer -i input.wav -o output.wav -e 100 --ir 256
```

Training starts with the impulse response passing the signal through unchanged, and its first tap stays at 1. Its learning rate is `--lr` times `--ir-lr-scale`, which by default is lower for longer impulse responses.

The .nam file is then a "Sequential" model: the A2 model, followed by a "Linear" one with the impulse response. It can only be loaded by players that support those. In a packed model, each size has its own impulse response.

`--init` can be used with a model that has an impulse response, as long as `--ir` is at least as long. If the `--init` model doesn't have one, it starts out passing the signal through.

### Model metadata

Extra information can be added to the output .nam file's metadata with `-m key=value`, which can be repeated:

```
nam-cpu-trainer -i input.wav -o output.wav -m name="Boss SD-1" -m modeled_by=Mike -m gear_type=pedal
```

NAM's [standard metadata keys](https://neural-amp-modeler.readthedocs.io/en/latest/model-file.html) are `name`, `modeled_by`, `gear_make`, `gear_model`, `gear_type` and `tone_type`, which NAM players and model sites may show, and `input_level_dbu` and `output_level_dbu`, which players may use for calibration. The two levels must be numbers; all other values are stored as strings. Any other keys are stored as well. `date`, `loudness` and `nam_cpu_trainer` are written by the trainer and can't be set this way.

### Reproducibility

The random seed is printed at the start of training. Re-running with `-r <seed>` and the same other settings (including the number of threads) reproduces the same model.

The output .nam file records the training settings and results in a `nam_cpu_trainer` section of its metadata: trainer version, loss, seed, the `--init` model's file name (if used), the impulse response's length and learning rate scale (if used), thread count, epochs (requested, completed and best), validation ESR, input noise (if used), target normalization, optimizer settings, the training and validation sections (as given, and where they were in the capture) and the delay (as given, and the samples the capture was aligned by).

### Training and validation sections

`--train-section` and `--validation-section` set which parts of the capture are trained and validated on, as `start:end` in seconds (`9.5` works too). A negative number counts back from the end of the capture. Either side can be left out:

- No start: the start of the capture, or the end of the other section if that comes before this one.
- No end: the end of the capture, or the start of the other section if that comes after this one.

The validation section can come before or after the training section, but they can't overlap. Some examples:

| Sections | Training | Validation |
|---|---|---|
| `--train-section 13: --validation-section -9:` (the defaults) | from 13 s to the last 9 s | the last 9 s |
| `--validation-section :9 --train-section 9:` | everything after the first 9 s | the first 9 s |
| `--train-section :60 --validation-section 60:70` | the first 60 s | 60 s to 70 s |
| `--train-section -60: --validation-section :10` | the last 60 s | the first 10 s |

Only giving one of them keeps the other's default: `--validation-section :9` alone trains from 13 s to the end. The trainer prints where the sections are in the capture before training, and the model's metadata records them.

`nam-eval` scores a model over its validation section, and measures the capture's level over the training section, as the trainer does. It takes each section from its option if given, else from the model's metadata (for a model trained by nam-cpu-trainer), else the default. So a model trained with other sections is scored over the same ones without giving them again, and the options are for models trained elsewhere, or for scoring over another part of the capture.

### Capture delay

A capture often lags behind the input file, usually by an audio buffer or two in the recording setup. A model can't learn a delay longer than its receptive field at all, and a shorter one wastes some of the model and ends up as latency when playing it. So the output is lined up with the input before training.

By default (`--delay auto`), the delay is measured from the two blips (single-sample spikes) at 10.5 s and 11.5 s in the standard v3 NAM/Tone3000 input file. If they aren't found close to where they should be (up to half a second late), the trainer works out roughly where the output lines up with the input from how their levels go up and down, and looks for them there. So a recording can start any time before the input does, or up to about 10 seconds into it: the blips have to be in it. The output is then moved by one sample less than measured, as in the standard NAM trainer, since a sample left over does no harm but one too many does. A capture that's already aligned isn't moved. The trainer prints the delay before training:

```
Delay: 1023 samples (measured 1024, less 1 for safety)
```

If the output's response to the blips isn't clear, or the two don't agree, training stops with an error rather than guessing. Give the delay yourself then: `--delay 1024` moves the output by exactly that many samples (a negative number is for an output that's ahead of the input), and `--delay 0` trains on the files as they are. Input files without the blips are also trained on as they are, unless `--delay auto` is given on the command line, which makes that an error.

The training and validation sections stay at the same place in the input: aligning only takes the delay's length off the end of the capture, or nothing if the output is long enough to still reach the input's end.

`nam-eval` aligns the capture by the delay saved in the model's metadata, or by its own `--delay` if given. Its "Delay samples" is what's left after that.

### Sample rates

NAM models are normally for 48 kHz, but a model can be trained for another sample rate, such as for a device that only runs at 44.1 kHz. There's no option for it: the model gets the sample rate of the input and output files, which must be the same. To make a 44.1 kHz model, resample the standard input file to 44.1 kHz, and play and record it at that sample rate.

- The model file records its sample rate, but not every player checks it. One that assumes 48 kHz won't sound right.
- The model covers the same number of samples at any sample rate, so less time at a higher one: about 144 ms at 44.1 kHz, 132 ms at 48 kHz and 66 ms at 96 kHz. An epoch also takes longer at a higher sample rate, since there are more samples to train on.
- The delay is still measured from the blips in a resampled standard input file. Resampling makes them ring a little, so it can come out up to about 0.3 ms short (or slightly negative, for a capture that's already aligned). That does no harm.
- An `--init` model must have the same sample rate as the files, and so must a model given to `nam-eval`.

### Config files

`--config <config.json>` reads option values from a JSON file. Options given on the command line override the file's values, and options in neither use their defaults:

```
nam-cpu-trainer -i input.wav -o output.wav --config settings.json -e 200
```

The file is laid out like the `nam_cpu_trainer` metadata section, so a section copied from a .nam file works as a config file. Its results (`version`, `validation_esr`, `target_normalization`, the sections' `start_seconds` and `end_seconds`, the delay's `samples` and `measured`, and the completed and best epochs) are ignored, as are `segment` and `mini_batch`, which aren't options. Any other key is an error, so a misspelled setting doesn't go unnoticed. Every setting is optional:

```json
{
  "channels": [3, 8],
  "activation": "leakyrelu",
  "loss": "mse:1,mrstft:0.0005",
  "seed": 12345,
  "init": "base.nam",
  "threads": 8,
  "epochs": { "requested": 1000, "patience": "5%" },
  "ir": { "taps": 256, "lr_scale": 0.25 },
  "input_noise_dbfs": -75,
  "optimizer": { "lr": 0.004, "lr_decay": 0.993 },
  "data": { "train": { "section": "13:" }, "validation": { "section": "-9:" }, "delay": { "setting": "auto" } }
}
```

| Setting | Option |
|---|---|
| `channels` | `--channels`: a channel count or a list of them |
| `activation` | `--activation` |
| `loss` | `--loss` |
| `seed` | `--rand` |
| `init` | `--init`: a relative path is relative to the config file's folder |
| `threads` | `--threads` |
| `epochs` | `--epochs`: `{ "requested": n }`, or just the number. `--patience` is `patience` in the object: a number of epochs, or a percentage string like `"5%"` |
| `ir` | `--ir` (`taps`) and `--ir-lr-scale` (`lr_scale`). `--ir` on the command line replaces the file's `lr_scale` too, since that is for the file's own length |
| `input_noise_dbfs` | `--input-noise` |
| `optimizer` | `--lr` (`lr`) and `--lr-decay` (`lr_decay`) |
| `data` | `--train-section` (`train.section`), `--validation-section` (`validation.section`) and `--delay` (`delay.setting`: a number of samples or `"auto"`, which here trains on files without the blips as they are) |

`channels` and `activation` aren't in the metadata section: a model's channel count and activation are in its model configuration. A packed model's section has `channels`, but only the settings the sizes share (no epochs, optimizer or input noise), so for a packed model use one size's section, or add the settings to it.

## Building

nam-cpu-trainer builds with CMake, from a recursive clone (`git clone --recursive`). The GPU support is built when the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) is found:

- Windows: install the Vulkan SDK, which sets the `VULKAN_SDK` environment variable.
- Linux: install the Vulkan headers and loader, and `glslc` (on Ubuntu, `sudo apt install libvulkan-dev glslc`).
- macOS: install the macOS Vulkan SDK and run its `setup-env.sh` before configuring. To train on the GPU, copy the SDK's `libMoltenVK.dylib` next to `nam-cpu-trainer` (or install the SDK's system-wide files).

`-DCPUGRAD_GPU=OFF` builds without it, and `-DCPUGRAD_GPU=ON` makes a missing SDK an error. The CMake output says which way it went.

## Functionality

The trainer is currently capable of training NAM A2 models of 1, 2, 3 ("lite"), 4, 8 ("full"), or 16 channels, either as a single model or packed together into one model file. By default it trains a packed 3 and 8 channel model, like the standard NAM trainer.

By default the training and validation sections are those of the standard v3 NAM/Tone3000 input file: the first 13 seconds are skipped, training runs from there to the validation section, and the last 9 seconds are used for validation. For other input files, set the sections with `--train-section` and `--validation-section` (see [Training and validation sections](#training-and-validation-sections)).

The input and output files must be mono and have the same sample rate (normally 48 kHz, see [Sample rates](#sample-rates)), and the output long enough for both sections (with the defaults, longer than 22 seconds). They don't have to be the same length: what the output has past the end of the input is ignored, once it's lined up with it (see [Capture delay](#capture-delay)), and if it stops early, only the part it covers is used. Files are read with [AudioDecode](https://github.com/mikeoliphant/AudioDecode), so any common WAV sample format works.

Model "loudness" and "gain" values are calculated and included in the output model.

Current differences/limitations with respect to the standard python NAM trainer:

- auto-alignment of the input/output files only works with the standard v3 input file, or a resampled copy of it (see [Capture delay](#capture-delay))

## Building from source

First clone the repository:
```bash
git clone --recurse-submodules -j4 https://github.com/mikeoliphant/nam-cpu-trainer
cd nam-cpu-trainer/build
```

Then compile the plugin using:

**Linux/MacOS**
```bash
cmake .. -DCMAKE_BUILD_TYPE="Release"
make -j4
```

**Windows** (with clang, recommended - see below)
```bash
cmake.exe -G "Visual Studio 18 2026" -A x64 -T ClangCL ..
cmake --build . --config=release -j4
```

**Windows** (with MSVC)
```bash
cmake.exe -G "Visual Studio 18 2026" -A x64 ..
cmake --build . --config=release -j4
```

Note - you'll have to change the Visual Studio version if you are using a different one. Also note that instead of "cmake --build", you can just load the .slnx file into Visual Studio and build it there.

CPU performance is highly dependent on the compiler (see [Compilers](#compilers)). In my experience, the **best performance can be had with recent versions of clang++**.

To use clang on Windows, make sure you have the relevant packages installed using the Visual Studio installer ("C++ Clang Compiler for Windows" and "MSBuild support for LLVM (clang-cl) toolset"). CMake can't change the compiler of an existing build folder, so to switch, start from an empty build folder.

## CMake Options

```-DTARGET_ARCH=<arch>```: For clang/gcc, you can use this to change the default "-march=<arch>" ("-mcpu=<arch>" on Apple Silicon) for the compiler. It defaults to "native".

Note - building with GCC 15 on a CPU that supports AVX-512 FP16 (such as recent Intel server CPUs) currently fails with errors in Eigen's `PacketMathFP16.h`, because "-march=native" enables Eigen's AVX-512 FP16 code. To work around this, use ```-DTARGET_ARCH=x86-64-v3```.

## Using the training code in other programs

The parts of the trainer that aren't specific to the nam-cpu-trainer executable are in `nam-train/`, as headers: the A2 model (`NAM.h`), reading captures the way NAM's trainer prepares them (`Capture.h`, `Audio.h`), reading and writing A2 .nam files (`NamFile.h`), stopping training early (`TrainingStop.h`) and command-line help (`CommandLine.h`). To use them from another CMake project, add `nam-train` (with this repository, for example, as a submodule) and link the `nam-train` target:

```
add_subdirectory(deps/nam-cpu-trainer/nam-train nam-train)
target_link_libraries(MyTrainer PRIVATE nam-train)
```

It brings in cpugrad and AudioDecode from this repository's `deps/` (unless the project has added them already). Compile options, such as the architecture flags above, are the including project's.

