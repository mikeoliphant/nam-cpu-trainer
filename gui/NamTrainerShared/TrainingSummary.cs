// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.RegularExpressions;

namespace NamTrainerShared
{
    public enum EModelState
    {
        Waiting,
        Training,
        Done,
        Stopped,
        Failed,
        NotTrained
    }

    /// <summary>
    /// The progress of training one model (one channel count) of a run.
    /// </summary>
    public class ModelProgress
    {
        public int Channels { get; set; }
        public EModelState State { get; set; } = EModelState.Waiting;

        public int Epoch { get; set; }
        public double LastEpochSeconds { get; set; }
        public double TotalSeconds { get; set; }
        public double LearningRate { get; set; }
        public double TrainingLoss { get; set; } = double.NaN;
        public double ValidationLoss { get; set; } = double.NaN;
        public double BestValidationLoss { get; set; } = double.NaN;
        public int BestEpoch { get; set; }
        public double FirstEpochSeconds { get; set; }

        /// <summary>The validation loss of each epoch so far, in order.</summary>
        public List<double> ValidationHistory { get; } = new();

        /// <summary>The epoch time without epoch 1, which includes setting up (epoch 1's if it's the only one).</summary>
        public double AverageEpochSeconds { get; set; }
    }

    /// <summary>
    /// Follows nam-cpu-trainer's output, a line at a time, and keeps what it says about the run and each model.
    /// </summary>
    public class TrainingSummary
    {
        // "Epoch  12: 1.06s LR: 0.00397 MSE/MR-STFT: 0.00169489 ESR: 0.13020731 *"
        static readonly Regex epochRegex = new(@"^Epoch\s+(\d+):\s+([\d.]+)s\s+LR:\s+(\S+)\s+(\S+):\s+(\S+)(?:\s+(\S+):\s+(\S+))?(\s+\*)?\s*$");
        static readonly Regex channelListRegex = new(@"^Training NAM A2 with (.+) channels");
        static readonly Regex modelHeaderRegex = new(@"^=== (\d+) channels");
        static readonly Regex seedRegex = new(@"^Random seed: (\S+)");
        static readonly Regex lossRegex = new(@"^Loss: (.+)$");
        static readonly Regex delayRegex = new(@"^Delay: (-?\d+) samples");
        static readonly Regex bestRegex = new(@"^Best (\S+): (\S+)");
        static readonly Regex wroteRegex = new(@"^Wrote .* to (.+)$");
        static readonly Regex versionRegex = new(@"^nam-cpu-trainer v(\S+)");
        static readonly Regex copyrightRegex = new(@"^(Copyright .+)$");

        public List<ModelProgress> Models { get; } = new();

        /// <summary>The trainer's version ("0.2.0"), from the start of its output. Kept from run to run.</summary>
        public string TrainerVersion { get; private set; }

        /// <summary>The trainer's copyright line, as it prints it. Kept from run to run.</summary>
        public string TrainerCopyright { get; private set; }

        public string Seed { get; private set; }
        public string LossSpec { get; private set; }

        /// <summary>How many samples the capture was moved by to line up with the input.</summary>
        public string DelaySamples { get; private set; }

        /// <summary>The training loss's name as the trainer prints it ("MSE/MR-STFT").</summary>
        public string TrainingLossName { get; private set; } = "Loss";

        /// <summary>The validation loss's name ("ESR").</summary>
        public string ValidationLossName { get; private set; } = "ESR";

        /// <summary>The most epochs per model (the --epochs given to the trainer), or 0 if not known.</summary>
        public int MaxEpochs { get; set; }

        /// <summary>The .nam file written, once the trainer says so.</summary>
        public string WrittenModelPath { get; private set; }

        ModelProgress current;

        /// <summary>The model being trained, or the last one trained; null before the first.</summary>
        public ModelProgress CurrentModel => current;

        /// <summary>How much of the run is done, over all its models, from 0 to 1. Stays 0 without epochs (Tune).</summary>
        public float Progress
        {
            get
            {
                if (Models.Count == 0)
                    return 0;

                float done = 0;

                foreach (ModelProgress model in Models)
                {
                    if (model.State == EModelState.Done)
                        done += 1;
                    else if (MaxEpochs > 0)
                        done += Math.Min((float)model.Epoch / MaxEpochs, 1);
                }

                return done / Models.Count;
            }
        }

        public void Clear()
        {
            Models.Clear();

            current = null;
            Seed = null;
            LossSpec = null;
            DelaySamples = null;
            WrittenModelPath = null;
            TrainingLossName = "Loss";
            ValidationLossName = "ESR";
        }

        /// <summary>
        /// Takes a line of output. Returns whether it changed the summary.
        /// </summary>
        public bool ParseLine(string line)
        {
            Match match = epochRegex.Match(line);

            if (match.Success)
            {
                ParseEpoch(match);

                return true;
            }

            match = channelListRegex.Match(line);

            if (match.Success)
            {
                Models.Clear();

                foreach (string channels in match.Groups[1].Value.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries))
                {
                    if (int.TryParse(channels, out int count))
                        Models.Add(new ModelProgress() { Channels = count });
                }

                // A single model has no "=== n channels" header: it starts now
                if (Models.Count == 1)
                    StartModel(Models[0]);

                return true;
            }

            match = modelHeaderRegex.Match(line);

            if (match.Success)
            {
                int channels = int.Parse(match.Groups[1].Value);

                ModelProgress model = Models.Find(m => m.Channels == channels);

                if (model == null)
                {
                    model = new ModelProgress() { Channels = channels };

                    Models.Add(model);
                }

                StartModel(model);

                return true;
            }

            match = bestRegex.Match(line);

            if (match.Success)
            {
                if (current != null)
                {
                    if (TryParseNumber(match.Groups[2].Value, out double best))
                        current.BestValidationLoss = best;

                    current.State = EModelState.Done;
                }

                return true;
            }

            match = versionRegex.Match(line);

            if (match.Success)
            {
                TrainerVersion = match.Groups[1].Value;

                return true;
            }

            match = copyrightRegex.Match(line);

            if (match.Success)
            {
                TrainerCopyright = match.Groups[1].Value;

                return true;
            }

            match = seedRegex.Match(line);

            if (match.Success)
            {
                Seed = match.Groups[1].Value;

                return true;
            }

            match = lossRegex.Match(line);

            if (match.Success)
            {
                LossSpec = match.Groups[1].Value;

                return true;
            }

            match = delayRegex.Match(line);

            if (match.Success)
            {
                DelaySamples = match.Groups[1].Value;

                return true;
            }

            match = wroteRegex.Match(line);

            if (match.Success)
            {
                WrittenModelPath = match.Groups[1].Value;

                return true;
            }

            return false;
        }

        void StartModel(ModelProgress model)
        {
            // One before it that never said it finished was stopped
            if ((current != null) && (current != model) && (current.State == EModelState.Training))
                current.State = EModelState.Stopped;

            current = model;
            current.State = EModelState.Training;
        }

        void ParseEpoch(Match match)
        {
            if (current == null)
            {
                current = new ModelProgress();

                Models.Add(current);
            }

            current.State = EModelState.Training;

            current.Epoch = int.Parse(match.Groups[1].Value);

            TryParseNumber(match.Groups[2].Value, out double seconds);

            current.LastEpochSeconds = seconds;
            current.TotalSeconds += seconds;

            // Epoch 1 includes setting up, so it's left out of the average once there are others
            if (current.Epoch == 1)
            {
                current.FirstEpochSeconds = seconds;
                current.AverageEpochSeconds = seconds;
            }
            else
            {
                current.AverageEpochSeconds = (current.TotalSeconds - current.FirstEpochSeconds) / (current.Epoch - 1);
            }

            if (TryParseNumber(match.Groups[3].Value, out double learningRate))
                current.LearningRate = learningRate;

            TrainingLossName = match.Groups[4].Value;

            if (TryParseNumber(match.Groups[5].Value, out double trainingLoss))
                current.TrainingLoss = trainingLoss;

            if (match.Groups[6].Success)
            {
                ValidationLossName = match.Groups[6].Value;

                if (TryParseNumber(match.Groups[7].Value, out double validationLoss))
                {
                    current.ValidationLoss = validationLoss;

                    current.ValidationHistory.Add(validationLoss);
                }
            }

            // The trainer marks the best epoch so far with a "*"
            if (match.Groups[8].Success)
            {
                current.BestValidationLoss = current.ValidationLoss;
                current.BestEpoch = current.Epoch;
            }
        }

        /// <summary>
        /// The trainer has exited: marks the model it was on (and any it didn't get to). A stopped run still reports
        /// its best epoch, so the model it was on is marked stopped here.
        /// </summary>
        public void Finish(bool succeeded, bool stopped)
        {
            if (succeeded && stopped && (current != null))
                current.State = EModelState.Stopped;

            foreach (ModelProgress model in Models)
            {
                if (model.State == EModelState.Training)
                    model.State = succeeded ? EModelState.Stopped : EModelState.Failed;
                else if (model.State == EModelState.Waiting)
                    model.State = EModelState.NotTrained;
            }
        }

        static bool TryParseNumber(string text, out double value)
        {
            return double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out value);
        }
    }
}
