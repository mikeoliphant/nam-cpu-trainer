// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace NamTrainerShared
{
    // The JSON code for GuiOptions, generated at build time: reflection doesn't survive trimming
    [JsonSourceGenerationOptions(WriteIndented = true)]
    [JsonSerializable(typeof(GuiOptions))]
    partial class GuiOptionsContext : JsonSerializerContext
    {
    }

    /// <summary>
    /// The settings the app remembers between runs.
    /// </summary>
    public class GuiOptions
    {
        public string TrainerPath { get; set; } = "";
        public string InputPath { get; set; } = "";
        public string OutputPath { get; set; } = "";

        /// <summary>The --channels value: a channel count ("1", "2", "3", "4", "8" or "16"), or "3,8" for a packed model.</summary>
        public string Channels { get; set; } = "3,8";

        /// <summary>The --epochs value: the most epochs to train each model for (the trainer's own default is 1000).</summary>
        public int Epochs { get; set; } = 100;

        /// <summary>Where to train: "auto" (the trainer's default: a discrete GPU in GPU builds if there is one,
        /// otherwise the CPU), "gpu" (--gpu) or "cpu" (--cpu).</summary>
        public string TrainOn { get; set; } = "auto";

        /// <summary>Whether Train suggests running Tune first when there are no results for the model size, or
        /// they are out of date.</summary>
        public bool SuggestTuning { get; set; } = true;

        /// <summary>Whether to warn before making a model for a sample rate other than 48 kHz (in the capture plugin).</summary>
        public bool WarnSampleRate { get; set; } = true;

        /// <summary>The keys of the metadata fields whose values are kept between runs.</summary>
        public List<string> RememberedMetadata { get; set; } = new() { "modeled_by" };

        /// <summary>The values of the remembered metadata fields, by key.</summary>
        public Dictionary<string, string> Metadata { get; set; } = new();

        public static GuiOptions Load(string path)
        {
            GuiOptions options = JsonSerializer.Deserialize(File.ReadAllText(path), GuiOptionsContext.Default.GuiOptions);

            // Null if the file says so
            if (options != null)
            {
                options.RememberedMetadata ??= new();
                options.Metadata ??= new();
            }

            return options;
        }

        /// <summary>A copy whose settings can be changed. The metadata's collections are shared with this one.</summary>
        public GuiOptions Clone()
        {
            return (GuiOptions)MemberwiseClone();
        }

        public void Save(string path)
        {
            File.WriteAllText(path, JsonSerializer.Serialize(this, GuiOptionsContext.Default.GuiOptions));
        }
    }
}
