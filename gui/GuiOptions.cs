using System;
using System.IO;
using System.Text.Json;

namespace NamTrainerGui
{
    /// <summary>
    /// The settings the app remembers between runs.
    /// </summary>
    public class GuiOptions
    {
        static readonly JsonSerializerOptions jsonOptions = new() { WriteIndented = true };

        public string TrainerPath { get; set; } = "";
        public string InputPath { get; set; } = "";
        public string OutputPath { get; set; } = "";

        /// <summary>The --channels value: "3", "8", or "3,8" for a packed model.</summary>
        public string Channels { get; set; } = "3,8";

        /// <summary>The --epochs value: the most epochs to train each model for (the trainer's own default is 1000).</summary>
        public int Epochs { get; set; } = 100;

        /// <summary>Whether to train on the GPU (--gpu).</summary>
        public bool Gpu { get; set; }

        public static GuiOptions Load(string path)
        {
            return JsonSerializer.Deserialize<GuiOptions>(File.ReadAllText(path), jsonOptions);
        }

        public void Save(string path)
        {
            File.WriteAllText(path, JsonSerializer.Serialize(this, jsonOptions));
        }
    }
}
