// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text.Json;

namespace NamTrainerShared
{
    /// <summary>
    /// The results nam-cpu-trainer's --tune saves (tuning.json, in the folder the GUI's settings are usually in).
    /// </summary>
    public static class TuningResults
    {
        // It takes a small part of this
        const int VersionMilliseconds = 2000;

        // The trainer asked last, and what it said (null if nothing): it's only asked again if it's another file, or a new one
        static (string Path, DateTime Written) askedTrainer;
        static string askedVersion;

        static string FilePath => SettingsFolder.FilePath("tuning.json");

        /// <summary>
        /// Whether there are results for every one of these model sizes (a --channels value, such as "3,8"). They may be
        /// out of date: see <see cref="IsOtherVersion"/>, and the trainer checks the rest when it runs.
        /// </summary>
        public static bool Cover(string channels)
        {
            try
            {
                using JsonDocument file = JsonDocument.Parse(File.ReadAllText(FilePath));

                var tuned = file.RootElement.GetProperty("sizes").EnumerateArray().Select(size => size.GetProperty("channels").GetInt32()).ToHashSet();

                return channels.Split(',').All(size => tuned.Contains(int.Parse(size)));
            }
            catch
            {
                return false;
            }
        }

        /// <summary>
        /// Whether the results are from another version of the trainer than this one, which then ignores them. False if either
        /// version isn't known.
        /// </summary>
        public static bool IsOtherVersion(string trainerPath)
        {
            try
            {
                using JsonDocument file = JsonDocument.Parse(File.ReadAllText(FilePath));

                string tunedVersion = file.RootElement.GetProperty("version").GetString();
                string trainerVersion = GetTrainerVersion(trainerPath);

                return !string.IsNullOrEmpty(tunedVersion) && !string.IsNullOrEmpty(trainerVersion) && (tunedVersion != trainerVersion);
            }
            catch
            {
                return false;
            }
        }

        static string GetTrainerVersion(string trainerPath)
        {
            var trainer = (trainerPath, File.GetLastWriteTimeUtc(trainerPath));

            if (trainer != askedTrainer)
            {
                askedTrainer = trainer;

                // Stays if asking fails
                askedVersion = null;
                askedVersion = ReadTrainerVersion(trainerPath);
            }

            return askedVersion;
        }

        // What its --version prints, which is only the version, or null
        static string ReadTrainerVersion(string trainerPath)
        {
            ProcessStartInfo startInfo = new ProcessStartInfo(trainerPath, "--version")
            {
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true
            };

            using Process process = Process.Start(startInfo);

            if (!process.WaitForExit(VersionMilliseconds))
            {
                process.Kill();

                return null;
            }

            return (process.ExitCode == 0) ? process.StandardOutput.ReadToEnd().Trim() : null;
        }
    }
}
