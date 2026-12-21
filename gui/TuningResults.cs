// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.IO;
using System.Linq;
using System.Text.Json;

namespace NamTrainerGui
{
    /// <summary>
    /// The results nam-cpu-trainer's --tune saves (tuning.json, in the folder the GUI's settings are usually in).
    /// </summary>
    public static class TuningResults
    {
        static string FilePath => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData), "nam-cpu-trainer", "tuning.json");

        /// <summary>
        /// Whether there are results for every one of these model sizes (a --channels value, such as "3,8"). They may be
        /// out of date: only the trainer checks that.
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
    }
}
