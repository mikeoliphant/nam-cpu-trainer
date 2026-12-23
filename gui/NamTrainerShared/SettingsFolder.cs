// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.IO;

namespace NamTrainerShared
{
    /// <summary>
    /// The folder the GUI's settings and the trainer's tuning.json are in. It must be the one the trainer uses
    /// (SystemInfo.h): %APPDATA%\nam-cpu-trainer on Windows, nam-cpu-trainer in $XDG_CONFIG_HOME or ~/.config elsewhere.
    /// </summary>
    public static class SettingsFolder
    {
        public static string FilePath(string fileName)
        {
            return Path.Combine(BaseFolder(), "nam-cpu-trainer", fileName);
        }

        static string BaseFolder()
        {
            // .NET's is the trainer's too, except on macOS: ~/Library/Application Support
            if (!OperatingSystem.IsMacOS())
                return Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData);

            string config = Environment.GetEnvironmentVariable("XDG_CONFIG_HOME");

            if (!string.IsNullOrEmpty(config))
                return config;

            return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".config");
        }
    }
}
