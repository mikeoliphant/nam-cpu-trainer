// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.Collections.Generic;
using System.IO;

namespace NamTrainerShared
{
    /// <summary>
    /// Finds the nam-cpu-trainer program.
    /// </summary>
    public static class TrainerFinder
    {
        public static readonly string TrainerExeName = OperatingSystem.IsWindows() ? "nam-cpu-trainer.exe" : "nam-cpu-trainer";

        /// <summary>
        /// The most recently built trainer: the saved one, one in the folder (as in a release), or one in a build folder
        /// above it (when run from the source tree). If there is none, an installed one (<see cref="FindInstalled"/>), or null.
        /// </summary>
        /// <param name="savedPath">The trainer used before, or null.</param>
        /// <param name="folder">The folder of the program looking for it.</param>
        public static string FindNewest(string savedPath, string folder)
        {
            List<string> found = new List<string>();

            if (!string.IsNullOrEmpty(savedPath) && File.Exists(savedPath))
                found.Add(savedPath);

            string dir = folder;

            while (!string.IsNullOrEmpty(dir))
            {
                foreach (string candidate in new[] { TrainerExeName, Path.Combine("build", "Release", TrainerExeName), Path.Combine("build", TrainerExeName) })
                {
                    string path = Path.Combine(dir, candidate);

                    if (File.Exists(path))
                        found.Add(path);
                }

                dir = Path.GetDirectoryName(dir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
            }

            string newest = null;
            DateTime newestTime = DateTime.MinValue;

            foreach (string path in found)
            {
                DateTime time = File.GetLastWriteTimeUtc(path);

                if (time > newestTime)
                {
                    newest = path;
                    newestTime = time;
                }
            }

            return newest ?? FindInstalled();
        }

        /// <summary>
        /// The trainer where its Windows installer puts it by default, for everyone or for the current user, or null. There
        /// is no such place on other systems.
        /// </summary>
        public static string FindInstalled()
        {
            if (!OperatingSystem.IsWindows())
                return null;

            string[] programFolders =
            {
                Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Programs")
            };

            foreach (string programFolder in programFolders)
            {
                // As in dist/nam-cpu-trainer.iss
                string path = Path.Combine(programFolder, "nam-cpu-trainer", TrainerExeName);

                if (File.Exists(path))
                    return path;
            }

            return null;
        }
    }
}
