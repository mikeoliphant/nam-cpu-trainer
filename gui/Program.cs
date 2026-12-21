// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Runtime.Loader;
using UILayout;
using UILayout.Windowing;

namespace NamTrainerGui
{
    class Program
    {
        // The native libraries loaded from the gui folder, by BaseName
        static readonly Dictionary<string, IntPtr> nativeLibraries = new(StringComparer.OrdinalIgnoreCase);

        [STAThread]
        static void Main(string[] args)
        {
            LoadNativeLibraries();

            // --settings <file>: use that settings file instead of the usual one (for testing without touching it)
            string settingsPath = null;

            int settingsIndex = Array.IndexOf(args, "--settings");

            if ((settingsIndex >= 0) && (settingsIndex + 1 < args.Length))
                settingsPath = Path.GetFullPath(args[settingsIndex + 1]);

            MonoGameLayout layout = new MonoGameLayout();

            const string title = "NAM CPU Trainer";

            using var window = new LayoutWindow(title, 1024, 720, layout);

            // The trainer's version and copyright are known once it has run
            MainInterface mainInterface = new MainInterface(settingsPath)
            {
                TrainerInfoAction = (version, copyright) =>
                {
                    string text = title;

                    if (version != null)
                        text += " v" + version;

                    if (copyright != null)
                        text += " - " + copyright;

                    window.Title = text;
                }
            };

            layout.RootUIElement = mainInterface;

            // While training, the close button asks first
            window.CloseRequested += mainInterface.CanClose;

            // A close the popup asked for, between frames
            bool closed = false;

            using WindowTimer closeTimer = WindowLoop.StartTimer(TimeSpan.FromMilliseconds(100), delegate
            {
                if (!mainInterface.CloseWanted || closed)
                    return;

                closed = true;

                window.Close();
            });

            window.Run();

            // Don't leave a training run going without its window
            mainInterface.KillTraining();
        }

        // A release has the GUI as a single file next to the trainer, and its native libraries (SDL, OpenAL, the file
        // dialog) in a gui folder beside it. Load them from there before MonoGame needs them: a library loaded by its
        // plain name (as MonoGame loads SDL) then gets the one already loaded, and .NET asks ResolvingUnmanagedDll for
        // the others. Run from a build folder, there is no gui folder and the libraries are next to the GUI as usual.
        // They are in the Mac release too (its gui folder only has licenses): there, a plain name doesn't get a library
        // already loaded from another folder, and MonoGame looks for SDL next to the GUI.
        static void LoadNativeLibraries()
        {
            string dir = Path.Combine(AppContext.BaseDirectory, "gui");

            if (!Directory.Exists(dir))
                return;

            foreach (string path in Directory.GetFiles(dir))
            {
                string name = Path.GetFileName(path);

                if (!name.EndsWith(".dll", StringComparison.OrdinalIgnoreCase) && !name.Contains(".so"))
                    continue;

                if (NativeLibrary.TryLoad(path, out IntPtr handle))
                    nativeLibraries[BaseName(name)] = handle;
            }

            AssemblyLoadContext.Default.ResolvingUnmanagedDll += (assembly, name) =>
                nativeLibraries.TryGetValue(BaseName(name), out IntPtr handle) ? handle : IntPtr.Zero;
        }

        // A library's name without "lib", extension or version: "libopenal.so", "openal.dll" and "openal" are all "openal"
        static string BaseName(string name)
        {
            name = Path.GetFileName(name);

            if (name.StartsWith("lib", StringComparison.Ordinal))
                name = name.Substring(3);

            int extension = name.IndexOf(".so", StringComparison.Ordinal);

            if (extension < 0)
                extension = name.IndexOf(".dll", StringComparison.OrdinalIgnoreCase);

            return (extension < 0) ? name : name.Substring(0, extension);
        }
    }
}
