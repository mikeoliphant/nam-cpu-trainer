// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.IO;
using UILayout;

namespace NamTrainerGui
{
    class Program
    {
        [STAThread]
        static void Main(string[] args)
        {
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

            window.Run();

            // Don't leave a training run going without its window
            mainInterface.KillTraining();
        }
    }
}
