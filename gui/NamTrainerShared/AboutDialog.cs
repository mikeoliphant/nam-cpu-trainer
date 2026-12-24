// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.Diagnostics;
using System.Reflection;
using UILayout;

namespace NamTrainerShared
{
    /// <summary>
    /// The About popup: a program's name and version, its copyright, anything else worth saying, and its GitHub project,
    /// with a button that opens it.
    /// </summary>
    public class AboutDialog : InputDialog
    {
        /// <param name="assembly">The program's, for its version.</param>
        /// <param name="projectUrl">The GitHub project's address.</param>
        /// <param name="details">More lines, shown after the copyright.</param>
        public AboutDialog(string programName, Assembly assembly, string projectUrl, params string[] details)
        {
            UITheme theme = Layout.Current.Theme;

            VerticalStack contents = new VerticalStack()
            {
                ChildSpacing = theme.SmallFont.TextHeight,
                Margin = new LayoutPadding(9)
            };

            contents.Children.Add(new TextBlock(programName + " v" + GetVersion(assembly)));

            VerticalStack detailStack = new VerticalStack()
            {
                ChildSpacing = 4
            };
            contents.Children.Add(detailStack);

            detailStack.Children.Add(SmallText("Copyright (c) 2026 Mike Oliphant"));

            foreach (string line in details)
                detailStack.Children.Add(SmallText(line));

            contents.Children.Add(SmallText(projectUrl));

            SetContents(contents);

            AddInput(new DialogInput { Text = "Close", CloseOnInput = true, IsPrimary = true, IsCancel = true });
            AddInput(new DialogInput { Text = "View GitHub Project", Action = delegate { OpenUrl(projectUrl); } });
        }

        /// <summary>The project's version, with its suffix if it has one (0.1.0-beta.1).</summary>
        static string GetVersion(Assembly assembly)
        {
            string version = assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion ?? "0.0.0";

            // The build adds the commit, after a +
            return version.Split('+')[0];
        }

        static TextBlock SmallText(string text)
        {
            return new TextBlock(text)
            {
                TextColor = Layout.Current.Theme.MutedText,
                TextFont = Layout.Current.Theme.SmallFont
            };
        }

        /// <summary>Opens a web page in the default browser, with a popup if that fails.</summary>
        public static void OpenUrl(string url)
        {
            try
            {
                // The default browser (xdg-open on Linux)
                Process.Start(new ProcessStartInfo(url) { UseShellExecute = true })?.Dispose();
            }
            catch (Exception ex)
            {
                Layout.Current.ShowContinuePopup("Couldn't open the browser: " + ex.Message);
            }
        }
    }
}
