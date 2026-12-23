// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.IO;
using UILayout;

namespace NamTrainerShared
{
    /// <summary>
    /// A labeled row for a file's path, which can be typed or chosen with the button after it.
    /// </summary>
    public class FileRow : HorizontalStack
    {
        // The most characters the box takes
        const int MaxPathLength = 1024;

        readonly TextBox pathBox;

        /// <param name="typeName">What the file dialog calls this type of file.</param>
        /// <param name="extension">The type's file extension, without the dot.</param>
        /// <param name="selectIcon">The name of an image for the button that chooses a file, or null for "Select". To be
        /// Icons.FileOpen everywhere once the UILayout package used here has it (after 0.2.0-preview.1).</param>
        public FileRow(string label, string path, string typeName, string extension, string selectIcon = null)
        {
            HorizontalAlignment = EHorizontalAlignment.Stretch;
            ChildSpacing = 10;

            Children.Add(new TextBlock(label)
            {
                VerticalAlignment = EVerticalAlignment.Center,
                DesiredWidth = 220
            });

            HorizontalStack pathStack = new HorizontalStack()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                ChildSpacing = 10
            };
            Children.Add(pathStack);

            pathBox = new TextBox(MaxPathLength)
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                VerticalAlignment = EVerticalAlignment.Center,
                Prompt = "(none)",
                EnterAction = delegate { ChangedAction?.Invoke(); }
            };

            pathBox.SetText(path);

            pathStack.Children.Add(pathBox);

            // At the right edge of the window, as high as the box
            FrameButton selectButton = (selectIcon != null) ? new ImageButton(selectIcon) { ToolTip = "Select File" } : new TextButton("Select");

            selectButton.VerticalAlignment = EVerticalAlignment.Stretch;
            selectButton.ClickAction = delegate { Select(typeName, extension); };

            pathStack.Children.Add(selectButton);
        }

        /// <summary>
        /// Called when a file is selected, or Enter pressed. A path typed without Enter is only in <see cref="FilePath"/>.
        /// </summary>
        public Action ChangedAction { get; set; }

        /// <summary>Gives the folder the file dialog starts in when there is no path yet (it may return null).</summary>
        public Func<string> DefaultFolder { get; set; }

        /// <summary>The path in the box, without surrounding spaces or quotes (as in a path copied with Windows' "Copy as path").</summary>
        public string FilePath
        {
            get { return pathBox.GetText().Trim().Trim('"'); }
            set { pathBox.SetText(value); }
        }

        void Select(string typeName, string extension)
        {
            string path = Layout.Current.GetFile(FolderOf(FilePath) ?? DefaultFolder?.Invoke(), typeName, extension);

            if (string.IsNullOrEmpty(path))
                return;

            pathBox.SetText(path);

            ChangedAction?.Invoke();
        }

        /// <summary>The path's folder, or null if there is no path.</summary>
        public static string FolderOf(string path)
        {
            if (string.IsNullOrEmpty(path))
                return null;

            return Path.GetDirectoryName(path);
        }
    }
}
