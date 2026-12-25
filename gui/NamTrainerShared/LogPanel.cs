// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.Collections.Generic;
using UILayout;

namespace NamTrainerShared
{
    /// <summary>
    /// The trainer's output, in a scrolling list. Its lines can be selected and copied.
    /// </summary>
    public class LogPanel : HorizontalStack
    {
        readonly SwipeList logList;

        // How many lines there were when last shown
        int shownLines;

        public LogPanel()
        {
            HorizontalAlignment = EHorizontalAlignment.Stretch;
            VerticalAlignment = EVerticalAlignment.Stretch;
            ChildSpacing = 4;

            logList = new SwipeList()
            {
                Font = Layout.Current.Theme.SmallFont,
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                VerticalAlignment = EVerticalAlignment.Stretch,
                LineSelection = ELineSelection.Drag
            };
            Children.Add(logList);

            VerticalScrollBarWithArrows scrollBar = new VerticalScrollBarWithArrows()
            {
                VerticalAlignment = EVerticalAlignment.Stretch
            };
            Children.Add(scrollBar);

            logList.SetScrollBar(scrollBar.ScrollBar);
        }

        /// <summary>
        /// Shows the lines, scrolled to the last. Call it again when they have changed: it then follows the end, unless the user
        /// has scrolled away from it or is selecting lines. It keeps the list itself, so only this thread may change it.
        /// </summary>
        public void ShowLines(List<string> lines)
        {
            // Fewer lines: another run has started
            bool isNewLog = (lines != logList.Items) || (lines.Count < shownLines);

            shownLines = lines.Count;

            if (!isNewLog)
            {
                logList.ItemsChanged();

                return;
            }

            logList.ClearSelectedLines();

            logList.Items = lines;

            // At least one, as an empty log's end is its top: it wouldn't be followed
            logList.SetTopItem(Math.Max(lines.Count, 1));
        }
    }
}
