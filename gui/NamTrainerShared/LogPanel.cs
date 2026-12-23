// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System.Collections.Generic;
using UILayout;

namespace NamTrainerShared
{
    /// <summary>
    /// The trainer's output, in a scrolling list.
    /// </summary>
    public class LogPanel : HorizontalStack
    {
        readonly SwipeList logList;

        public LogPanel()
        {
            HorizontalAlignment = EHorizontalAlignment.Stretch;
            VerticalAlignment = EVerticalAlignment.Stretch;
            ChildSpacing = 4;

            logList = new SwipeList()
            {
                Font = Layout.Current.Theme.SmallFont,
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                VerticalAlignment = EVerticalAlignment.Stretch
            };
            Children.Add(logList);

            VerticalScrollBarWithArrows scrollBar = new VerticalScrollBarWithArrows()
            {
                VerticalAlignment = EVerticalAlignment.Stretch
            };
            Children.Add(scrollBar);

            // Items are given with the first output (ShowEnd), once the list has its size for the scroll bar
            logList.SetScrollBar(scrollBar.ScrollBar);
        }

        /// <summary>
        /// Shows the lines, scrolled to the last. Call it again when they have changed: it keeps the list itself, so only this
        /// thread may change it. The panel needs its size for this, so also call it when the panel is first shown.
        /// </summary>
        public void ShowEnd(List<string> lines)
        {
            // Reassigning the list updates the scroll bar for the new count
            logList.Items = lines;

            logList.SetTopItem(lines.Count);
        }
    }
}
