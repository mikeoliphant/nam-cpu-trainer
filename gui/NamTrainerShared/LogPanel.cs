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

        // The list keeps the line at its top when its height changes. If its end was in view, that's what should stay in view.
        public override void UpdateContentLayout()
        {
            // The list still has its last size here
            int topItem = logList.CurrentTopItemIndex;
            bool isAtEnd = (topItem + logList.NumDisplayedItems) >= (logList.ItemCount - 1);

            base.UpdateContentLayout();

            // Not past the end either way, which would leave room under the last line
            logList.SetTopItem(isAtEnd ? logList.ItemCount : topItem);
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
