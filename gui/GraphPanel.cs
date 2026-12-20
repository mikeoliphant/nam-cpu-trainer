// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.Globalization;
using UILayout;

namespace NamTrainerGui
{
    /// <summary>
    /// The validation loss per epoch of the model being trained (or the last one trained), as a graph, with what it
    /// shows and the value at its top.
    /// </summary>
    public class GraphPanel : Section
    {
        ProgressGraph graph;
        TextBlock titleText;
        TextBlock topText;

        public GraphPanel()
        {
            HorizontalAlignment = EHorizontalAlignment.Stretch;

            UITheme theme = Layout.Current.Theme;

            VerticalStack stack = new VerticalStack()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                ChildSpacing = 4
            };
            Content = stack;

            Dock header = new Dock()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch
            };
            stack.Children.Add(header);

            header.Children.Add(titleText = new TextBlock("Validation loss per epoch")
            {
                TextFont = theme.SmallFont,
                TextColor = theme.MutedText
            });

            header.Children.Add(topText = new TextBlock("-")
            {
                HorizontalAlignment = EHorizontalAlignment.Right,
                TextFont = theme.SmallFont,
                TextColor = theme.MutedText
            });

            stack.Children.Add(graph = new ProgressGraph()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                DesiredHeight = 140
            });
        }

        /// <summary>
        /// Shows the model being trained, or the last one trained.
        /// </summary>
        public void Refresh(TrainingSummary summary)
        {
            ModelProgress model = summary.CurrentModel;

            graph.SetValues(model?.ValidationHistory);

            string title = "Validation loss per epoch";
            string top = "-";

            if (model != null)
            {
                title = model.Channels + " channels: " + summary.ValidationLossName + " per epoch (yellow: best so far)";

                if (graph.TopValue > 0)
                    top = "Top: " + graph.TopValue.ToString("G3", CultureInfo.InvariantCulture);
            }

            if ((title == titleText.Text) && (top == topText.Text))
                return;

            titleText.Text = title;
            topText.Text = top;

            // The texts' widths changed: the right one moves
            UpdateContentLayout();
        }
    }
}
