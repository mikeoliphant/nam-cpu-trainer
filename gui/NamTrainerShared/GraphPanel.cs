// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.Globalization;
using UILayout;

namespace NamTrainerShared
{
    /// <summary>
    /// The validation loss per epoch of the model being trained (or the last one trained), as a graph, with what it
    /// shows and its vertical range (zero to the value at its top). As high as the graph's usual height, or stretched: the
    /// graph then takes the room there is.
    /// </summary>
    public class GraphPanel : PanelSection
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
                VerticalAlignment = EVerticalAlignment.Stretch,
                ChildSpacing = 4
            };
            Content = stack;

            // Not stretched vertically, as a Dock is by default: the graph gets all the room to spare
            Dock header = new Dock()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                VerticalAlignment = EVerticalAlignment.Top
            };
            stack.Children.Add(header);

            header.Children.Add(titleText = new TextBlock("Validation loss per epoch")
            {
                TextFont = theme.SmallFont,
                TextColor = theme.MutedText
            });

            // As wide as the longest range it shows, so the text stays put as the numbers change (G3 gives at most
            // 8 characters, as in 0.000888 or 8.88E-05)
            theme.SmallFont.MeasureString("Graph range: 0 to 0.000888", out float topWidth, out _);

            header.Children.Add(topText = new TextBlock("-")
            {
                HorizontalAlignment = EHorizontalAlignment.Right,
                DesiredWidth = topWidth,
                TextFont = theme.SmallFont,
                TextColor = theme.MutedText
            });

            stack.Children.Add(graph = new ProgressGraph()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                VerticalAlignment = EVerticalAlignment.Stretch,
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
                    top = "Graph range: 0 to " + graph.TopValue.ToString("G3", CultureInfo.InvariantCulture);
            }

            if ((title == titleText.Text) && (top == topText.Text))
                return;

            bool titleChanged = (title != titleText.Text);

            titleText.Text = title;
            topText.Text = top;

            // The range is in a fixed-width box, so only a new title needs laying out again
            if (titleChanged)
                UpdateContentLayout();
        }
    }
}
