// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.Collections.Generic;
using System.Drawing;
using UILayout;

namespace NamTrainerGui
{
    /// <summary>
    /// A graph of a loss over the epochs, drawn into an image of its own at the screen's pixel size. Zero is at the
    /// bottom; the top follows the later half of training (<see cref="GetTopValue"/>), so small improvements late in
    /// training stay visible, and early values above it are cut off at the top.
    /// </summary>
    public class ProgressGraph : UIElement
    {
        UIImage image;
        GraphRenderer renderer;

        List<double> values;
        int drawnCount = -1;
        bool needsRender = true;

        public UIColor LineColor { get; set; }
        public UIColor FillColor { get; set; }
        public UIColor BestColor { get; set; }
        public UIColor GridColor { get; set; }

        /// <summary>The loss line's width, and the best-so-far line's, in layout units.</summary>
        public float LineWidth { get; set; } = 1.75f;
        public float BestLineWidth { get; set; } = 1;

        /// <summary>The value at the top of the graph, as last drawn (0 when there's nothing to draw).</summary>
        public double TopValue { get; private set; }

        public ProgressGraph()
        {
            UITheme theme = Layout.Current.Theme;

            LineColor = theme.Accent;
            FillColor = new UIColor(theme.Accent.R, theme.Accent.G, theme.Accent.B, (byte)40);
            // A soft yellow: stands apart from the blue loss line without the theme's orange Warning look
            BestColor = new UIColor(224, 196, 80);
            GridColor = theme.Border;
        }

        /// <summary>
        /// The values to show (they may grow: the graph is redrawn when the count changes). Null for none.
        /// </summary>
        public void SetValues(List<double> newValues)
        {
            int count = (newValues != null) ? newValues.Count : 0;

            if ((newValues == values) && (count == drawnCount))
                return;

            values = newValues;
            drawnCount = count;

            TopValue = GetTopValue(values);

            needsRender = true;

            InvalidateVisual();
        }

        /// <summary>
        /// The top of the graph: a little above the highest value in the later half of the epochs.
        /// </summary>
        public static double GetTopValue(List<double> values)
        {
            if ((values == null) || (values.Count == 0))
                return 0;

            double max = 0;

            for (int i = values.Count / 2; i < values.Count; i++)
                max = Math.Max(max, values[i]);

            return (max > 0) ? (max * 1.1) : 1;
        }

        protected override void DrawContents()
        {
            base.DrawContents();

            float scale = Layout.Current.TotalScale;

            int width = (int)Math.Round(ContentBounds.Width * scale);
            int height = (int)Math.Round(ContentBounds.Height * scale);

            if ((width < 2) || (height < 2))
                return;

            // A new image for a new size (the window was resized, or the display scale changed)
            if ((image == null) || (width != renderer.Width) || (height != renderer.Height))
            {
                image?.Texture.Dispose();

                image = new UIImage(width, height);
                renderer = new GraphRenderer(width, height);

                needsRender = true;
            }

            if (needsRender)
            {
                Render(scale);

                image.SetData(renderer.Pixels);

                needsRender = false;
            }

            Layout.Current.GraphicsContext.DrawImage(image, new Rectangle(0, 0, renderer.Width, renderer.Height),
                new RectF(ContentBounds.X, ContentBounds.Y, ContentBounds.Width, ContentBounds.Height), UIColor.White);
        }

        void Render(float scale)
        {
            renderer.Clear();

            int count = (values != null) ? values.Count : 0;

            float lineWidth = LineWidth * scale;

            // Room for the whole line when it's at the top or the bottom
            renderer.Margin = lineWidth / 2;

            if (count > 0)
                renderer.FillUnder(values, TopValue, FillColor);

            // A line at half the top value, over the fill
            renderer.DrawRow(renderer.Height / 2, GridColor);

            if (count == 0)
                return;

            // The best value so far, over the loss itself
            List<double> best = new(count);

            double bestSoFar = double.MaxValue;

            foreach (double value in values)
            {
                bestSoFar = Math.Min(bestSoFar, value);

                best.Add(bestSoFar);
            }

            renderer.DrawLine(values, TopValue, LineColor, lineWidth);

            renderer.DrawLine(best, TopValue, BestColor, BestLineWidth * scale);
        }
    }
}
