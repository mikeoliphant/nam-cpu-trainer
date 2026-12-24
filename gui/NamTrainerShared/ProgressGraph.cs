// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.Collections.Generic;
using System.Drawing;
using UILayout;

namespace NamTrainerShared
{
    /// <summary>
    /// A graph of a loss over the epochs, drawn into an image of its own at the screen's pixel size. Zero is at the
    /// bottom; the top follows training without its first part (<see cref="GetTopValue"/>), so small improvements late in
    /// training stay visible, and early values and spikes above it are cut off at the top. It changes in few, large steps.
    /// </summary>
    public class ProgressGraph : UIElement
    {
        // The part of the epochs so far that the top doesn't follow, from the first one: their loss is much higher. Less shows
        // more of the whole range, more shows the later epochs larger.
        const double SkippedPart = 0.1;

        // The level the top follows: this part of the other epochs are at or below it. Not the highest: single spikes would
        // change the scale as they come and go.
        const double LevelPercentile = 0.9;

        // The top stays where it is until the level is above it, or below this part of it
        const double MinLevel = 0.5;

        // A new top is this many times the level, which is then well away from both of those: it has to rise by 40% or fall by 30%
        // for the next change, so the scale can't go back and forth
        const double TopHeadroom = 1.4;

        UIImage image;
        GraphRenderer renderer;

        List<double> values;
        int drawnCount = -1;
        bool needsRender = true;

        public UIColor LineColor { get; set; }
        public UIColor FillColor { get; set; }
        public UIColor BestColor { get; set; }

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
        }

        /// <summary>
        /// The values to show (they may grow: the graph is redrawn when the count changes). Null for none.
        /// </summary>
        public void SetValues(List<double> newValues)
        {
            int count = (newValues != null) ? newValues.Count : 0;

            if ((newValues == values) && (count == drawnCount))
                return;

            // Another run or model starts with its own top
            bool isNew = (newValues != values) || (count < drawnCount);

            values = newValues;
            drawnCount = count;

            TopValue = GetTopValue(values, isNew ? 0 : TopValue);

            needsRender = true;

            InvalidateVisual();
        }

        /// <summary>
        /// The top of the graph for these values: the current one (0 for none) for as long as it fits the epochs it follows.
        /// </summary>
        public static double GetTopValue(List<double> values, double currentTop)
        {
            if ((values == null) || (values.Count == 0))
                return 0;

            double level = GetLevel(values);

            // Nothing to go by
            if (level <= 0)
                return (currentTop > 0) ? currentTop : 1;

            if ((level <= currentTop) && (level >= (currentTop * MinLevel)))
                return currentTop;

            return level * TopHeadroom;
        }

        static double GetLevel(List<double> values)
        {
            List<double> followed = new();

            for (int i = (int)(values.Count * SkippedPart); i < values.Count; i++)
            {
                // Not a failed epoch's
                if (double.IsFinite(values[i]))
                    followed.Add(values[i]);
            }

            if (followed.Count == 0)
                return 0;

            followed.Sort();

            // Between the two values nearest to it
            double position = LevelPercentile * (followed.Count - 1);

            int index = (int)position;
            int next = Math.Min(index + 1, followed.Count - 1);

            return followed[index] + ((followed[next] - followed[index]) * (position - index));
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

            if (count == 0)
                return;

            renderer.FillUnder(values, TopValue, FillColor);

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
