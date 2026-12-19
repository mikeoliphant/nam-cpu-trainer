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
        UIColor[] pixels;
        int imageWidth;
        int imageHeight;

        List<double> values;
        int drawnCount = -1;
        bool needsRender = true;

        public UIColor LineColor { get; set; }
        public UIColor FillColor { get; set; }
        public UIColor BestColor { get; set; }
        public UIColor GridColor { get; set; }

        /// <summary>The value at the top of the graph, as last drawn (0 when there's nothing to draw).</summary>
        public double TopValue { get; private set; }

        public ProgressGraph()
        {
            UITheme theme = Layout.Current.Theme;

            LineColor = theme.Accent;
            FillColor = new UIColor(theme.Accent.R, theme.Accent.G, theme.Accent.B, (byte)40);
            BestColor = theme.MutedText;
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
            if ((image == null) || (width != imageWidth) || (height != imageHeight))
            {
                image?.Texture.Dispose();

                image = new UIImage(width, height);
                pixels = new UIColor[width * height];

                imageWidth = width;
                imageHeight = height;

                needsRender = true;
            }

            if (needsRender)
            {
                Render();

                image.SetData(pixels);

                needsRender = false;
            }

            Layout.Current.GraphicsContext.DrawImage(image, new Rectangle(0, 0, imageWidth, imageHeight),
                new RectF(ContentBounds.X, ContentBounds.Y, ContentBounds.Width, ContentBounds.Height), UIColor.White);
        }

        void Render()
        {
            Array.Clear(pixels);

            // A line at half the top value
            FillRows(0, imageWidth - 1, imageHeight / 2, imageHeight / 2, GridColor);

            int count = (values != null) ? values.Count : 0;

            if (count == 0)
                return;

            int thickness = Math.Max(1, (int)Math.Round(Layout.Current.TotalScale * 1.5f));

            // The best value so far under the loss itself
            List<double> best = new(count);

            double bestSoFar = double.MaxValue;

            foreach (double value in values)
            {
                bestSoFar = Math.Min(bestSoFar, value);

                best.Add(bestSoFar);
            }

            DrawCurve(values, LineColor, FillColor, thickness);

            DrawCurve(best, BestColor, UIColor.Transparent, Math.Max(1, thickness / 2));
        }

        // The curve column by column: each column's value interpolated between the epochs either side, joined to the
        // column before it with a vertical run so the line stays unbroken
        void DrawCurve(List<double> curve, UIColor lineColor, UIColor fillColor, int thickness)
        {
            int count = curve.Count;
            int previousRow = -1;

            for (int x = 0; x < imageWidth; x++)
            {
                double position = (count > 1) ? ((double)x * (count - 1) / (imageWidth - 1)) : 0;

                int index = Math.Min((int)position, count - 1);
                double fraction = position - index;

                double value = (index + 1 < count) ? (curve[index] + ((curve[index + 1] - curve[index]) * fraction)) : curve[index];

                int row = ValueToRow(value);

                if (fillColor.A > 0)
                    FillRows(x, x, row, imageHeight - 1, fillColor, keepDrawn: true);

                int top = (previousRow < 0) ? row : Math.Min(row, previousRow);
                int bottom = (previousRow < 0) ? row : Math.Max(row, previousRow);

                FillRows(x, x, top, bottom + thickness - 1, lineColor);

                previousRow = row;
            }
        }

        // Zero at the bottom row, the top value at row 0 (values above it stay at the top)
        int ValueToRow(double value)
        {
            double fraction = Math.Clamp(value / TopValue, 0, 1);

            return (imageHeight - 1) - (int)Math.Round(fraction * (imageHeight - 1));
        }

        // keepDrawn: only where nothing is drawn yet (an area fill behind the grid line)
        void FillRows(int startX, int endX, int startRow, int endRow, UIColor color, bool keepDrawn = false)
        {
            startRow = Math.Max(startRow, 0);
            endRow = Math.Min(endRow, imageHeight - 1);

            for (int row = startRow; row <= endRow; row++)
            {
                int rowStart = row * imageWidth;

                for (int x = startX; x <= endX; x++)
                {
                    if (!keepDrawn || (pixels[rowStart + x].A == 0))
                        pixels[rowStart + x] = color;
                }
            }
        }
    }
}
