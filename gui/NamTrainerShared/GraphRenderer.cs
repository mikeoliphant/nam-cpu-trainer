// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.Collections.Generic;
using UILayout;

namespace NamTrainerShared
{
    /// <summary>
    /// Draws a graph of values over the epochs into a pixel buffer (straight, not premultiplied, alpha), with smooth
    /// edges: a pixel's coverage comes from its distance to the curve, so lines keep their width at any slope. Zero is
    /// at the bottom and the top value at the top (each <see cref="Margin"/> in from the edge); where the curve goes above
    /// it, it's cut off at the edge.
    /// </summary>
    public class GraphRenderer
    {
        public int Width { get; private set; }
        public int Height { get; private set; }
        public UIColor[] Pixels { get; private set; }

        /// <summary>
        /// The distance, in pixels, from the top and bottom edges to the curve's top and zero: half the line width
        /// keeps a line at the top (or bottom) whole.
        /// </summary>
        public float Margin { get; set; } = 0.5f;

        // Values are cut off this many times the top value: far enough up for the curve to leave the graph at the right place,
        // and near enough for float positions to stay exact
        const double MaxFraction = 1000;

        float[] coverage;

        public GraphRenderer(int width, int height)
        {
            Width = width;
            Height = height;

            Pixels = new UIColor[width * height];
            coverage = new float[width * height];
        }

        public void Clear()
        {
            Array.Clear(Pixels);
        }

        /// <summary>
        /// Fills the area under the curve, with the pixel the curve crosses in each column partly covered.
        /// </summary>
        public void FillUnder(IReadOnlyList<double> values, double topValue, UIColor color)
        {
            int count = values.Count;

            if (count == 0)
                return;

            for (int x = 0; x < Width; x++)
            {
                float y = FractionToY(FractionAtColumn(values, topValue, x));

                for (int row = Math.Max((int)y, 0); row < Height; row++)
                    Blend((row * Width) + x, color, Math.Clamp(row + 1 - y, 0, 1));
            }
        }

        /// <summary>
        /// Draws the curve through every epoch's value as a line of the given width, in pixels.
        /// </summary>
        public void DrawLine(IReadOnlyList<double> values, double topValue, UIColor color, float lineWidth)
        {
            List<(float X, float Y)> points = GetPoints(values, topValue);

            if (points.Count == 0)
                return;

            Array.Clear(coverage);

            float reach = (lineWidth / 2) + 0.5f;

            if (points.Count == 1)
                points.Add(points[0]);

            for (int i = 1; i < points.Count; i++)
                StrokeSegment(points[i - 1], points[i], reach);

            // Each pixel is blended once, with the most any segment covers it, so the joins aren't darker
            for (int i = 0; i < coverage.Length; i++)
            {
                if (coverage[i] > 0)
                    Blend(i, color, coverage[i]);
            }
        }

        // The curve's points in pixel space (pixel centers are at .5). A single value goes across the whole width.
        // With many epochs to a column only the lowest and highest of each column's epochs are kept (in epoch order):
        // the line between them covers the same pixels, and no epoch's value is lost.
        List<(float X, float Y)> GetPoints(IReadOnlyList<double> values, double topValue)
        {
            int count = values.Count;

            List<(float X, float Y)> points = new();

            if (count == 0)
                return points;

            if (count == 1)
            {
                float y = ValueToY(values[0], topValue);

                points.Add((0.5f, y));
                points.Add((Width - 0.5f, y));

                return points;
            }

            bool decimate = count > (Width * 2);

            int start = 0;

            while (start < count)
            {
                int column = (int)EpochToX(start, count);
                int end = start + 1;

                if (decimate)
                {
                    while ((end < count) && ((int)EpochToX(end, count) == column))
                        end++;
                }

                int low = start;
                int high = start;

                for (int i = start + 1; i < end; i++)
                {
                    if (values[i] < values[low])
                        low = i;

                    if (values[i] > values[high])
                        high = i;
                }

                int first = Math.Min(low, high);
                int second = Math.Max(low, high);

                points.Add((EpochToX(first, count), ValueToY(values[first], topValue)));

                if (second != first)
                    points.Add((EpochToX(second, count), ValueToY(values[second], topValue)));

                start = end;
            }

            return points;
        }

        // Records, for the pixels near the segment, how much of each a line of half width (reach - 0.5) covers
        void StrokeSegment((float X, float Y) a, (float X, float Y) b, float reach)
        {
            int startX = Math.Max((int)MathF.Floor(MathF.Min(a.X, b.X) - reach), 0);
            int endX = Math.Min((int)MathF.Ceiling(MathF.Max(a.X, b.X) + reach), Width - 1);
            int startY = Math.Max((int)MathF.Floor(MathF.Min(a.Y, b.Y) - reach), 0);
            int endY = Math.Min((int)MathF.Ceiling(MathF.Max(a.Y, b.Y) + reach), Height - 1);

            float dx = b.X - a.X;
            float dy = b.Y - a.Y;
            float lengthSquared = (dx * dx) + (dy * dy);

            for (int y = startY; y <= endY; y++)
            {
                float pixelY = y + 0.5f;

                for (int x = startX; x <= endX; x++)
                {
                    float pixelX = x + 0.5f;

                    // The nearest point of the segment
                    float t = (lengthSquared > 0) ? Math.Clamp((((pixelX - a.X) * dx) + ((pixelY - a.Y) * dy)) / lengthSquared, 0, 1) : 0;

                    float offsetX = pixelX - (a.X + (t * dx));
                    float offsetY = pixelY - (a.Y + (t * dy));

                    float pixelCoverage = Math.Clamp(reach - MathF.Sqrt((offsetX * offsetX) + (offsetY * offsetY)), 0, 1);

                    int index = (y * Width) + x;

                    if (pixelCoverage > coverage[index])
                        coverage[index] = pixelCoverage;
                }
            }
        }

        // The curve's height at a column, interpolated between the epochs either side of it. Between the same heights as the
        // line's points, so the fill's edge is where the line is.
        double FractionAtColumn(IReadOnlyList<double> values, double topValue, int x)
        {
            int count = values.Count;

            if ((count == 1) || (Width == 1))
                return ValueToFraction(values[0], topValue);

            double position = (double)x * (count - 1) / (Width - 1);

            int index = Math.Min((int)position, count - 1);
            double fraction = position - index;

            double value = ValueToFraction(values[index], topValue);

            if (index + 1 >= count)
                return value;

            return value + ((ValueToFraction(values[index + 1], topValue) - value) * fraction);
        }

        float EpochToX(int epoch, int count)
        {
            return 0.5f + ((float)epoch * (Width - 1) / (count - 1));
        }

        float ValueToY(double value, double topValue)
        {
            return FractionToY(ValueToFraction(value, topValue));
        }

        // How high the value is: 0 at the bottom, 1 at the top, and more above it
        static double ValueToFraction(double value, double topValue)
        {
            double fraction = value / topValue;

            // Values that aren't numbers (a failed epoch) show at the top
            if (!double.IsFinite(fraction))
                return 1;

            return Math.Clamp(fraction, 0, MaxFraction);
        }

        // Zero and the top value each the margin in from their edge. Above the top, it's outside the image.
        float FractionToY(double fraction)
        {
            return Margin + (float)((1 - fraction) * (Height - (2 * Margin)));
        }

        // Draws the color over the pixel, with its alpha scaled by the amount (straight alpha)
        void Blend(int index, UIColor color, float amount)
        {
            float sourceAlpha = (color.A / 255f) * amount;

            if (sourceAlpha <= 0)
                return;

            UIColor destination = Pixels[index];

            float destinationWeight = (destination.A / 255f) * (1 - sourceAlpha);
            float alpha = sourceAlpha + destinationWeight;

            Pixels[index] = new UIColor(
                (byte)MathF.Round(((color.R * sourceAlpha) + (destination.R * destinationWeight)) / alpha),
                (byte)MathF.Round(((color.G * sourceAlpha) + (destination.G * destinationWeight)) / alpha),
                (byte)MathF.Round(((color.B * sourceAlpha) + (destination.B * destinationWeight)) / alpha),
                (byte)MathF.Round(alpha * 255));
        }
    }
}
