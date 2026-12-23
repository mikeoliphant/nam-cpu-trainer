// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.RegularExpressions;
using UILayout;

namespace NamTrainerShared
{
    /// <summary>
    /// Shows a <see cref="TrainingSummary"/>: the run's settings and elapsed time, and a row of progress per model.
    /// </summary>
    public class SummaryPanel : PanelSection
    {
        const float ColumnGap = 12;

        static readonly string[] headers = { "Model", "Status", "Epoch", "Epoch time", "Time", "Loss", "ESR", "Best ESR (epoch)" };

        // The widest text each column shows (the loss names are the trainer's, so the usual ones)
        static readonly string[] widestValues = { "16 channels", "Not trained", "1000 / 1000", "10.00 s", "0:00:00", "MSE/MR-STFT", "8.888E-05", "8.888E-05 (1000)" };

        // The MR-STFT loss parameters at their defaults (the trainer prints every parameter)
        static readonly Regex defaultLossParametersRegex = new(@":(sc=0|logmag=1|floor=-300)(?=[:,]|$)");

        float[] columnWidths;

        VerticalStack stack;
        FittedTextBlock infoText;
        TextBlock elapsedText;
        VerticalStack grid;

        TextBlock trainingLossHeader;
        TextBlock validationLossHeader;
        TextBlock bestHeader;

        // One per model: its row's cells
        List<TextBlock[]> rows = new();

        int shownElapsedSeconds = -1;

        public SummaryPanel()
        {
            HorizontalAlignment = EHorizontalAlignment.Stretch;

            MeasureColumns();

            stack = new VerticalStack()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                ChildSpacing = 4
            };
            Content = stack;

            HorizontalStack infoRow = new HorizontalStack()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                ChildSpacing = 30
            };
            stack.Children.Add(infoRow);

            // As wide as the longest time it shows, so the text after it stays put as the time changes
            Layout.Current.Theme.Font.MeasureString("Elapsed: 00:00:00", out float elapsedWidth, out _);

            infoRow.Children.Add(elapsedText = new TextBlock("Elapsed: -")
            {
                DesiredWidth = elapsedWidth
            });

            // Cut short if it doesn't fit in the rest of the row
            infoRow.Children.Add(infoText = new FittedTextBlock()
            {
                Text = "Not started",
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                RequestTextWidth = false,
                TextColor = Layout.Current.Theme.MutedText
            });

            grid = new VerticalStack()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                ChildSpacing = 2
            };
            stack.Children.Add(grid);

            TextBlock[] header = AddRow();

            for (int i = 0; i < header.Length; i++)
                header[i].Text = headers[i];

            trainingLossHeader = header[5];
            validationLossHeader = header[6];
            bestHeader = header[7];

            foreach (TextBlock cell in header)
                cell.TextColor = Layout.Current.Theme.MutedText;

            SetLossNames("Loss", "ESR");
        }

        // Each column as wide as its header or its widest value, whichever is wider, and a gap
        void MeasureColumns()
        {
            UIFont font = Layout.Current.Theme.Font;

            columnWidths = new float[headers.Length];

            for (int i = 0; i < headers.Length; i++)
            {
                font.MeasureString(headers[i], out float headerWidth, out _);
                font.MeasureString(widestValues[i], out float valueWidth, out _);

                columnWidths[i] = Math.Max(headerWidth, valueWidth) + ColumnGap;
            }
        }

        TextBlock[] AddRow()
        {
            HorizontalStack row = new HorizontalStack();
            grid.Children.Add(row);

            TextBlock[] cells = new TextBlock[columnWidths.Length];

            for (int i = 0; i < cells.Length; i++)
            {
                cells[i] = new TextBlock("-")
                {
                    DesiredWidth = columnWidths[i]
                };

                row.Children.Add(cells[i]);
            }

            return cells;
        }

        void SetLossNames(string trainingLossName, string validationLossName)
        {
            trainingLossHeader.Text = trainingLossName;
            validationLossHeader.Text = validationLossName;
            bestHeader.Text = "Best " + validationLossName + " (epoch)";
        }

        /// <summary>
        /// Shows the summary as it is now. Returns whether the panel's size may have changed, so what contains it needs
        /// laying out again.
        /// </summary>
        public bool Refresh(TrainingSummary summary)
        {
            bool layoutChanged = false;

            // New rows for a new set of models (a new run)
            if (rows.Count != summary.Models.Count)
            {
                while (grid.Children.Count > 1)
                    grid.Children.RemoveAt(grid.Children.Count - 1);

                rows.Clear();

                foreach (ModelProgress model in summary.Models)
                    rows.Add(AddRow());

                layoutChanged = true;
            }

            SetLossNames(summary.TrainingLossName, summary.ValidationLossName);

            for (int i = 0; i < rows.Count; i++)
                ShowModel(rows[i], summary.Models[i], summary.MaxEpochs);

            string info = "";

            if (summary.Seed != null)
                info += "Seed: " + summary.Seed;

            if (summary.DelaySamples != null)
                info += (info.Length > 0 ? "    " : "") + "Delay: " + summary.DelaySamples + " samples";

            // Last, since it can be long: only it is cut short when there isn't room. The log has all of it.
            if (summary.LossSpec != null)
                info += (info.Length > 0 ? "    " : "") + "Loss: " + defaultLossParametersRegex.Replace(summary.LossSpec, "");

            if (info.Length == 0)
                info = "Starting...";

            infoText.Text = info;

            // Text changes only redraw, since none of the text's width affects the layout
            if (layoutChanged)
                UpdateContentLayout();

            return layoutChanged;
        }

        static string EpochText(int epoch, int maxEpochs)
        {
            return (maxEpochs > 0) ? (epoch + " / " + maxEpochs) : epoch.ToString();
        }

        static void ShowModel(TextBlock[] cells, ModelProgress model, int maxEpochs)
        {
            bool haveEpochs = (model.Epoch > 0);

            cells[0].Text = model.Channels + " channels";
            cells[1].Text = StateText(model.State);
            cells[2].Text = haveEpochs ? EpochText(model.Epoch, maxEpochs) : "-";
            cells[3].Text = haveEpochs ? model.AverageEpochSeconds.ToString("F2", CultureInfo.InvariantCulture) + " s" : "-";
            cells[4].Text = haveEpochs ? FormatTime(model.TotalSeconds) : "-";
            cells[5].Text = FormatLoss(model.TrainingLoss);
            cells[6].Text = FormatLoss(model.ValidationLoss);
            cells[7].Text = double.IsNaN(model.BestValidationLoss) ? "-" : FormatLoss(model.BestValidationLoss) + " (" + model.BestEpoch + ")";

            cells[1].TextColor = StateColor(model.State);
        }

        static string StateText(EModelState state)
        {
            return state switch
            {
                EModelState.NotTrained => "Not trained",
                _ => state.ToString()
            };
        }

        static UIColor StateColor(EModelState state)
        {
            UITheme theme = Layout.Current.Theme;

            return state switch
            {
                EModelState.Training => theme.Accent,
                EModelState.Failed => UIColor.Lerp(UIColor.Red, theme.Text, 0.3f),
                EModelState.Waiting or EModelState.NotTrained => theme.MutedText,
                _ => theme.Text
            };
        }

        static string FormatLoss(double loss)
        {
            if (double.IsNaN(loss))
                return "-";

            return loss.ToString("G4", CultureInfo.InvariantCulture);
        }

        static string FormatTime(double seconds)
        {
            TimeSpan time = TimeSpan.FromSeconds(seconds);

            return (time.TotalHours >= 1) ? time.ToString(@"h\:mm\:ss") : time.ToString(@"m\:ss");
        }

        /// <summary>
        /// Shows the run's elapsed time (redrawn only when the whole seconds change; its width is fixed, so nothing
        /// needs laying out).
        /// </summary>
        public void SetElapsed(TimeSpan elapsed)
        {
            int seconds = (int)elapsed.TotalSeconds;

            if (seconds == shownElapsedSeconds)
                return;

            shownElapsedSeconds = seconds;

            elapsedText.Text = "Elapsed: " + FormatTime(seconds);
        }
    }
}
