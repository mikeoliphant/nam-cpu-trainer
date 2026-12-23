// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.Collections.Generic;
using UILayout;

namespace NamTrainerShared
{
    /// <summary>
    /// The training options on one row: channels, epochs, where to train, and the metadata popup. Changes go straight into
    /// the options.
    /// </summary>
    public class TrainingOptionsRow : HorizontalStack
    {
        readonly GuiOptions options;
        readonly Action changedAction;
        readonly TextBox epochsBox;

        /// <param name="metadata">The metadata to start with: the remembered fields, and any for this session only.</param>
        /// <param name="changedAction">Called when the options or the metadata changed, to save them.</param>
        public TrainingOptionsRow(GuiOptions options, Dictionary<string, string> metadata, Action changedAction)
        {
            this.options = options;
            this.changedAction = changedAction;

            Metadata = metadata;

            HorizontalAlignment = EHorizontalAlignment.Stretch;

            // Each control right after its label. The drop-downs and the button are stretched, to be as high as the box
            ChildSpacing = 10;

            DropDown<string> channelsDropDown = new DropDown<string>()
            {
                HorizontalAlignment = EHorizontalAlignment.Left,
                VerticalAlignment = EVerticalAlignment.Stretch,
                DesiredWidth = 200
            };

            // Every channel count the trainer supports, and NAM's standard packed A2
            List<(string, string)> channelChoices = new()
            {
                ("1 channel", "1"),
                ("2 channels", "2"),
                ("3 channels", "3"),
                ("4 channels", "4"),
                ("8 channels", "8"),
                ("16 channels", "16"),
                ("Packed (3 + 8)", "3,8")
            };

            int selected = channelChoices.FindIndex(c => c.Item2 == options.Channels);

            // An unknown saved value gets the trainer's default, the packed model
            if (selected < 0)
                selected = channelChoices.FindIndex(c => c.Item2 == "3,8");

            channelsDropDown.SetItems(channelChoices, select: selected);

            channelsDropDown.SelectAction = delegate
            {
                options.Channels = channelsDropDown.Value;

                changedAction();
            };

            epochsBox = new TextBox(6)
            {
                HorizontalAlignment = EHorizontalAlignment.Left,
                DesiredWidth = 100,
                Prompt = "Epochs",
                EnterAction = delegate { ReadEpochs(showError: true); }
            };

            epochsBox.SetText(options.Epochs.ToString());

            DropDown<string> trainOnDropDown = new DropDown<string>()
            {
                HorizontalAlignment = EHorizontalAlignment.Left,
                VerticalAlignment = EVerticalAlignment.Stretch,
                DesiredWidth = 120
            };

            // Auto: a discrete GPU in the trainer's GPU builds if there is one, otherwise the CPU
            List<(string, string)> trainOnChoices = new() { ("Auto", "auto"), ("GPU", "gpu"), ("CPU", "cpu") };

            int trainOnSelected = trainOnChoices.FindIndex(c => c.Item2 == options.TrainOn);

            trainOnDropDown.SetItems(trainOnChoices, select: Math.Max(trainOnSelected, 0));

            trainOnDropDown.SelectAction = delegate
            {
                options.TrainOn = trainOnDropDown.Value;

                changedAction();
            };

            AddLabel("Channels:", 0);
            Children.Add(channelsDropDown);

            AddLabel("Epochs:", 20);
            Children.Add(epochsBox);

            AddLabel("Train on:", 20);
            Children.Add(trainOnDropDown);

            Children.Add(new TextButton("Metadata...")
            {
                VerticalAlignment = EVerticalAlignment.Stretch,
                Margin = new LayoutPadding(20, 0, 0, 0),
                ToolTip = "Name, author, gear and levels, written to the trained model",
                ClickAction = EditMetadata
            });
        }

        /// <summary>
        /// The metadata for the models trained, by key: the remembered fields (also in the options), and those for this session
        /// only. A change makes a new dictionary.
        /// </summary>
        public Dictionary<string, string> Metadata { get; private set; }

        void AddLabel(string text, float space)
        {
            Children.Add(new TextBlock(text)
            {
                VerticalAlignment = EVerticalAlignment.Center,
                Margin = new LayoutPadding(space, 0, 0, 0)
            });
        }

        /// <summary>
        /// Takes the epochs typed in, if valid. Returns whether they were valid.
        /// </summary>
        public bool ReadEpochs(bool showError)
        {
            if (!int.TryParse(epochsBox.GetText().Trim(), out int epochs) || (epochs < 1))
            {
                if (showError)
                    Layout.Current.ShowContinuePopup("Epochs must be a whole number, 1 or more.");

                return false;
            }

            options.Epochs = epochs;

            changedAction();

            return true;
        }

        void EditMetadata()
        {
            MetadataDialog dialog = new MetadataDialog(Metadata, options.RememberedMetadata, SetMetadata);

            Layout.Current.ShowPopup(dialog, closeOnOutsideClick: false, dimBehind: true);
        }

        // Takes the metadata from the dialog, with only the remembered fields' values in the options
        void SetMetadata(Dictionary<string, string> values, List<string> remembered)
        {
            Dictionary<string, string> rememberedValues = new();

            foreach (string key in remembered)
            {
                if (values.TryGetValue(key, out string value))
                    rememberedValues[key] = value;
            }

            Metadata = values;

            options.RememberedMetadata = remembered;
            options.Metadata = rememberedValues;

            changedAction();
        }
    }
}
