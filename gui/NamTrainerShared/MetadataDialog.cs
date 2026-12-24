// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.Collections.Generic;
using System.Globalization;
using UILayout;

namespace NamTrainerShared
{
    /// <summary>
    /// One of NAM's standard metadata fields that the user fills in (the trainer writes the others, such as the date and
    /// loudness, itself).
    /// </summary>
    public class MetadataField
    {
        /// <summary>The fields, in the order they're shown and written.</summary>
        public static readonly MetadataField[] All =
        {
            new() { Key = "modeled_by", Label = "Modeled by:" },
            new() { Key = "name", Label = "Model name:" },
            new() { Key = "gear_make", Label = "Gear make:" },
            new() { Key = "gear_model", Label = "Gear model:" },
            new()
            {
                Key = "gear_type",
                Label = "Gear type:",
                Choices = new()
                {
                    ("(not set)", ""),
                    ("Amp", "amp"),
                    ("Pedal", "pedal"),
                    ("Pedal + amp", "pedal_amp"),
                    ("Amp + cab", "amp_cab"),
                    ("Amp + pedal + cab", "amp_pedal_cab"),
                    ("Preamp", "preamp"),
                    ("Studio", "studio")
                }
            },
            new()
            {
                Key = "tone_type",
                Label = "Tone type:",
                Choices = new()
                {
                    ("(not set)", ""),
                    ("Clean", "clean"),
                    ("Overdrive", "overdrive"),
                    ("Crunch", "crunch"),
                    ("Hi gain", "hi_gain"),
                    ("Fuzz", "fuzz")
                }
            },
            new()
            {
                Key = "input_level_dbu",
                Label = "Input level (dBu):",
                IsNumber = true,
                ToolTip = "The level into the gear, in dBu, for a 1 kHz sine wave peaking at 0 dBFS"
            },
            new()
            {
                Key = "output_level_dbu",
                Label = "Output level (dBu):",
                IsNumber = true,
                ToolTip = "The level, in dBu, of a 1 kHz sine wave that peaks at 0 dBFS at the recording interface's input"
            }
        };

        /// <summary>The field's name in the .nam file.</summary>
        public string Key { get; init; }

        public string Label { get; init; }

        public string ToolTip { get; init; }

        /// <summary>The text and value of each allowed value, or null for a field that's typed in.</summary>
        public List<(string Text, string Value)> Choices { get; init; }

        public bool IsNumber { get; init; }
    }

    /// <summary>
    /// Edits the metadata written to the models trained, and (optionally) which fields are remembered for the next session.
    /// </summary>
    public class MetadataDialog : InputDialog
    {
        const int MaxTextLength = 256;

        // A field's row: how to read its value, and whether to remember it
        class FieldRow
        {
            public MetadataField Field;
            public Func<string> GetValue;
            public TextToggleButton RememberButton;
        }

        List<FieldRow> rows = new();
        TextBox firstBox;
        Action<Dictionary<string, string>, List<string>> okAction;

        /// <param name="values">The current values, by key. Fields that aren't set may be missing.</param>
        /// <param name="remembered">The keys of the fields to remember, or null to not offer it, when all are kept.</param>
        /// <param name="okAction">Called on Ok with the new values (only fields that are set) and remembered keys (none if it isn't offered).</param>
        public MetadataDialog(Dictionary<string, string> values, List<string> remembered, Action<Dictionary<string, string>, List<string>> okAction)
        {
            this.okAction = okAction;

            VerticalStack stack = new VerticalStack()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                ChildSpacing = 6
            };

            stack.Children.Add(new TextBlock((remembered == null) ? "Metadata for trained models." :
                "Metadata for trained models. Only \"Remember\" fields are kept after closing."));

            foreach (MetadataField field in MetadataField.All)
            {
                stack.Children.Add(CreateRow(field, values.GetValueOrDefault(field.Key) ?? "", remembered?.Contains(field.Key)));
            }

            SetContents(stack);

            // Ok closes the dialog itself, once the values are valid
            AddInput(new DialogInput { Text = "Ok", Action = Accept, IsPrimary = true });
            AddInput(new DialogInput { Text = "Cancel", CloseOnInput = true, IsCancel = true });
        }

        public override void Opened()
        {
            base.Opened();

            firstBox?.Focus();
        }

        HorizontalStack CreateRow(MetadataField field, string value, bool? remember)
        {
            HorizontalStack rowStack = new HorizontalStack()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                ChildSpacing = 10
            };

            rowStack.Children.Add(new TextBlock(field.Label)
            {
                VerticalAlignment = EVerticalAlignment.Center,
                DesiredWidth = 170,
                ToolTip = field.ToolTip
            });

            FieldRow row = new FieldRow { Field = field };

            if (field.Choices != null)
            {
                DropDown<string> dropDown = new DropDown<string>()
                {
                    HorizontalAlignment = EHorizontalAlignment.Left,
                    VerticalAlignment = EVerticalAlignment.Center,
                    DesiredWidth = 360
                };

                // An unknown saved value counts as not set
                int selected = field.Choices.FindIndex(c => c.Value == value);

                dropDown.SetItems(field.Choices, select: Math.Max(selected, 0));

                row.GetValue = () => dropDown.Value;

                rowStack.Children.Add(dropDown);
            }
            else
            {
                TextBox textBox = new TextBox(MaxTextLength)
                {
                    HorizontalAlignment = EHorizontalAlignment.Left,
                    VerticalAlignment = EVerticalAlignment.Center,
                    DesiredWidth = 360,
                    Prompt = field.Label.TrimEnd(':')
                };

                textBox.SetText(value);

                firstBox ??= textBox;

                row.GetValue = () => textBox.GetText().Trim();

                rowStack.Children.Add(textBox);
            }

            rows.Add(row);

            if (remember == null)
                return rowStack;

            // Highlighted while on
            row.RememberButton = new TextToggleButton("Remember", "Remember")
            {
                VerticalAlignment = EVerticalAlignment.Center,
                ToolTip = "Keep this field's value for the next session"
            };

            row.RememberButton.SetPressed(remember.Value);

            rowStack.Children.Add(row.RememberButton);

            return rowStack;
        }

        void Accept()
        {
            Dictionary<string, string> values = new();
            List<string> remembered = new();

            foreach (FieldRow row in rows)
            {
                if (row.RememberButton?.IsPressed == true)
                    remembered.Add(row.Field.Key);

                string value = row.GetValue();

                if (string.IsNullOrEmpty(value))
                    continue;

                if (row.Field.IsNumber)
                {
                    if (!double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out double number) || !double.IsFinite(number))
                    {
                        Layout.Current.ShowContinuePopup(row.Field.Label.TrimEnd(':') + " must be a number, such as 12.5.");

                        return;
                    }

                    // As JSON has numbers (no leading "+" or ".")
                    value = number.ToString(CultureInfo.InvariantCulture);
                }

                values[row.Field.Key] = value;
            }

            Exit();

            okAction(values, remembered);
        }
    }
}
