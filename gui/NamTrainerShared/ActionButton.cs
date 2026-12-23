// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using UILayout;

namespace NamTrainerShared
{
    public enum EActionState
    {
        /// <summary>Clicking it starts the action.</summary>
        Ready,
        /// <summary>It can't start now: something is missing, or something else is going on.</summary>
        Unavailable,
        /// <summary>Clicking it ends the action.</summary>
        Running
    }

    /// <summary>
    /// A window's main button, which starts something long and then ends it: filled with a color that shows from a
    /// distance which of the two it does. It still clicks when unavailable, for the owner to look again at what's missing.
    /// </summary>
    public class ActionButton : TextButton
    {
        // The logo's
        static readonly UIColor ReadyColor = new UIColor(20, 181, 219);

        // A muted red, not to look like an alarm, and dark enough for the white text on it
        static readonly UIColor RunningColor = new UIColor(165, 85, 85);

        static readonly UIColor ReadyTextColor = new UIColor(16, 18, 22);

        const float PressedBrightness = 0.75f;

        readonly string startText;
        readonly string endText;

        EActionState state;

        public ActionButton(string startText, string endText)
            : base(startText)
        {
            this.startText = startText;
            this.endText = endText;

            TextColor = ReadyTextColor;
        }

        /// <summary>The text changes with it: set a DesiredWidth that both fit, so nothing moves.</summary>
        public EActionState State
        {
            get { return state; }

            set
            {
                if (state == value)
                    return;

                state = value;

                Text = (state == EActionState.Running) ? endText : startText;

                TextColor = state switch
                {
                    EActionState.Ready => ReadyTextColor,
                    EActionState.Running => UIColor.White,
                    _ => Layout.Current.Theme.MutedText * 0.7f
                };

                UpdateColors();
            }
        }

        // Also called by the base class's constructor
        protected override void UpdateColors()
        {
            if (state == EActionState.Unavailable)
            {
                UITheme theme = Layout.Current.Theme;

                Frame.FillColor = theme.Surface;
                Frame.BorderColor = theme.Border;

                return;
            }

            UIColor color = (state == EActionState.Running) ? RunningColor : ReadyColor;

            Frame.FillColor = IsPressed ? Darken(color) : color;
            Frame.BorderColor = IsMouseOver ? UIColor.White : color;
        }

        static UIColor Darken(UIColor color)
        {
            return new UIColor((int)(color.R * PressedBrightness), (int)(color.G * PressedBrightness), (int)(color.B * PressedBrightness));
        }
    }
}
