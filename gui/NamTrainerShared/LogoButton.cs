// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System.IO;
using System.Numerics;
using UILayout;

namespace NamTrainerShared
{
    /// <summary>nam-cpu-trainer's logo, as a button: its white lines light up in the logo's blue with the mouse over it.</summary>
    public class LogoButton : Button
    {
        // The image is multiplied by these. Light, so the wave, blue already, stays bright
        static readonly UIColor HoverColor = new UIColor(130, 225, 255);
        static readonly UIColor PressedColor = new UIColor(90, 175, 205);

        readonly ImageElement image;

        public LogoButton(float height)
        {
            UIImage logo;

            using (Stream stream = typeof(LogoButton).Assembly.GetManifestResourceStream("NamTrainerShared.Logo.png"))
                logo = new UIImage(stream);

            image = new ImageElement(logo)
            {
                DesiredWidth = height * logo.Width / logo.Height,
                DesiredHeight = height
            };

            PressedElement = image;
            UnpressedElement = image;

            HorizontalAlignment = EHorizontalAlignment.Left;
            VerticalAlignment = EVerticalAlignment.Center;
        }

        protected override void StateChanged()
        {
            base.StateChanged();

            UpdateColor();
        }

        public override void HandleMouseOverChanged(bool isOver, in Vector2 lastPosition, in Vector2 position)
        {
            UpdateColor();
        }

        // A changed color is redrawn
        void UpdateColor()
        {
            if (IsPressed)
                image.Color = PressedColor;
            else
                image.Color = IsMouseOver ? HoverColor : UIColor.White;
        }
    }
}
