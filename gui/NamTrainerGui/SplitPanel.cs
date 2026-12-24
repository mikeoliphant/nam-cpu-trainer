// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.Numerics;
using UILayout;

namespace NamTrainerGui
{
    /// <summary>
    /// Two elements, one above the other, with a divider between them to drag. Until it's dragged, the upper one has its usual
    /// height, and once there is more than twice that they share it equally. After that they keep the shares they were given. A
    /// double click on the divider goes back.
    /// </summary>
    public class SplitPanel : ListUIElement
    {
        const float DividerHeight = 9;

        // The least either of them can be dragged to
        const float MinHeight = 70;

        readonly UIElement upper;
        readonly UIElement lower;
        readonly Divider divider;

        // The upper one's part of the height, once the divider has been dragged
        float? upperShare;

        public SplitPanel(UIElement upper, UIElement lower)
        {
            this.upper = upper;
            this.lower = lower;

            HorizontalAlignment = EHorizontalAlignment.Stretch;
            VerticalAlignment = EVerticalAlignment.Stretch;

            // They take the heights they're given
            upper.VerticalAlignment = EVerticalAlignment.Stretch;
            lower.VerticalAlignment = EVerticalAlignment.Stretch;

            Children.Add(upper);
            Children.Add(divider = new Divider(this));
            Children.Add(lower);
        }

        float Room { get { return Math.Max(ContentBounds.Height - DividerHeight, 0); } }

        // No height of its own: it takes what the window has left
        protected override void GetContentSize(out float width, out float height)
        {
            upper.GetSize(out float upperWidth, out _);
            lower.GetSize(out float lowerWidth, out _);

            width = Math.Max(upperWidth, lowerWidth);
            height = 0;
        }

        public override void UpdateContentLayout()
        {
            base.UpdateContentLayout();

            float upperHeight = GetUpperHeight();
            float dividerTop = ContentBounds.Top + upperHeight;
            float lowerTop = dividerTop + DividerHeight;

            upper.SetBounds(new RectF(ContentBounds.Left, ContentBounds.Top, ContentBounds.Width, upperHeight), this);
            divider.SetBounds(new RectF(ContentBounds.Left, dividerTop, ContentBounds.Width, DividerHeight), this);
            lower.SetBounds(new RectF(ContentBounds.Left, lowerTop, ContentBounds.Width, Room - upperHeight), this);
        }

        float GetUpperHeight()
        {
            float height;

            if (upperShare != null)
            {
                height = Room * upperShare.Value;
            }
            else
            {
                upper.GetSize(out _, out float usualHeight);

                height = Math.Max(usualHeight, Room / 2);
            }

            // In a window too low for both, they share what there is
            float min = Math.Min(MinHeight, Room / 2);

            return MathF.Round(Math.Clamp(height, min, Room - min));
        }

        void MoveDivider(float top)
        {
            if (Room <= 0)
                return;

            float min = Math.Min(MinHeight, Room / 2);

            upperShare = Math.Clamp(top - ContentBounds.Top, min, Room - min) / Room;

            UpdateContentLayout();
        }

        void ResetDivider()
        {
            upperShare = null;

            UpdateContentLayout();
        }

        class Divider : UIElement
        {
            const float LineHeight = 1;
            const float ActiveLineHeight = 3;

            readonly SplitPanel panel;

            // From its top to where it was taken
            float dragOffset;

            public Divider(SplitPanel panel)
            {
                this.panel = panel;

                HorizontalAlignment = EHorizontalAlignment.Stretch;
                VerticalAlignment = EVerticalAlignment.Stretch;
            }

            protected override void DrawContents()
            {
                base.DrawContents();

                UITheme theme = Layout.Current.Theme;

                bool isActive = HaveTouchCapture || IsMouseOver;
                float height = isActive ? ActiveLineHeight : LineHeight;

                Layout.Current.GraphicsContext.DrawRectangle(new RectF(ContentBounds.X, ContentBounds.Y + ((ContentBounds.Height - height) / 2), ContentBounds.Width, height),
                    isActive ? theme.Accent : theme.Border);
            }

            public override void HandleMouseOverChanged(bool isOver, in Vector2 lastPosition, in Vector2 position)
            {
                InvalidateVisual();
            }

            public override bool HandleTouch(in Touch touch)
            {
                // Seen for every touch state, so it can count the taps
                bool doubleTap = IsDoubleTap(touch, this);

                switch (touch.TouchState)
                {
                    case ETouchState.Pressed:
                        CaptureTouch(touch);

                        dragOffset = touch.Position.Y - LayoutBounds.Top;
                        break;

                    case ETouchState.Moved:
                        if (HaveTouchCapture)
                            panel.MoveDivider(touch.Position.Y - dragOffset);
                        break;

                    case ETouchState.Released:
                    case ETouchState.Invalid:
                        if (HaveTouchCapture)
                            ReleaseTouch();

                        if (doubleTap)
                            panel.ResetDivider();
                        break;
                }

                InvalidateVisual();

                return true;
            }
        }
    }
}
