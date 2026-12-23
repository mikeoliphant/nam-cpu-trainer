// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using UILayout;

namespace NamTrainerShared
{
    /// <summary>
    /// An outlined panel of a window: a <see cref="Section"/> with the padding UILayout gives it after 0.2.0-preview.1.
    /// To be replaced by Section once the UILayout package used here has that.
    /// </summary>
    public class PanelSection : Section
    {
        public PanelSection()
            : this(null)
        {
        }

        public PanelSection(UIElement content)
            : base(content)
        {
            ContentPadding = new LayoutPadding(10, 7);
        }
    }
}
