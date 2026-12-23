#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
# SPDX-License-Identifier: GPL-3.0-only

# Publishes the GUI for Apple Silicon into <dir>, next to the trainer: a self-contained, trimmed single file (so it
# doesn't need .NET installed) with its native libraries beside it, where .NET looks for them, and its licenses in
# <dir>/gui.
#
# Usage: publish-mac-gui.sh <dir>

set -euo pipefail

dir=$1
out=$(mktemp -d)

dotnet publish gui/NamTrainerGui/NamTrainerGui.csproj -c Release -r osx-arm64 --self-contained true -p:PublishSingleFile=true -p:PublishTrimmed=true -p:DebugType=None -o "$out"

# Apple Silicon only runs signed code. What's already signed (as .NET does on a Mac) stays as it is.
for file in "$out"/NamTrainerGui "$out"/*.dylib; do
  codesign --verify --verbose "$file" || codesign --force --sign - "$file"
done

chmod +x "$out/NamTrainerGui"

mkdir -p "$dir/gui"
mv "$out"/NamTrainerGui "$out"/*.dylib "$dir/"

bash .github/scripts/gui-licenses.sh osx-arm64 "$dir/gui"

# Anything else published would be missing from the release
if [ -n "$(ls -A "$out")" ]; then
  echo "::error::The GUI publish has files that publish-mac-gui.sh doesn't handle: $(ls -A "$out")"
  exit 1
fi
