#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
# SPDX-License-Identifier: GPL-3.0-only

# Copies the licenses of what a self-contained GUI publish holds into <out>/licenses, a folder per component:
# UILayout's (with the notices of the NuGet packages it brings in: MonoGame, SDL, OpenAL, NativeFileDialog, ...) and
# the .NET runtime's. Both come from the NuGet cache, in the versions the publish restored.
#
# Usage: gui-licenses.sh <rid> <out>

set -euo pipefail

rid=$1
out=$2

# The newest version of a package in the NuGet cache (matching an optional version pattern)
newest() {
  ls -d "$HOME"/.nuget/packages/$1/${2:-*}/ | sort -V | tail -1
}

uilayout=$(newest uilayout.monogame)
mkdir -p "$out/licenses/UILayout"
cp "${uilayout}LICENSE" "${uilayout}THIRD-PARTY-NOTICES.txt" "$out/licenses/UILayout/"

# .NET 10's newest (in a "dotnet" folder: ".NET" would be hidden on Linux)
runtime=$(newest "microsoft.netcore.app.runtime.$rid" "10.*")
mkdir -p "$out/licenses/dotnet"
cp "${runtime}LICENSE.TXT" "${runtime}THIRD-PARTY-NOTICES.TXT" "$out/licenses/dotnet/"

ls -R "$out/licenses"
