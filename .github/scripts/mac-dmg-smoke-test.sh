#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
# SPDX-License-Identifier: GPL-3.0-only

# Checks the macOS disk image <dmg> as a user would install it: copies the app out of it, checks its signature, and runs
# the trainer's and the GUI's smoke tests on the copy. Saves a picture of the screen in <screenshot>. It can't check
# whether macOS lets a downloaded copy run: nothing here is quarantined.
#
# Usage: mac-dmg-smoke-test.sh <dmg> <screenshot>

set -euo pipefail

dmg=$1
screenshot=$2

scripts=$(cd "$(dirname "$0")" && pwd)
temp=$(mktemp -d)

hdiutil attach "$dmg" -nobrowse -readonly -mountpoint "$temp/mount"

[ "$(readlink "$temp/mount/Applications")" = "/Applications" ] || { echo "::error::No Applications shortcut"; exit 1; }

ditto "$temp/mount/NAM CPU Trainer.app" "$temp/NAM CPU Trainer.app"

hdiutil detach "$temp/mount" || echo "::warning::Couldn't detach the disk image"

app="$temp/NAM CPU Trainer.app"

codesign --verify --deep --strict --verbose=2 "$app"
find "$app" -type f

# Finder starts apps in /
cd /

"$app/Contents/MacOS/nam-eval" --help > /dev/null

bash "$scripts/mac-gpu-smoke-test.sh" "$app/Contents/MacOS"
bash "$scripts/mac-gui-smoke-test.sh" "$app/Contents/MacOS" "$screenshot"

# Running it must not have changed it
codesign --verify --deep --strict "$app"
