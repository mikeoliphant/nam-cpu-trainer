#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
# SPDX-License-Identifier: GPL-3.0-only

# Installs LunarG's macOS Vulkan SDK (headers, glslc and MoltenVK) on a GitHub Actions runner, checking the download
# against LunarG's published SHA-256. MoltenVK is an optional package since SDK 1.4.370.0, so its package is found by
# name in the installer's package list (printed in the log) and installed along with the defaults. Sets VULKAN_SDK and
# MOLTENVK_DYLIB (the MoltenVK library to ship next to the trainer) in $GITHUB_ENV, and puts the SDK's bin folder on
# $GITHUB_PATH.
#
# Usage: install-vulkan-sdk-mac.sh <version>

set -euo pipefail

version=$1
file="vulkansdk-macos-${version}.zip"
root="$HOME/VulkanSDK/${version}"
work=$(mktemp -d)

curl --fail --silent --show-error --location -o "$work/$file" "https://sdk.lunarg.com/sdk/download/${version}/mac/${file}"

expected=$(curl --fail --silent --show-error --location "https://sdk.lunarg.com/sdk/sha/${version}/mac/${file}.json" | python3 -c 'import json, sys; print(json.load(sys.stdin)["sha"])')
actual=$(shasum -a 256 "$work/$file" | cut -d ' ' -f 1)

if [ "$expected" != "$actual" ]; then
	echo "The Vulkan SDK download's SHA-256 is $actual, not LunarG's $expected" >&2
	exit 1
fi

unzip -q "$work/$file" -d "$work"

# The installer app's name has changed between SDK versions, so look for it
app=$(find "$work" -maxdepth 2 -name '*.app' -type d | head -n 1)

if [ -z "$app" ]; then
	echo "No installer app found in $file" >&2
	exit 1
fi

installer="$app/Contents/MacOS/$(basename "$app" .app)"

# The installer's packages, as <package name="..." displayname="..." .../> lines
packages=$("$installer" --accept-licenses --default-answer search || true)

echo "Vulkan SDK packages:"
echo "$packages"

# The package's name attribute (" name=", so not displayname=)
moltenvk=$(grep -i 'molten' <<< "$packages" | grep -o ' name="[^"]*"' | head -n 1 | sed 's/ name="\(.*\)"/\1/' || true)

echo "MoltenVK package: ${moltenvk:-none found (it may be installed by default)}"

sudo "$installer" --root "$root" --accept-licenses --default-answer --confirm-command install $moltenvk

sdk="$root/macOS"
dylib=$(find "$root" -name libMoltenVK.dylib -type f | head -n 1)

if [ ! -x "$sdk/bin/glslc" ] || [ -z "$dylib" ]; then
	echo "The Vulkan SDK in $root is missing glslc or libMoltenVK.dylib (see the package list above)" >&2
	exit 1
fi

echo "Vulkan SDK: $sdk"
echo "MoltenVK: $dylib"

echo "VULKAN_SDK=$sdk" >> "$GITHUB_ENV"
echo "MOLTENVK_DYLIB=$dylib" >> "$GITHUB_ENV"
echo "$sdk/bin" >> "$GITHUB_PATH"
