#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
# SPDX-License-Identifier: GPL-3.0-only

# Makes the macOS disk image from the assembled release folder <dir> (the .tgz's): "NAM CPU Trainer.app", and a shortcut
# to Applications to drag it to. In the app, the GUI, the trainer, nam-eval and their libraries are together in
# Contents/MacOS, where they look for each other. The licenses and the icon are in Contents/Resources, since only code
# belongs in Contents/MacOS.
#
# The app is signed ad hoc: that seals it, so that macOS doesn't call the download damaged, but isn't a Developer ID, so
# macOS still asks the user to approve it the first time.
#
# Usage: mac-dmg.sh <dir> <version> <dmg>

set -euo pipefail

dir=$1
version=$2
dmg=$3

root=$(mktemp -d)
app="$root/NAM CPU Trainer.app"
code="$app/Contents/MacOS"
resources="$app/Contents/Resources"

mkdir -p "$code" "$resources/licenses"

cp "$dir/NamTrainerGui" "$dir/nam-cpu-trainer" "$dir/nam-eval" "$dir"/*.dylib "$code/"
cp gui/NamTrainerGui/Icon.icns "$dir/LICENSE" "$dir/THIRD-PARTY-NOTICES.txt" "$resources/"
cp -R "$dir/licenses/." "$resources/licenses/"
cp -R "$dir/gui/licenses/." "$resources/licenses/"

# The oldest macOS is the trainer's (CMAKE_OSX_DEPLOYMENT_TARGET)
cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleIdentifier</key>
	<string>org.nostatic.nam-cpu-trainer</string>
	<key>CFBundleName</key>
	<string>NAM CPU Trainer</string>
	<key>CFBundleDisplayName</key>
	<string>NAM CPU Trainer</string>
	<key>CFBundleExecutable</key>
	<string>NamTrainerGui</string>
	<key>CFBundleIconFile</key>
	<string>Icon</string>
	<key>CFBundlePackageType</key>
	<string>APPL</string>
	<key>CFBundleInfoDictionaryVersion</key>
	<string>6.0</string>
	<key>CFBundleShortVersionString</key>
	<string>$version</string>
	<key>CFBundleVersion</key>
	<string>$version</string>
	<key>LSMinimumSystemVersion</key>
	<string>13.3</string>
	<key>LSApplicationCategoryType</key>
	<string>public.app-category.music</string>
	<key>NSHighResolutionCapable</key>
	<true/>
</dict>
</plist>
PLIST

plutil -lint "$app/Contents/Info.plist"

# From the inside out: what the app holds, then the app itself (with the GUI, its main program)
for file in "$code"/*.dylib "$code/nam-cpu-trainer" "$code/nam-eval"; do
  codesign --verify "$file" || codesign --force --sign - "$file"
done

codesign --force --sign - "$app"
codesign --verify --deep --strict --verbose=2 "$app"

ln -s /Applications "$root/Applications"

# hdiutil sometimes fails with "Resource busy" on build servers: try again
for attempt in 1 2 3 4 5; do
  if hdiutil create -volname "NAM CPU Trainer" -srcfolder "$root" -fs HFS+ -format UDZO -ov "$dmg"; then
    ls -l "$dmg"
    exit 0
  fi

  echo "hdiutil failed (attempt $attempt)"
  sleep 5
done

echo "::error::Couldn't make $dmg"
exit 1
