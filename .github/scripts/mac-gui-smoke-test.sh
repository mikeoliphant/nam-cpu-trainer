#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
# SPDX-License-Identifier: GPL-3.0-only

# Checks that the macOS GUI in <dir> starts and keeps running: a native library it can't load, or a bad signature, ends
# it at once. Saves a picture of the screen in <screenshot>, to look at (nothing checks what the window shows).
#
# Usage: mac-gui-smoke-test.sh <dir> <screenshot>

set -uo pipefail

dir=$1
screenshot=$2

temp=$(mktemp -d)

"$dir/NamTrainerGui" --settings "$temp/GuiOptions.json" > "$temp/output.txt" 2>&1 &
pid=$!

sleep 20

if ! kill -0 $pid 2> /dev/null; then
	wait $pid
	status=$?

	cat "$temp/output.txt"
	echo "::error::The GUI ended by itself (exit $status)"
	exit 1
fi

screencapture -x "$screenshot" || echo "::warning::Couldn't take a screenshot"

echo "Libraries loaded from the release:"
lsof -p $pid | grep -i '\.dylib' | grep -v -E ' /(usr|System)/'

kill $pid
wait $pid 2> /dev/null

cat "$temp/output.txt"
echo "::notice::The GUI started and kept running"
