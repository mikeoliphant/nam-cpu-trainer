#!/usr/bin/env bash

# SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
# SPDX-License-Identifier: GPL-3.0-only

# Checks a macOS GPU build of nam-cpu-trainer in <dir> (with libMoltenVK.dylib next to it):
#   - it doesn't link Vulkan or MoltenVK, so it starts without them
#   - without a Vulkan library, --gpu-check says so and exits 1, rather than crashing
#   - with the bundled MoltenVK, --gpu-check finds that the GPU matches the CPU. A runner without a GPU only gets a warning,
#     since there's nothing to check there.
#
# Usage: mac-gpu-smoke-test.sh <dir>

set -uo pipefail

trainer="$1/nam-cpu-trainer"

if otool -L "$trainer" | grep -i -E 'vulkan|moltenvk'; then
	echo "::error::nam-cpu-trainer links a Vulkan library, so it won't start without one"
	exit 1
fi

output=$(GPUGRAD_VULKAN_LIBRARY=/nonexistent/libvulkan.1.dylib "$trainer" --gpu-check 2>&1)
status=$?

echo "$output"

if [ $status -ne 1 ] || ! grep -q "No GPU to use: no Vulkan driver found" <<< "$output"; then
	echo "::error::Without a Vulkan library, --gpu-check should say there's no GPU and exit 1 (it exited $status)"
	exit 1
fi

output=$("$trainer" --gpu-check 2>&1)
status=$?

echo "$output"

summary=$(grep -E "No GPU to use|The GPU failed|matches the CPU|doesn't match the CPU" <<< "$output" | head -n 1)
result="GPU check on the runner: ${summary:-no result} (exit $status)"

if [ $status -eq 0 ] && grep -q "The GPU matches the CPU" <<< "$output"; then
	echo "::notice::$result"
elif [ $status -eq 1 ] && grep -q "No GPU to use: No Vulkan devices found" <<< "$output"; then
	echo "::warning::$result"
else
	# Includes other reasons for "No GPU to use": the bundled MoltenVK didn't load, or the GPU couldn't be set up
	echo "::error::$result"
	exit 1
fi
